import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ephem import GM_SUN, C_AUD
from kepler import semimajor, propagate

def geo_grid(dmin=0.005, dmax=2.5, ratio=1.08, dd_frac=0.0025, dd_cap=0.012, dd_rel=0.08):
    hyp = []
    d = dmin
    while d <= dmax:
        lim = min(dd_cap, dd_rel * d)
        step = dd_frac * d
        k = int(np.floor(lim / step))
        for j in range(-k, k + 1):
            hyp.append((d, j * step))
        d *= ratio
    return np.array(hyp)

def helio_grid(rmin=0.80, rmax=1.20, dr=0.004, rdmax=0.009, drd=0.0003):
    r = np.arange(rmin, rmax + 1e-9, dr)
    rd = np.arange(-rdmax, rdmax + 1e-9, drd)
    R, RD = np.meshgrid(r, rd, indexing="ij")
    return np.stack([R.ravel(), RD.ravel()], 1)

def _solve(q, qd, p, pd, d, dd, root):
    qp = np.einsum("ij,ij->i", q, p)
    disc = qp**2 - np.einsum("ij,ij->i", q, q) + d**2
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, 0))
    D = -qp + root * sq
    ok &= D > 1e-4
    s = q + D[:, None] * p
    sp = np.einsum("ij,ij->i", s, p)
    Dd = (d * dd - np.einsum("ij,ij->i", s, qd + D[:, None] * pd)) / np.where(np.abs(sp) > 1e-12, sp, 1e-12)
    ok &= np.abs(sp) > 1e-3 * d
    return D, Dd, ok

class Linker:
    def __init__(self, trk, tref, amin=0.9, amax=1.1, tau=3.0, eps_geo=0.02, eps_helio=0.003,
                 max_size=40, min_nights=3):
        self.t = trk["t"]; self.p = trk["p"]; self.pd = trk["pd"]
        self.o = trk["o"]; self.ov = trk["ov"]; self.E = trk["E"]; self.Ev = trk["Ev"]
        self.night = trk["night"]
        self.tref = tref; self.amin = amin; self.amax = amax; self.tau = tau
        self.eps_geo = eps_geo; self.eps_helio = eps_helio
        self.max_size = max_size; self.min_nights = min_nights
        self.Eref, self.Evref = trk["Eref"], trk["Evref"]

    def _states(self, family, h, root):
        dt = self.t - self.tref
        if family == "geo":
            d = h[0] + h[1] * dt
            dd = np.full_like(dt, h[1])
            q = self.o - self.E; qd = self.ov - self.Ev
        else:
            r0, rd0 = h
            rdd = GM_SUN / r0**2 - GM_SUN / r0 - rd0**2 / r0
            d = r0 + rd0 * dt + 0.5 * rdd * dt**2
            dd = rd0 + rdd * dt
            q = self.o; qd = self.ov
        ok = d > 0
        D, Dd, ok2 = _solve(q, qd, self.p, self.pd, np.where(ok, d, 1.0), dd, root)
        ok &= ok2
        x = self.o + D[:, None] * self.p
        v = self.ov + Dd[:, None] * self.p + D[:, None] * self.pd
        te = self.t - D / C_AUD
        a = semimajor(x, v)
        ok &= (a > self.amin) & (a < self.amax)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            return idx, None, None
        X, V = propagate(x[idx], v[idx], self.tref - te[idx])
        return idx, X, V

    def _components(self, F, sub, eps, depth):
        pairs = cKDTree(F[sub]).query_pairs(eps, output_type="ndarray")
        if len(pairs) == 0:
            return []
        n = len(sub)
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        cnt = np.bincount(lab)
        res = []
        for c in np.flatnonzero(cnt >= self.min_nights):
            mem = sub[lab == c]
            if len(mem) > self.max_size:
                res.extend(self._components(F, mem, eps / 2, depth + 1) if depth < 3 else [None])
            else:
                res.append(mem)
        return res

    def run_hyp(self, family, h):
        out = []
        roots = (1.0,) if family == "geo" else (1.0, -1.0)
        for root in roots:
            idx, X, V = self._states(family, h, root)
            if len(idx) < self.min_nights:
                continue
            if family == "geo":
                F = np.concatenate([X - self.Eref, (V - self.Evref) * self.tau], 1) / h[0]
                eps = self.eps_geo
            else:
                F = np.concatenate([X, V * self.tau], 1)
                eps = self.eps_helio
            for mem in self._components(F, np.arange(len(idx)), eps, 0):
                if mem is None:
                    out.append(("oversize", family, h, root, None, None))
                    continue
                if len(np.unique(self.night[idx[mem]])) < self.min_nights:
                    continue
                out.append((tuple(idx[mem].tolist()), family, h, root, X[mem].mean(0), V[mem].mean(0)))
        return out
