import astropy.units as u
import gzip
import multiprocessing as mp
import numpy as np
import rebound
import time
from astropy.coordinates import EarthLocation
from astropy.time import Time
from functools import lru_cache
from jplephem.spk import SPK
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

AU_KM = 149597870.7
C_AUD = 173.1446326846693
GM_SUN = 2.959122082855911e-4
GM = {
    10: GM_SUN,
    1: GM_SUN / 6023657.9,
    2: GM_SUN / 408523.72,
    399: GM_SUN / 332946.0487,
    301: GM_SUN / 332946.0487 / 81.300568,
    4: GM_SUN / 3098703.59,
    5: GM_SUN / 1047.348644,
    6: GM_SUN / 3497.9018,
    7: GM_SUN / 22902.951,
    8: GM_SUN / 19412.26,
}
_K = None

def kernel():
    global _K
    if _K is None:
        _K = SPK.open("data/de440s.bsp")
        for seg in _K.segments:
            seg._data
    return _K

def body_bary(body, tdb_mjd):
    k = kernel()
    jd = np.asarray(tdb_mjd, float) + 2400000.5
    if body in (399, 301):
        p1, v1 = k[0, 3].compute_and_differentiate(jd)
        p2, v2 = k[3, body].compute_and_differentiate(jd)
        p, v = p1 + p2, v1 + v2
    else:
        p, v = k[0, body].compute_and_differentiate(jd)
    return (np.asarray(p).T / AU_KM, np.asarray(v).T / AU_KM)

def utc_to_tdb(mjd_utc):
    return Time(np.asarray(mjd_utc, float), format="mjd", scale="utc").tdb.mjd

@lru_cache(None)
def obscodes():
    out = {}
    for ln in open("data/ObsCodes.html", encoding="latin-1"):
        if len(ln) < 30 or ln.startswith("<") or ln.startswith("Code"):
            continue
        c = ln[0:3]
        try:
            lon = float(ln[3:13]); cp = float(ln[13:21]); sp = float(ln[21:30])
        except ValueError:
            continue
        out[c] = (lon, cp, sp)
    return out

def observer_helio(codes, mjd_utc, tdb):
    oc = obscodes()
    n = len(tdb)
    gp = np.full((n, 3), np.nan); gv = np.full((n, 3), np.nan)
    codes = np.asarray(codes)
    for c in np.unique(codes):
        m = codes == c
        if c not in oc:
            continue
        lon, cp, sp = oc[c]
        R = 6378.137
        lam = np.radians(lon)
        loc = EarthLocation.from_geocentric(R * cp * np.cos(lam), R * cp * np.sin(lam), R * sp, unit=u.km)
        t = Time(np.asarray(mjd_utc)[m], format="mjd", scale="utc")
        p, v = loc.get_gcrs_posvel(t)
        gp[m] = p.xyz.to_value(u.km).T / AU_KM
        gv[m] = v.xyz.to_value(u.km / u.day).T / AU_KM
    ep, ev = body_bary(399, tdb)
    sp_, sv_ = body_bary(10, tdb)
    return ep - sp_ + gp, ev - sv_ + gv, ep - sp_, ev - sv_

KEEP_NOTE2 = set("CBcP ")

def _f(s, default=np.nan):
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return default

def parse_lines(lines):
    rows = []
    for ln in lines:
        ln = ln.rstrip("\n")
        if len(ln) < 80:
            ln = ln.ljust(80)
        if ln[14] not in KEEP_NOTE2:
            continue
        try:
            y = int(ln[15:19]); m = int(ln[20:22]); d = float(ln[23:32])
            rh = int(ln[32:34]); rm = int(ln[35:37]); rs = float(ln[38:44])
            sg = -1.0 if ln[44] == "-" else 1.0
            dd = int(ln[45:47]); dm = int(ln[48:50]); ds = float(ln[51:56])
        except ValueError:
            continue
        yy = y + 4800 - (14 - m) // 12
        mm = m + 12 * ((14 - m) // 12) - 3
        jdn = 1 + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
        mjd = jdn - 2400002 + d
        ra = 15.0 * (rh + rm / 60.0 + rs / 3600.0)
        dec = sg * (dd + dm / 60.0 + ds / 3600.0)
        rows.append((mjd, ra, dec, _f(ln[65:70]), ln[70], ln[77:80], ln[5:12].strip(), ln[0:5].strip()))
    return rows

def to_arrays(rows):
    if not rows:
        return dict(mjd=np.zeros(0), ra=np.zeros(0), dec=np.zeros(0), mag=np.zeros(0),
                    band=np.zeros(0, "U1"), code=np.zeros(0, "U3"), trk=np.zeros(0, "U7"), num=np.zeros(0, "U5"))
    mjd, ra, dec, mag, band, code, trk, num = zip(*rows)
    return dict(mjd=np.array(mjd), ra=np.array(ra), dec=np.array(dec), mag=np.array(mag),
                band=np.array(band, "U1"), code=np.array(code, "U3"), trk=np.array(trk, "U7"), num=np.array(num, "U5"))

def read_file(path, chunk=500000):
    op = gzip.open if str(path).endswith(".gz") else open
    parts = []
    with op(path, "rt", encoding="latin-1") as fh:
        buf = []
        for ln in fh:
            buf.append(ln)
            if len(buf) >= chunk:
                parts.append(to_arrays(parse_lines(buf)))
                buf = []
        parts.append(to_arrays(parse_lines(buf)))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

def group_tracklets(d, use_trk=True, gap=0.3, max_arc=0.5):
    n = len(d["mjd"])
    night = np.floor(d["mjd"] + np.zeros(n)).astype(np.int64)
    key_trk = d["trk"] if use_trk else np.full(n, "", "U7")
    order = np.lexsort((d["mjd"], key_trk, d["code"]))
    tid = np.empty(n, np.int64)
    cur = -1
    prev = None
    for idx in order:
        k = (d["code"][idx], key_trk[idx])
        t = d["mjd"][idx]
        if prev is None or k != prev[0] or t - prev[1] > gap or t - prev[2] > max_arc:
            cur += 1
            start = t
        else:
            start = prev[2]
        tid[idx] = cur
        prev = (k, t, start)
    return tid

def unit(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], -1)

def summarize(d, tid, min_obs=2):
    o = np.argsort(tid, kind="stable")
    tid_s = tid[o]
    bounds = np.flatnonzero(np.diff(tid_s)) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [len(o)]])
    u = unit(d["ra"], d["dec"])
    out = []
    for s, e in zip(starts, ends):
        idx = o[s:e]
        if len(idx) < min_obs:
            continue
        t = d["mjd"][idx]
        if t.max() - t.min() < 1e-3:
            continue
        t0 = t.mean()
        A = np.stack([np.ones_like(t), t - t0], 1)
        coef, *_ = np.linalg.lstsq(A, u[idx], rcond=None)
        p = coef[0] / np.linalg.norm(coef[0])
        pd = coef[1] - p * (p @ coef[1])
        out.append((tid_s[s], t0, p, pd, idx, d["code"][idx[0]]))
    return out

def semimajor(x, v, mu=GM_SUN):
    r = np.linalg.norm(x, axis=-1)
    v2 = np.einsum("...i,...i->...", v, v)
    return 1.0 / (2.0 / r - v2 / mu)

def propagate(x, v, dt, mu=GM_SUN):
    r0 = np.linalg.norm(x, axis=-1)
    a = semimajor(x, v, mu)
    n = np.sqrt(mu / a**3)
    sig = np.einsum("...i,...i->...", x, v) / np.sqrt(mu)
    sa = np.sqrt(a)
    M = n * dt
    E = M.copy()
    for _ in range(30):
        s, c = np.sin(E), np.cos(E)
        f = E + sig / sa * (1 - c) - (1 - r0 / a) * s - M
        fp = 1 + sig / sa * s - (1 - r0 / a) * c
        dE = f / fp
        E = E - dE
        if np.all(np.abs(dE) < 1e-12):
            break
    s, c = np.sin(E), np.cos(E)
    f = 1 - a / r0 * (1 - c)
    g = dt + (s - E) / n
    r = a + (r0 - a) * c + sig * sa * s
    fd = -np.sqrt(mu * a) / (r * r0) * s
    gd = 1 - a / r * (1 - c)
    return f[..., None] * x + g[..., None] * v, fd[..., None] * x + gd[..., None] * v

def elements_to_state(a, e, inc, Om, om, M, mu=GM_SUN):
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nu))
    xo = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros_like(r)], -1)
    vo = np.stack([-np.sqrt(mu / p) * np.sin(nu), np.sqrt(mu / p) * (e + np.cos(nu)), np.zeros_like(r)], -1)
    cO, sO, ci, si, co, so = np.cos(Om), np.sin(Om), np.cos(inc), np.sin(inc), np.cos(om), np.sin(om)
    R = np.stack([
        np.stack([cO * co - sO * so * ci, -cO * so - sO * co * ci, sO * si], -1),
        np.stack([sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si], -1),
        np.stack([so * si, co * si, ci], -1)], -2)
    return np.einsum("...ij,...j->...i", R, xo), np.einsum("...ij,...j->...i", R, vo)

def state_to_elements(x, v, mu=GM_SUN):
    r = np.linalg.norm(x, axis=-1)
    h = np.cross(x, v)
    hn = np.linalg.norm(h, axis=-1)
    a = semimajor(x, v, mu)
    ev = np.cross(v, h) / mu - x / r[..., None]
    e = np.linalg.norm(ev, axis=-1)
    inc = np.arccos(np.clip(h[..., 2] / hn, -1, 1))
    return a, e, inc

EPS = np.radians(23.43927944)
def ecl_to_eq(x):
    c, s = np.cos(EPS), np.sin(EPS)
    return np.stack([x[..., 0], c * x[..., 1] - s * x[..., 2], s * x[..., 1] + c * x[..., 2]], -1)
def eq_to_ecl(x):
    c, s = np.cos(EPS), np.sin(EPS)
    return np.stack([x[..., 0], c * x[..., 1] + s * x[..., 2], -s * x[..., 1] + c * x[..., 2]], -1)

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

BODIES = [10, 1, 2, 399, 301, 4, 5, 6, 7, 8]
ARCSEC = np.pi / 180 / 3600

def make_sim(epoch):
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    for b in BODIES:
        p, v = body_bary(b, np.array([epoch]))
        sim.add(m=GM[b], x=p[0, 0], y=p[0, 1], z=p[0, 2], vx=v[0, 0], vy=v[0, 1], vz=v[0, 2])
    sim.N_active = len(BODIES)
    sim.testparticle_type = 0
    sim.t = epoch
    return sim

def integrate_states(epoch, states, times):
    nb = len(BODIES)
    k = len(states)
    out_x = np.empty((len(times), k, 3)); out_v = np.empty((len(times), k, 3))
    order = np.argsort(times)
    tt = times[order]
    for direction in (1, -1):
        sel = np.flatnonzero(tt >= epoch) if direction == 1 else np.flatnonzero(tt < epoch)[::-1]
        if len(sel) == 0:
            continue
        sim = make_sim(epoch)
        for s in states:
            sim.add(x=s[0], y=s[1], z=s[2], vx=s[3], vy=s[4], vz=s[5])
        sim.dt = 0.05 * direction
        buf = np.empty((sim.N, 3)); bufv = np.empty((sim.N, 3))
        for j in sel:
            sim.integrate(tt[j], exact_finish_time=1)
            sim.serialize_particle_data(xyz=buf, vxvyvz=bufv)
            out_x[order[j]] = buf[nb:]; out_v[order[j]] = bufv[nb:]
    return out_x, out_v

def predict(epoch, states, tdb, obs_pos):
    X, V = integrate_states(epoch, states, tdb)
    rel = X - obs_pos[:, None, :]
    lt = np.linalg.norm(rel, axis=-1) / C_AUD
    rel = rel - V * lt[..., None]
    return rel / np.linalg.norm(rel, axis=-1, keepdims=True)

def basis(u):
    ra = np.arctan2(u[:, 1], u[:, 0]); dec = np.arcsin(np.clip(u[:, 2], -1, 1))
    era = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], 1)
    edec = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], 1)
    return era, edec

def residuals(U, era, edec):
    return np.concatenate([np.einsum("nkj,nj->nk", U, era), np.einsum("nkj,nj->nk", U, edec)], 0) / ARCSEC

def gauss_newton(epoch, s0, tdb, obs_pos, uobs, iters=12):
    era, edec = basis(uobs)
    s = s0.copy()
    h = np.array([1e-7, 1e-7, 1e-7, 1e-9, 1e-9, 1e-9])
    lam = 1e-3
    best = None
    for it in range(iters):
        S = np.vstack([s] + [s + np.eye(6)[i] * h[i] for i in range(6)])
        U = predict(epoch, S, tdb, obs_pos)
        R = residuals(U, era, edec)
        r0 = R[:, 0]
        J = (R[:, 1:] - r0[:, None]) / h[None, :]
        rms = np.sqrt(np.mean(r0**2))
        if not np.isfinite(rms):
            return None
        if best is not None and rms > best[1] * 1.0001:
            lam *= 10
            s = best[0].copy()
            r0, J = best[2], best[3]
        else:
            if best is not None and abs(best[1] - rms) < 1e-3 * max(rms, 1e-3):
                best = (s.copy(), rms, r0, J)
                break
            best = (s.copy(), rms, r0, J)
            lam = max(lam / 10, 1e-9)
        A = J.T @ J
        g = J.T @ r0
        try:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
        except np.linalg.LinAlgError:
            return None
        s = best[0] + step
        if not np.all(np.isfinite(s)):
            return None
    return best

def fit_link(epoch, s0, tdb, obs_pos, uobs, trk_of_obs, night_of_trk, rms_max=2.0, min_nights=3, max_prune=8, abort_rms=3600.0):
    keep = np.ones(len(tdb), bool)
    s = s0
    for rnd in range(max_prune + 1):
        rem = np.unique(trk_of_obs[keep])
        nn = len(np.unique(night_of_trk[rem]))
        if nn < min_nights:
            return None
        res = gauss_newton(epoch, s, tdb[keep], obs_pos[keep], uobs[keep])
        if res is None:
            return None
        s, rms, r0, _ = res
        if rnd == 0 and rms > abort_rms:
            return None
        if rms <= rms_max:
            return dict(state=s, rms=rms, tracklets=rem, nights=nn)
        n = keep.sum()
        rr = r0[:n]**2 + r0[n:]**2
        tk = trk_of_obs[keep]
        worst = rem[np.argmax([rr[tk == t].mean() for t in rem])]
        keep &= trk_of_obs != worst
    return None

FOV = {"F51": 1.5, "F52": 1.5, "G96": 1.1, "703": 2.0, "E12": 1.0, "I41": 3.4, "T05": 3.7, "T08": 3.7,
       "M22": 3.7, "W68": 3.7, "W84": 1.1, "V00": 0.6, "691": 0.5, "T09": 0.75, "I52": 0.5, "J04": 0.5}
LIM = {"F51": 22.0, "F52": 22.0, "G96": 21.5, "703": 20.0, "E12": 19.5, "I41": 20.5, "T05": 19.5, "T08": 19.5,
       "M22": 19.5, "W68": 19.5, "W84": 23.0, "V00": 22.0, "691": 21.5, "T09": 24.0}
FOV_DEFAULT, LIM_DEFAULT, EXPTIME, SEEING, SIGMA = 0.5, 21.0, 40.0, 1.2, 0.3

def vmag(H, xh, obsh, G=0.15):
    r = np.linalg.norm(xh, axis=-1); rel = xh - obsh; D = np.linalg.norm(rel, axis=-1)
    ca = np.einsum("...i,...i->...", xh, rel) / (r * D)
    al = np.arccos(np.clip(ca, -1, 1))
    t = np.tan(al / 2)
    ph = (1 - G) * np.exp(-3.33 * t**0.63) + G * np.exp(-1.87 * t**1.22)
    return H + 5 * np.log10(r * D) - 2.5 * np.log10(np.maximum(ph, 1e-12))

def draw_infield(rng, n, trk):
    keys = sorted(set(zip(trk["code"].tolist(), trk["night"].tolist())))
    seeds = []
    for _ in range(n):
        c, nt = keys[rng.integers(len(keys))]
        ks = np.flatnonzero((trk["code"] == c) & (trk["night"] == nt))
        seeds.append(ks[rng.integers(len(ks))])
    seeds = np.array(seeds)
    D = np.exp(rng.uniform(np.log(0.02), np.log(1.2), n))
    x = trk["o"][seeds] + D[:, None] * trk["p"][seeds]
    r = np.linalg.norm(x, axis=1)
    a = np.clip(1 + rng.normal(0, 0.006, n), 0.985, 1.015)
    sp = np.sqrt(GM_SUN * np.maximum(2 / r - 1 / a, 1e-12))
    zec = ecl_to_eq(np.array([0.0, 0.0, 1.0]))
    t = np.cross(zec, x); t /= np.linalg.norm(t, axis=1, keepdims=True)
    rh = x / r[:, None]; b = np.cross(rh, t)
    th = np.radians(rng.uniform(0, 30, n)); az = rng.uniform(0, 2 * np.pi, n)
    vd = np.cos(th)[:, None] * t + np.sin(th)[:, None] * (np.cos(az)[:, None] * rh + np.sin(az)[:, None] * b)
    v = sp[:, None] * vd
    lim = np.array([LIM.get(c, LIM_DEFAULT) for c in trk["code"][seeds]])
    vt = rng.uniform(17.0, lim)
    H = vt - (vmag(np.zeros(n), x, trk["o"][seeds]))
    return seeds, x, v, H, D

def inject(rng, n, t0, W, trk, obs, src0):
    tref = t0 + W / 2
    seeds, xh, vh, Hs, D0 = draw_infield(rng, n, trk)
    tg = np.arange(t0 - 1.5, t0 + W + 1.5, 0.02)
    spls = []
    for j in range(n):
        te = trk["t"][seeds[j]]
        S, Sv = body_bary(10, np.array([te]))
        X, _ = integrate_states(te, np.hstack([xh[j] + S[0], vh[j] + Sv[0]])[None], tg)
        spls.append(CubicSpline(tg, X[:, 0, :], axis=0))
    el = state_to_elements(xh, vh)
    orb = dict(a=el[0], e=el[1], inc=np.degrees(el[2]), H=Hs, delta_seed=D0)
    def topo(t, O, js=None):
        js = range(n) if js is None else js
        cols = []
        for j in js:
            P = spls[j](t)
            for _ in range(2):
                lt = np.linalg.norm(P - O, axis=-1) / C_AUD
                P = spls[j](t - lt)
            cols.append(P)
        return np.stack(cols, 1)
    tk = trk["t"]
    Sk, _ = body_bary(10, tk)
    Ok = trk["o"] + Sk
    P = topo(tk, Ok)
    rel = P - Ok[:, None, :]
    u = rel / np.linalg.norm(rel, axis=-1, keepdims=True)
    sep = np.degrees(np.arccos(np.clip(np.einsum("kni,ki->kn", u, trk["p"]), -1, 1)))
    V = vmag(orb["H"][None, :], P - Sk[:, None, :], trk["o"][:, None, :])
    pd = np.linalg.norm(trk["pd"], axis=-1)
    fov = np.array([FOV.get(c, FOV_DEFAULT) for c in trk["code"]])
    lim = np.array([LIM.get(c, LIM_DEFAULT) for c in trk["code"]])
    Pn = topo(tk + 0.01, Ok + trk["ov"] * 0.01)
    reln = Pn - (Ok + trk["ov"] * 0.01)[:, None, :]
    un = reln / np.linalg.norm(reln, axis=-1, keepdims=True)
    rate = np.degrees(np.arccos(np.clip(np.einsum("kni,kni->kn", u, un), -1, 1))) / 0.01
    trail = rate * 3600 / 86400 * EXPTIME
    loss = 1.25 * np.log10(1 + (trail / SEEING) ** 2)
    vis = (sep < fov[:, None]) & (V + loss < lim[:, None])
    out = []
    truth = []
    for j in range(n):
        ks = np.flatnonzero(vis[:, j])
        chosen = {}
        for k in ks:
            key = (trk["code"][k], trk["night"][k])
            if key not in chosen or sep[k, j] < sep[chosen[key], j]:
                chosen[key] = k
        rows = []
        for k in chosen.values():
            oi = np.flatnonzero(obs["trk_id"] == k)
            ti = obs["tdb"][oi]
            Oi = obs["obs_bary"][oi]
            Pi = topo(ti, Oi, [j])[:, 0]
            ri = Pi - Oi
            ui = ri / np.linalg.norm(ri, axis=-1, keepdims=True)
            ra = np.degrees(np.arctan2(ui[:, 1], ui[:, 0])) % 360
            dec = np.degrees(np.arcsin(ui[:, 2]))
            dec = dec + rng.normal(0, SIGMA, len(oi)) / 3600
            ra = ra + rng.normal(0, SIGMA, len(oi)) / 3600 / np.cos(np.radians(dec))
            for m, a_, d_ in zip(obs["mjd"][oi], ra, dec):
                rows.append((m, a_, d_, V[k, j], trk["code"][k]))
        nn = len(set(trk["night"][k] for k in chosen.values()))
        truth.append(dict(src=src0 + j, a=orb["a"][j], e=orb["e"][j], inc=orb["inc"][j], delta_seed=orb["delta_seed"][j],
                          H=orb["H"][j], n_trk=len(chosen), n_nights=nn,
                          delta_mid=float(np.linalg.norm(spls[j](tref) - body_bary(399, np.array([tref]))[0][0]))))
        if rows:
            m, a_, d_, mg, c = zip(*rows)
            out.append((src0 + j, dict(mjd=np.array(m), ra=np.array(a_), dec=np.array(d_), mag=np.array(mg),
                                       code=np.array(c, "U3"), trk=np.full(len(m), "", "U7"))))
    return out, truth

_ITF = None

def itf():
    global _ITF
    if _ITF is None:
        z = np.load("data/itf_parsed.npz")
        _ITF = {k: z[k] for k in z.files}
    return _ITF

def select(d, t0, t1):
    m = (d["mjd"] >= t0) & (d["mjd"] < t1)
    return {k: v[m] for k, v in d.items()}

def concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

def build(itf_obs, injected):
    oc = obscodes()
    itf_obs = dict(itf_obs)
    itf_obs["src"] = np.full(len(itf_obs["mjd"]), -1)
    parts = [itf_obs]
    for src, d in injected:
        d = dict(d)
        d["src"] = np.full(len(d["mjd"]), src)
        d["trk"] = np.full(len(d["mjd"]), "", "U7")
        parts.append(d)
    keys = ["mjd", "ra", "dec", "mag", "code", "trk", "src"]
    obs = concat([{k: p[k] for k in keys} for p in parts])
    ok = np.array([c in oc for c in obs["code"]])
    obs = {k: v[ok] for k, v in obs.items()}
    trkkey = np.where(obs["src"] < 0, obs["trk"], np.char.add("S", obs["src"].astype("U7")))
    tid = group_tracklets(dict(mjd=obs["mjd"], code=obs["code"], trk=trkkey), use_trk=True)
    blank = (obs["src"] < 0) & (obs["trk"] == "")
    if blank.any():
        tid2 = group_tracklets(dict(mjd=obs["mjd"][blank], code=obs["code"][blank], trk=obs["trk"][blank]), use_trk=False)
        tid[blank] = tid.max() + 1 + tid2
    summ = summarize(obs, tid)
    n = len(summ)
    t_utc = np.array([s[1] for s in summ])
    codes = np.array([s[5] for s in summ])
    tdb = utc_to_tdb(t_utc)
    o, ov, E, Ev = observer_helio(codes, t_utc, tdb)
    lon = np.array([oc[c][0] for c in codes])
    night = np.floor(t_utc + lon / 360.0 - 0.5).astype(np.int64)
    trk = dict(t=tdb, p=np.array([s[2] for s in summ]), pd=np.array([s[3] for s in summ]),
               o=o, ov=ov, E=E, Ev=Ev, night=night, code=codes,
               src=np.array([obs["src"][s[4][0]] for s in summ]),
               nobs=np.array([len(s[4]) for s in summ]))
    obs_trk = np.full(len(obs["mjd"]), -1)
    for i, s in enumerate(summ):
        obs_trk[s[4]] = i
    keep = obs_trk >= 0
    obs = {k: v[keep] for k, v in obs.items()}
    obs["trk_id"] = obs_trk[keep]
    obs["tdb"] = utc_to_tdb(obs["mjd"])
    op, _, _, _ = observer_helio(obs["code"], obs["mjd"], obs["tdb"])
    sp, _ = body_bary(10, obs["tdb"])
    obs["obs_bary"] = op + sp
    obs["u"] = unit(obs["ra"], obs["dec"])
    return trk, obs

def add_ref(trk, tref):
    E = body_bary(399, np.array([tref])); S = body_bary(10, np.array([tref]))
    trk["Eref"] = (E[0] - S[0])[0]; trk["Evref"] = (E[1] - S[1])[0]
    return trk

PARAMS = dict(eps_geo=0.02, eps_helio=0.003, tau=3.0, amin=0.9, amax=1.1, max_size=40,
              rms_max=2.0, a_lo=0.95, a_hi=1.05, min_nights=3)
_G = {}

def _link_batch(args):
    fam, H = args
    lk = _G["lk"]
    out = []
    for h in H:
        out.extend(lk.run_hyp(fam, h))
    return out

def _fit_one(item):
    key, X, V = item
    obs, tref, sb, sbv, night = _G["obs"], _G["tref"], _G["sb"], _G["sbv"], _G["night"]
    oi = np.concatenate([_G["obs_by_trk"][k] for k in key])
    s0 = np.concatenate([X + sb, V + sbv])
    try:
        r = fit_link(tref, s0, obs["tdb"][oi], obs["obs_bary"][oi], obs["u"][oi], obs["trk_id"][oi], night,
                     rms_max=_G["p"]["rms_max"], min_nights=_G["p"]["min_nights"])
    except Exception as ex:
        return key, repr(ex)
    if r is None:
        return key, None
    xh = r["state"][:3] - sb; vh = r["state"][3:] - sbv
    a, e, inc = state_to_elements(xh, vh)
    r["a"], r["e"], r["inc"] = float(a), float(e), float(np.degrees(inc))
    return key, r

def search_window(t0, W, injected, params=None, nproc=10, families=("geo", "helio"), log=print):
    p = dict(PARAMS, **(params or {}))
    tref = t0 + W / 2
    T = {}
    t = time.time()
    trk, obs = build(select(itf(), t0, t0 + W), injected)
    add_ref(trk, tref)
    T["build"] = time.time() - t
    lk = Linker(trk, tref, amin=p["amin"], amax=p["amax"], tau=p["tau"], eps_geo=p["eps_geo"],
                eps_helio=p["eps_helio"], max_size=p["max_size"], min_nights=p["min_nights"])
    _G.update(lk=lk)
    jobs = []
    if "geo" in families:
        g = geo_grid()
        jobs += [("geo", b) for b in np.array_split(g, max(1, len(g) // 50))]
    if "helio" in families:
        hgr = helio_grid()
        jobs += [("helio", b) for b in np.array_split(hgr, max(1, len(hgr) // 50))]
    t = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(nproc) as pool:
        res = pool.map(_link_batch, jobs, chunksize=1)
    T["link"] = time.time() - t
    clusters = {}
    oversize = 0
    for batch in res:
        for key, fam, h, root, X, V in batch:
            if key == "oversize":
                oversize += 1
                continue
            if key not in clusters:
                clusters[key] = dict(fam={fam}, X=X, V=V)
            else:
                clusters[key]["fam"].add(fam)
    sb, sbv = body_bary(10, np.array([tref]))
    obs_by_trk = [[] for _ in range(len(trk["t"]))]
    for i, k in enumerate(obs["trk_id"]):
        obs_by_trk[k].append(i)
    _G.update(obs=obs, tref=tref, sb=sb[0], sbv=sbv[0], night=trk["night"], p=p,
              obs_by_trk=[np.array(x, int) for x in obs_by_trk])
    items = [(k, v["X"], v["V"]) for k, v in clusters.items()]
    t = time.time()
    with ctx.Pool(nproc) as pool:
        fits = pool.map(_fit_one, items, chunksize=4)
    T["fit"] = time.time() - t
    good = []
    errs = [r for _, r in fits if isinstance(r, str)]
    if errs:
        log(f"fit errors: {len(errs)} first: {errs[0]}")
    for key, r in fits:
        if r is None or isinstance(r, str) or not (p["a_lo"] < r["a"] < p["a_hi"]):
            continue
        r["fam"] = sorted(clusters[key]["fam"])
        good.append(r)
    good.sort(key=lambda r: (-len(r["tracklets"]), r["rms"]))
    used = set()
    final = []
    for r in good:
        s = set(int(x) for x in r["tracklets"])
        if s & used:
            continue
        used |= s
        final.append(r)
    src = trk["src"]
    links = []
    for r in final:
        ss = src[r["tracklets"]]
        u, c = np.unique(ss, return_counts=True)
        links.append(dict(srcs={int(a): int(b) for a, b in zip(u, c)}, n_trk=len(r["tracklets"]),
                          nights=int(r["nights"]), rms=float(r["rms"]), a=r["a"], e=r["e"], inc=r["inc"],
                          fam=r["fam"], pure=len(u) == 1, tracklets=[int(x) for x in r["tracklets"]]))
    per_src = {}
    for s_ in np.unique(src[src >= 0]):
        m = src == s_
        per_src[int(s_)] = dict(n_trk=int(m.sum()), n_nights=int(len(np.unique(trk["night"][m]))))
    for key in clusters:
        ss = np.unique(src[list(key)])
        if len(ss) == 1 and ss[0] >= 0:
            per_src[int(ss[0])]["pure_cluster"] = True
        for s_ in ss:
            if s_ >= 0:
                per_src[int(s_)]["in_cluster"] = True
    for L in links:
        if L["pure"]:
            s_ = next(iter(L["srcs"]))
            if s_ >= 0:
                nn = L["nights"]
                if nn >= p["min_nights"]:
                    per_src[s_]["recovered"] = True
                    per_src[s_]["link"] = dict(nights=nn, rms=L["rms"], a=L["a"], e=L["e"], fam=L["fam"],
                                               n_trk_linked=L["n_trk"])
        else:
            for s_ in L["srcs"]:
                if s_ >= 0:
                    per_src[s_].setdefault("contaminated", True)
    summary = dict(t0=t0, W=W, n_itf_trk=int((src < 0).sum()), n_inj_trk=int((src >= 0).sum()),
                   n_obs=int(len(obs["mjd"])), n_clusters=len(clusters), oversize=oversize,
                   n_fit_ok=len(good), n_links=len(links),
                   n_links_itf_only=sum(1 for L in links if L["pure"] and -1 in L["srcs"]),
                   n_links_mixed=sum(1 for L in links if not L["pure"]), times=T)
    log(f"t0={t0} trk={len(src)} clusters={len(clusters)} oversize={oversize} fit_ok={len(good)} links={len(links)} "
        f"itf_only={summary['n_links_itf_only']} mixed={summary['n_links_mixed']} times={ {k: round(v, 1) for k, v in T.items()} }")
    return dict(summary=summary, links=links, per_src=per_src, trk_src=src, trk=trk)
