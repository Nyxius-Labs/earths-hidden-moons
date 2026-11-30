import numpy as np
import rebound
from ephem import GM, body_bary, C_AUD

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
