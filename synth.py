import numpy as np
from scipy.interpolate import CubicSpline
from ephem import body_bary, C_AUD, GM_SUN
from kepler import ecl_to_eq, state_to_elements
from fit import integrate_states
from tracklets import unit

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
