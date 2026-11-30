import numpy as np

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
