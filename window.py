import numpy as np
from ephem import utc_to_tdb, observer_helio, body_bary, obscodes
from tracklets import group_tracklets, summarize, unit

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
