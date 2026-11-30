import time
import multiprocessing as mp
import numpy as np
from window import itf, select, build, add_ref
from linker import Linker, geo_grid, helio_grid
from fit import fit_link
from ephem import body_bary
from kepler import semimajor, state_to_elements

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

def run(t0, W, injected, params=None, nproc=10, families=("geo", "helio"), log=print):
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
