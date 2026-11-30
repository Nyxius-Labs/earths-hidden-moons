import json, glob, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ephem import body_bary
from kepler import eq_to_ecl

R = {}
for f in sorted(glob.glob("results/*.json")):
    r = json.load(open(f))
    R[(r["object"], r["kind"])] = r
truth = json.load(open("data/known/windows_truth.json"))
diag = json.load(open("results_known_diag.json"))
objs = json.load(open("data/known/objects.json"))
out = dict(known=[], synth={}, itf={}, runtime={})
for name, kind in objs.items():
    r = R.get((name, "known"))
    if r is None:
        continue
    ps = r["per_src"].get("0", {})
    out["known"].append(dict(object=name, kind=kind, window_start_mjd=truth[name]["t0"], n_trk=ps.get("n_trk", 0),
                             n_nights=ps.get("n_nights", 0), eligible=ps.get("n_nights", 0) >= 3,
                             recovered=bool(ps.get("recovered")), contaminated=bool(ps.get("contaminated")),
                             pure_cluster=bool(ps.get("pure_cluster")), in_cluster=bool(ps.get("in_cluster")),
                             link=ps.get("link"), delta=diag[name]["delta"], r=diag[name]["r"],
                             a_true=diag[name]["a"], e_true=diag[name]["e"], oracle_rms=diag[name]["oracle_rms"]))
co = [k for k in out["known"] if k["eligible"] and k["kind"] != "minimoon"]
allk = [k for k in out["known"] if k["eligible"]]
out["primary"] = dict(n=len(co), rec=sum(k["recovered"] for k in co))
out["secondary"] = dict(n=len(allk), rec=sum(k["recovered"] for k in allk))
out["primary"]["frac"] = out["primary"]["rec"] / max(1, out["primary"]["n"])
out["verdict"] = "PASS" if out["primary"]["frac"] >= 0.70 else "FAIL"
syn = []
for (name, kind), r in R.items():
    if kind != "synth":
        continue
    for t in r["truth"]:
        ps = r["per_src"].get(str(t["src"]), {})
        syn.append(dict(t, window=name, recovered=bool(ps.get("recovered")), contaminated=bool(ps.get("contaminated")),
                        n_nights_win=ps.get("n_nights", 0), pure_cluster=bool(ps.get("pure_cluster"))))
det = [s for s in syn if s["n_nights_win"] >= 3]
out["synth"] = dict(n_injected=len(syn), n_with_tracklets=sum(1 for s in syn if s["n_nights_win"] > 0),
                    n_detectable=len(det), n_recovered=sum(s["recovered"] for s in det),
                    n_contaminated=sum(1 for s in det if s["contaminated"] and not s["recovered"]),
                    false_links_in_synth_runs=sum(r["summary"]["n_links_mixed"] for (n, k), r in R.items() if k == "synth"),
                    per_window={n: [sum(1 for s in det if s["window"] == n), sum(s["recovered"] for s in det if s["window"] == n)] for n in objs})
nt = sum(r["summary"]["n_itf_trk"] for (n, k), r in R.items() if k == "itf")
nl = sum(r["summary"]["n_links"] for (n, k), r in R.items() if k == "itf")
out["itf"] = dict(n_windows=sum(1 for (n, k) in R if k == "itf"), n_tracklets=nt, n_obs=sum(r["summary"]["n_obs"] for (n, k), r in R.items() if k == "itf"),
                  n_links=nl, per_window={n: dict(trk=r["summary"]["n_itf_trk"], clusters=r["summary"]["n_clusters"], links=r["summary"]["n_links"],
                                                  link_list=[dict(nights=L["nights"], n_trk=L["n_trk"], rms=L["rms"], a=L["a"], e=L["e"], inc=L["inc"]) for L in r["links"]])
                                          for (n, k), r in R.items() if k == "itf"},
                  itf_only_links_in_known_runs=sum(r["summary"]["n_links_itf_only"] for (n, k), r in R.items() if k == "known"),
                  mixed_links_in_known_runs=sum(r["summary"]["n_links_mixed"] for (n, k), r in R.items() if k == "known"))
out["runtime"] = {f"{n}|{k}": dict(wall_s=r["wall_s"], **r["summary"]["times"]) for (n, k), r in R.items()}
out["runtime_total_s"] = sum(r["wall_s"] for r in R.values())
json.dump(out, open("results_summary.json", "w"), indent=1)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
bins = [3, 4, 5, 6, 8, 20]
x, y, n = [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    s = [d for d in det if lo <= d["n_nights_win"] < hi]
    if s:
        x.append(f"{lo}" if hi - lo == 1 else f"{lo}-{hi-1}"); y.append(np.mean([d["recovered"] for d in s])); n.append(len(s))
ax[0].bar(x, y, color="#4C72B0")
for i, (yy, nn) in enumerate(zip(y, n)):
    ax[0].text(i, yy + 0.02, f"n={nn}", ha="center", fontsize=8)
ax[0].set_ylim(0, 1.1); ax[0].set_xlabel("nights with tracklets in window"); ax[0].set_ylabel("fraction recovered")
ax[0].set_title("Synthetic co-orbitals")
edges = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2])
cx, cy, cn = [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = [d for d in det if lo <= d["delta_mid"] < hi]
    if s:
        cx.append(np.sqrt(lo * hi)); cy.append(np.mean([d["recovered"] for d in s])); cn.append(len(s))
ax[1].plot(cx, cy, "o-", color="#4C72B0")
for a_, b_, c_ in zip(cx, cy, cn):
    ax[1].text(a_, b_ + 0.04, f"{c_}", ha="center", fontsize=8)
ax[1].set_xscale("log"); ax[1].set_ylim(0, 1.1); ax[1].set_xlabel("distance from Earth at window mid (au)")
ax[1].set_title("Efficiency vs distance (objects with 3+ nights)")
fig.tight_layout(); fig.savefig("fig_injection_efficiency.png", dpi=160)

fig, ax = plt.subplots(figsize=(4.6, 4.6))
th = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(th), np.sin(th), color="0.8", lw=0.8)
ax.plot([1], [0], "o", color="#1f77b4", ms=7); ax.text(1.04, -0.08, "Earth", fontsize=8)
ax.plot([0], [0], "o", color="orange", ms=9)
for k in out["known"]:
    w = truth[k["object"]]; t = w["tref"]
    S = body_bary(10, np.array([t]))[0][0]; E = body_bary(399, np.array([t]))[0][0]
    x = eq_to_ecl(np.array(w["state_bary"][:3]) - S); e = eq_to_ecl(E - S)
    ang = -np.arctan2(e[1], e[0]); c, s_ = np.cos(ang), np.sin(ang)
    xr = np.array([c * x[0] - s_ * x[1], s_ * x[0] + c * x[1]])
    col = "#2ca02c" if k["recovered"] else ("#d62728" if k["eligible"] else "0.5")
    mk = "s" if k["kind"] == "minimoon" else ("^" if k["kind"] == "Trojan" else "o")
    ax.plot(xr[0], xr[1], mk, color=col, ms=6)
    ax.annotate(k["object"], xr, fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_aspect("equal"); ax.set_xlim(-0.2, 1.6); ax.set_ylim(-0.9, 0.9)
ax.set_xlabel("x (au), Sun-Earth line"); ax.set_ylabel("y (au)")
ax.set_title("Known companions at window mid (co-rotating frame)\ngreen recovered, red missed, grey <3 nights", fontsize=8)
fig.tight_layout(); fig.savefig("fig_known_corotating.png", dpi=160)
print(json.dumps({k: out[k] for k in ("primary", "secondary", "verdict", "synth")}, indent=1))
for k in out["known"]:
    print(k["object"], k["kind"], k["n_trk"], k["n_nights"], k["eligible"], k["recovered"], k["contaminated"], k["pure_cluster"], k["link"])
print("itf", {k: v for k, v in out["itf"].items() if k != "per_window"})
for n, v in out["itf"]["per_window"].items():
    print(n, v["trk"], v["clusters"], v["links"], v["link_list"])
print("runtime_total_s", out["runtime_total_s"])
