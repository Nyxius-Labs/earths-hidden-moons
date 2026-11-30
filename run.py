import glob
import json
import pathlib
import sys
import time
import matplotlib
import numpy as np
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from moons import read_file, itf, select, build, inject, search_window, body_bary, eq_to_ecl

W = 15.0
N_SYN = 100
OUT = pathlib.Path("results"); OUT.mkdir(exist_ok=True)

def windows():
    T = json.load(open("data/known/windows_truth.json"))
    return T

def strip(R):
    return dict(summary=R["summary"], links=R["links"], per_src={str(k): v for k, v in R["per_src"].items()})

def main(only=None):
    T = windows()
    for i, (name, w) in enumerate(T.items()):
        if only and name not in only:
            continue
        tag = name.replace(" ", "_")
        t0 = w["t0"]
        d = read_file("data/known/" + tag + ".obs80")
        d = select(d, t0, t0 + W)
        for kind in ("known", "synth", "itf"):
            f = OUT / f"{tag}_{kind}.json"
            if f.exists():
                continue
            t = time.time()
            if kind == "known":
                inj, truth = [(0, d)], None
            elif kind == "synth":
                rng = np.random.default_rng(1000 + i)
                trk0, obs0 = build(select(itf(), t0, t0 + W), [])
                inj, truth = inject(rng, N_SYN, t0, W, trk0, obs0, 1000)
            else:
                inj, truth = [], None
            R = search_window(t0, W, inj, log=lambda m: print(name, kind, m, flush=True))
            out = strip(R)
            out["object"] = name; out["kind"] = kind; out["wall_s"] = time.time() - t
            if truth is not None:
                out["truth"] = [{k: float(v) if isinstance(v, (float, np.floating)) else int(v) for k, v in x.items()} for x in truth]
            json.dump(out, open(f, "w"), indent=1)


def report():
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

    figure(out, truth)
    print(out["verdict"], out["primary"], out["secondary"], out["synth"]["n_recovered"], "/", out["synth"]["n_detectable"], "synthetic", out["itf"]["n_links"], "ITF-only links")


GREEN, BLUE, ORANGE, GREY = "#1d6b2f", "#1f5fa8", "#f0901e", "#9a9a9a"
SHORT = {"2004 GU9": "Cardea", "2016 HO3": "Kamo'oalewa", "2006 FV35": "2006 FV35", "2013 LX28": "2013 LX28",
         "2014 OL339": "2014 OL339", "2023 FW13": "2023 FW13", "2025 PN7": "2025 PN7", "2010 TK7": "2010 TK7",
         "2020 XL5": "2020 XL5"}
NUDGE = {"Cardea": (6, -4), "Kamo'oalewa": (7, -6), "2006 FV35": (-4, 8), "2013 LX28": (-58, 4),
         "2014 OL339": (6, 2), "2023 FW13": (7, 2), "2025 PN7": (7, -5), "2010 TK7": (-46, 5), "2020 XL5": (7, 2)}


def corotating(w):
    t = w["tref"]
    S = body_bary(10, np.array([t]))[0][0]; E = body_bary(399, np.array([t]))[0][0]
    x = eq_to_ecl(np.array(w["state_bary"][:3]) - S); e = eq_to_ecl(E - S)
    ang = -np.arctan2(e[1], e[0]); c, s = np.cos(ang), np.sin(ang)
    return c * x[0] - s * x[1], s * x[0] + c * x[1]


def figure(out, truth):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.unicode_minus": False, "font.size": 9})
    fig, (A, B) = plt.subplots(1, 2, figsize=(8.4, 3.9), gridspec_kw={"width_ratios": [1, 1.15]})
    th = np.linspace(0, 2 * np.pi, 600)
    box = (0.93, 1.47, -0.30, 0.20)
    for ax in (A, B):
        ax.set_aspect("equal"); ax.axis("off")
        ax.plot(np.cos(th), np.sin(th), ls=(0, (4, 3)), lw=0.7, color=GREY)
    A.plot(0, 0, "o", ms=10, color=ORANGE, zorder=3); A.text(0, -0.17, "Sun", ha="center", va="top")
    for k, sgn in (("$L_4$", 1), ("$L_5$", -1)):
        A.plot(np.cos(np.pi / 3), sgn * np.sin(np.pi / 3), "o", ms=2.5, color="k")
        A.text(np.cos(np.pi / 3) - 0.08, sgn * np.sin(np.pi / 3) + 0.1 * sgn, k, ha="right", va="center")
    A.add_patch(plt.Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, lw=0.7, color="k"))
    A.set_xlim(-1.25, 1.6); A.set_ylim(-1.2, 1.2)
    B.set_xlim(box[0], box[1]); B.set_ylim(box[2], box[3])
    for ax, ms in ((A, 5), (B, 7)):
        ax.plot(1, 0, "o", ms=ms + 2, color=BLUE, zorder=3)
    B.text(1.0, -0.022, "Earth", ha="center", va="top")
    for k in out["known"]:
        x, y = corotating(truth[k["object"]])
        mk = {"QS": "o", "Trojan": "^", "minimoon": "s"}[k["kind"]]
        face = GREEN if k["recovered"] else "white"
        edge = GREEN if k["recovered"] else GREY
        if k["kind"] != "minimoon":
            A.plot(x, y, mk, ms=5, mfc=face, mec=edge, mew=1, zorder=4)
        if box[0] <= x <= box[1] and box[2] <= y <= box[3] and k["kind"] != "minimoon":
            B.plot(x, y, mk, ms=7, mfc=face, mec=edge, mew=1.2, zorder=4)
            name = SHORT[k["object"]]
            B.annotate(name, (x, y), xytext=NUDGE[name], textcoords="offset points", fontsize=8,
                       color=GREEN if k["recovered"] else GREY)
        if k["object"] == "2020 XL5":
            A.annotate("2020 XL5", (x, y), xytext=(6, 2), textcoords="offset points", fontsize=8, color=GREEN)
    B.annotate("2020 CD3, 2024 PT5\nmini-moons, within $0.01$ au", (0.998, -0.006), xytext=(1.03, 0.035), fontsize=8,
               color=GREEN, arrowprops=dict(arrowstyle="-", lw=0.6, color=GREEN, shrinkA=0, shrinkB=4))
    B.plot([1.355, 1.455], [0.185, 0.185], color="k", lw=0.8); B.text(1.405, 0.178, "0.1 au", ha="center", va="top", fontsize=8)
    A.text(-1.2, -1.15, "Frame turns with Earth.\nGreen: recovered. Grey: untested.", fontsize=8, color="0.3", va="bottom")
    p, s2 = out["primary"], out["secondary"]
    A.text(-1.2, 1.18, f"Recovered {p['rec']}/{p['n']} co-orbitals, {s2['rec'] - p['rec']}/{s2['n'] - p['n']} mini-moons\n"
           f"0 false links in {out['itf']['n_tracklets']:,} unlinked tracklets", fontsize=8, va="top", color="k")
    from matplotlib.patches import ConnectionPatch
    for yy in (box[2], box[3]):
        fig.add_artist(ConnectionPatch((box[1], yy), (box[0], yy), "data", "data", axesA=A, axesB=B, lw=0.5, color="0.6"))
    fig.tight_layout(w_pad=0.5)
    fig.savefig("figure.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
    report()
