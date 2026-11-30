import json, numpy as np
from ephem import body_bary
from obs80 import read_file
from window import build, select, add_ref
from fit import gauss_newton
from kepler import state_to_elements
T = json.load(open("data/known/windows_truth.json"))
rows = {}
for name, w in T.items():
    d = read_file("data/known/" + name.replace(" ", "_") + ".obs80")
    d = select(d, w["t0"], w["t0"] + 15)
    trk, obs = build({k: v[:0] for k, v in d.items()}, [(0, d)])
    s = np.array(w["state_bary"]); tref = w["tref"]
    r = gauss_newton(tref, s, obs["tdb"], obs["obs_bary"], obs["u"], iters=1)
    E, Ev = body_bary(399, np.array([tref])); S, Sv = body_bary(10, np.array([tref]))
    g = s[:3] - E[0]; gv = s[3:] - Ev[0]; h = s[:3] - S[0]; hv = s[3:] - Sv[0]
    dd = np.linalg.norm(g); ddot = g @ gv / dd; rr = np.linalg.norm(h); rdot = h @ hv / rr
    a, e, inc = state_to_elements(h, hv)
    rows[name] = dict(n_trk=len(trk["t"]), nights=len(set(trk["night"].tolist())), oracle_rms=float(r[1]),
                      delta=float(dd), delta_dot=float(ddot), r=float(rr), r_dot=float(rdot), a=float(a), e=float(e))
    print(f"{name:11s} trk={len(trk['t'])} nights={rows[name]['nights']} oracle_rms={r[1]:.2f}\" Delta={dd:.4f} Ddot={ddot:+.5f} r={rr:.4f} rdot={rdot:+.5f} a={a:.4f} e={e:.3f}")
json.dump(rows, open("results_known_diag.json", "w"), indent=1)
