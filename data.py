import json
import pathlib
import urllib.request
import numpy as np
import requests
from moons import (read_file, group_tracklets, summarize, select, build, gauss_newton,
                   body_bary, state_to_elements)

W = 15.0
OBJECTS = {
    "2004 GU9": "QS", "2016 HO3": "QS", "2006 FV35": "QS", "2013 LX28": "QS",
    "2014 OL339": "QS", "2023 FW13": "QS", "2025 PN7": "QS",
    "2010 TK7": "Trojan", "2020 XL5": "Trojan",
    "2020 CD3": "minimoon", "2024 PT5": "minimoon",
}
FILES = {
    "data/itf.txt.gz": "https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz",
    "data/ObsCodes.html": "https://www.minorplanetcenter.net/iau/lists/ObsCodes.html",
    "data/de440s.bsp": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp",
}
KNOWN = pathlib.Path("data/known")


def download():
    KNOWN.mkdir(parents=True, exist_ok=True)
    for path, url in FILES.items():
        if not pathlib.Path(path).exists():
            urllib.request.urlretrieve(url, path)
    if not pathlib.Path("data/itf_parsed.npz").exists():
        d = read_file("data/itf.txt.gz")
        np.savez("data/itf_parsed.npz", **d)
    for name in OBJECTS:
        f = KNOWN / (name.replace(" ", "_") + ".obs80")
        if f.exists():
            continue
        r = requests.get("https://data.minorplanetcenter.net/api/get-obs",
                         json={"desigs": [name], "output_format": ["OBS80"]}, timeout=120)
        r.raise_for_status()
        f.write_text(r.json()[0]["OBS80"])
    json.dump(OBJECTS, open(KNOWN / "objects.json", "w"), indent=1)


def best_windows():
    path = KNOWN / "windows_truth.json"
    if path.exists():
        return
    out = {}
    for name, kind in OBJECTS.items():
        d = read_file(KNOWN / (name.replace(" ", "_") + ".obs80"))
        tr = summarize(d, group_tracklets(d, use_trk=False))
        nights = np.floor(np.array([x[1] for x in tr]))
        best = (0, None)
        for t0 in np.unique(nights):
            k = len(np.unique(nights[(nights >= t0) & (nights < t0 + W)]))
            if k > best[0]:
                best = (k, float(t0))
        tref = best[1] + W / 2
        url = ("https://ssd.jpl.nasa.gov/api/horizons.api?format=json&COMMAND='DES=" + name.replace(" ", "%20") +
               "%3B'&EPHEM_TYPE=VECTORS&CENTER='500@0'&START_TIME='JD" + f"{tref + 2400000.5:.4f}" + "'&STOP_TIME='JD" +
               f"{tref + 2400000.6:.4f}" + "'&STEP_SIZE='1d'&REF_PLANE=FRAME&OUT_UNITS=AU-D&VEC_TABLE=2&CSV_FORMAT=YES&TIME_TYPE=TDB")
        txt = requests.get(url, timeout=60).json()["result"]
        row = txt.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()[0].split(",")
        out[name] = dict(kind=kind, t0=best[1], nights=best[0], tref=tref,
                         state_bary=[float(x) for x in row[2:8]], horizons_url=url)
    json.dump(out, open(path, "w"), indent=1)


def check_fits():
    path = pathlib.Path("results_known_diag.json")
    if path.exists():
        return
    T = json.load(open(KNOWN / "windows_truth.json"))
    rows = {}
    for name, w in T.items():
        d = select(read_file(KNOWN / (name.replace(" ", "_") + ".obs80")), w["t0"], w["t0"] + W)
        trk, obs = build({k: v[:0] for k, v in d.items()}, [(0, d)])
        s = np.array(w["state_bary"]); tref = w["tref"]
        r = gauss_newton(tref, s, obs["tdb"], obs["obs_bary"], obs["u"], iters=1)
        E, Ev = body_bary(399, np.array([tref])); S, Sv = body_bary(10, np.array([tref]))
        g = s[:3] - E[0]; gv = s[3:] - Ev[0]; h = s[:3] - S[0]; hv = s[3:] - Sv[0]
        dd = np.linalg.norm(g); rr = np.linalg.norm(h)
        a, e, _ = state_to_elements(h, hv)
        rows[name] = dict(n_trk=len(trk["t"]), nights=len(set(trk["night"].tolist())), oracle_rms=float(r[1]),
                          delta=float(dd), delta_dot=float(g @ gv / dd), r=float(rr), r_dot=float(h @ hv / rr),
                          a=float(a), e=float(e))
    json.dump(rows, open(path, "w"), indent=1)


if __name__ == "__main__":
    download()
    best_windows()
    check_fits()
