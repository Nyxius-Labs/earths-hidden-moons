import json, pathlib, requests, numpy as np
from obs80 import read_file
from tracklets import group_tracklets, summarize
W = 15.0
objs = json.load(open("data/known/objects.json"))
out = {}
for name, kind in objs.items():
    d = read_file("data/known/" + name.replace(" ", "_") + ".obs80")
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
    st = [float(x) for x in row[2:8]]
    out[name] = dict(kind=kind, t0=best[1], nights=best[0], tref=tref, state_bary=st, horizons_url=url)
    print(name, best, st[:3])
json.dump(out, open("data/known/windows_truth.json", "w"), indent=1)
