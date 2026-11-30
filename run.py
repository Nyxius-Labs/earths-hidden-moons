import json, sys, time, pathlib
import numpy as np
from obs80 import read_file
from window import itf, select, build
from synth import inject
import pipeline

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
            R = pipeline.run(t0, W, inj, log=lambda m: print(name, kind, m, flush=True))
            out = strip(R)
            out["object"] = name; out["kind"] = kind; out["wall_s"] = time.time() - t
            if truth is not None:
                out["truth"] = [{k: float(v) if isinstance(v, (float, np.floating)) else int(v) for k, v in x.items()} for x in truth]
            json.dump(out, open(f, "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1:] or None)
