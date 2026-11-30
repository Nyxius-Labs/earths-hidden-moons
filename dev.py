import sys, json, numpy as np
from window import itf, select, build, add_ref
from synth import inject
import pipeline
t0 = float(sys.argv[1]); W = 15.0
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
rng = np.random.default_rng(12345)
trk0, obs0 = build(select(itf(), t0, t0 + W), [])
inj, truth = inject(rng, 150, t0, W, trk0, obs0, 1000)
det = [x for x in truth if x["n_nights"] >= 3]
print("synthetic", len(truth), "with tracklets", len(inj), "detectable(>=3 nights)", len(det))
R = pipeline.run(t0, W, inj, params)
rec = [s for s in det if R["per_src"].get(s["src"], {}).get("recovered")]
print("recovered", len(rec), "/", len(det), "contaminated", sum(1 for s in det if R["per_src"].get(s["src"], {}).get("contaminated") and not R["per_src"].get(s["src"], {}).get("recovered")))
import collections
print("nights hist", sorted(collections.Counter(min(s["n_nights"], 9) for s in truth).items()))
for s in det[:0]:
    ps = R["per_src"].get(s["src"], {})
    print(f'  src={s["src"]} H={s["H"]:.1f} D={s["delta_mid"]:.3f} e={s["e"]:.2f} nights={s["n_nights"]} rec={ps.get("recovered", False)} cont={ps.get("contaminated", False)} {ps.get("link", "")}')
