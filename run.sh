#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || { python3.12 -m venv .venv; .venv/bin/pip install -q numpy scipy astropy jplephem rebound matplotlib requests pandas; }
mkdir -p data logs
[ -f data/itf.txt.gz ] || curl -s -o data/itf.txt.gz https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz
[ -f data/ObsCodes.html ] || curl -s -o data/ObsCodes.html https://www.minorplanetcenter.net/iau/lists/ObsCodes.html
[ -f data/de440s.bsp ] || curl -s -o data/de440s.bsp https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp
[ -f data/itf_parsed.npz ] || .venv/bin/python prep_itf.py
.venv/bin/python fetch_known.py
[ -f data/known/windows_truth.json ] || .venv/bin/python horizons_truth.py
[ -f results_known_diag.json ] || .venv/bin/python diag_known.py
.venv/bin/python run.py 2>&1 | tee -a logs/run_main.log
.venv/bin/python report.py
