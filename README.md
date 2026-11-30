# Earth's hidden moons: pilot

A search of the Minor Planet Center's Isolated Tracklet File (ITF), the MPC's file of detections never linked to any object, for small bodies that share Earth's orbit: quasi-satellites, Earth Trojans and temporarily captured mini-moons.

This pilot tests one question: can a linker restricted to Earth-like orbits recover the known Earth companions from unlinked detections?

## Result: PASS

| | Recovered |
|---|---|
| Known co-orbitals (quasi-satellites + Trojans) | **8 / 8** (bar: 70%, set before running) |
| Known mini-moons | 2 / 2 |
| Synthetic co-orbitals with 3+ nights | 134 / 166 (81%) |
| False links from ITF data alone (11 windows, 57,900 tracklets) | 0 |

| Object | Type | Linked tracklets / nights | RMS (") | a (au) | e |
|---|---|---|---|---|---|
| 2004 GU9 (Cardea) | quasi-satellite | 19 / 8 | 0.44 | 1.0003 | 0.137 |
| 2016 HO3 (Kamoʻoalewa) | quasi-satellite | 13 / 9 | 0.34 | 1.0009 | 0.104 |
| 2006 FV35 | quasi-satellite | 6 / 6 | 0.22 | 1.0013 | 0.379 |
| 2013 LX28 | quasi-satellite | 4 / 3 | 0.11 | 0.9997 | 0.453 |
| 2014 OL339 | quasi-satellite | 3 / 3 | 0.94 | 0.978 | 0.247 |
| 2023 FW13 | quasi-satellite | 4 / 3 | 0.23 | 0.9999 | 0.177 |
| 2025 PN7 | quasi-satellite | 3 / 3 | 0.09 | 1.0009 | 0.108 |
| 2020 XL5 | Earth Trojan | 4 / 3 | 0.40 | 1.038 | 0.399 |
| 2020 CD3 | mini-moon | 19 / 12 | 0.35 | 1.035 | 0.048 |
| 2024 PT5 | mini-moon | 18 / 13 | 0.36 | 1.013 | 0.022 |

2010 TK7 was not tested: it has only 2 nights in any 15-day window. Every link is pure, so no ITF tracklet was merged into a known object.

![Recovered companions](fig_known_corotating.png)
![Injection efficiency](fig_injection_efficiency.png)

## Method

1. Parse the ITF (8.9M observations) and group detections into nightly tracklets.
2. For each 15-day window, mix in the known object's MPC observations as unlabeled tracklets, plus 100 synthetic co-orbitals.
3. Link with a HelioLinC-style search restricted to Earth-like orbits: guess a distance (heliocentric 0.80 to 1.20 au, or geocentric 0.005 to 2.5 au), keep states with 0.9 < a < 1.1 au, propagate to a common time and cluster.
4. Fit each cluster with an N-body model (REBOUND, DE440, light-time, topocentric observer). Keep links with RMS ≤ 2", ≥ 3 nights and 0.95 < a < 1.05 au.
5. Run each window three ways: with the known object, with synthetic objects, and on ITF data alone.

Settings were tuned on one synthetic-only development window (MJD 57100) and frozen before any test window ran.

## Limitations

- 11 short windows, not the full 12-year search. No new objects were expected or found.
- Synthetic coverage is approximate: an injected object is observed only inside the field of a real ITF tracklet from the same site and night.
- Short arcs give rough orbits (2014 OL339, 2020 XL5).

## Next

- Add a two-body pre-filter before the N-body fit (about 5 to 10 times faster).
- Widen the heliocentric grid to 0.7 to 1.5 au.
- Run sliding windows over the full ITF, check survivors in ZTF, Pan-STARRS and DECam images, and reject rocket bodies by area-to-mass ratio.

## Run

```
./run.sh
```

Downloads the ITF, MPC observations, observatory codes and the DE440s ephemeris, then runs every window and writes `results_summary.json` and the figures. Finished windows in `results/` are skipped. Full run: about 95 minutes on an 11-core laptop.

Data: [MPC ITF](https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz) (29 Nov 2026), [MPC observations API](https://data.minorplanetcenter.net/api/get-obs), [JPL DE440s](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp), [JPL Horizons](https://ssd.jpl.nasa.gov/api/horizons.api) (reference states for checks only).

Jacob Crainic and Brandon Yee, Nyxius Labs.
