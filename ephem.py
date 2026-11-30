import numpy as np
from functools import lru_cache
from jplephem.spk import SPK
from astropy.time import Time
from astropy.coordinates import EarthLocation
import astropy.units as u

AU_KM = 149597870.7
C_AUD = 173.1446326846693
GM_SUN = 2.959122082855911e-4
GM = {
    10: GM_SUN,
    1: GM_SUN / 6023657.9,
    2: GM_SUN / 408523.72,
    399: GM_SUN / 332946.0487,
    301: GM_SUN / 332946.0487 / 81.300568,
    4: GM_SUN / 3098703.59,
    5: GM_SUN / 1047.348644,
    6: GM_SUN / 3497.9018,
    7: GM_SUN / 22902.951,
    8: GM_SUN / 19412.26,
}
_K = None

def kernel():
    global _K
    if _K is None:
        _K = SPK.open("data/de440s.bsp")
        for seg in _K.segments:
            seg._data
    return _K

def body_bary(body, tdb_mjd):
    k = kernel()
    jd = np.asarray(tdb_mjd, float) + 2400000.5
    if body in (399, 301):
        p1, v1 = k[0, 3].compute_and_differentiate(jd)
        p2, v2 = k[3, body].compute_and_differentiate(jd)
        p, v = p1 + p2, v1 + v2
    else:
        p, v = k[0, body].compute_and_differentiate(jd)
    return (np.asarray(p).T / AU_KM, np.asarray(v).T / AU_KM)

def utc_to_tdb(mjd_utc):
    return Time(np.asarray(mjd_utc, float), format="mjd", scale="utc").tdb.mjd

@lru_cache(None)
def obscodes():
    out = {}
    for ln in open("data/ObsCodes.html", encoding="latin-1"):
        if len(ln) < 30 or ln.startswith("<") or ln.startswith("Code"):
            continue
        c = ln[0:3]
        try:
            lon = float(ln[3:13]); cp = float(ln[13:21]); sp = float(ln[21:30])
        except ValueError:
            continue
        out[c] = (lon, cp, sp)
    return out

def observer_helio(codes, mjd_utc, tdb):
    oc = obscodes()
    n = len(tdb)
    gp = np.full((n, 3), np.nan); gv = np.full((n, 3), np.nan)
    codes = np.asarray(codes)
    for c in np.unique(codes):
        m = codes == c
        if c not in oc:
            continue
        lon, cp, sp = oc[c]
        R = 6378.137
        lam = np.radians(lon)
        loc = EarthLocation.from_geocentric(R * cp * np.cos(lam), R * cp * np.sin(lam), R * sp, unit=u.km)
        t = Time(np.asarray(mjd_utc)[m], format="mjd", scale="utc")
        p, v = loc.get_gcrs_posvel(t)
        gp[m] = p.xyz.to_value(u.km).T / AU_KM
        gv[m] = v.xyz.to_value(u.km / u.day).T / AU_KM
    ep, ev = body_bary(399, tdb)
    sp_, sv_ = body_bary(10, tdb)
    return ep - sp_ + gp, ev - sv_ + gv, ep - sp_, ev - sv_
