import numpy as np
from ephem import GM_SUN

def semimajor(x, v, mu=GM_SUN):
    r = np.linalg.norm(x, axis=-1)
    v2 = np.einsum("...i,...i->...", v, v)
    return 1.0 / (2.0 / r - v2 / mu)

def propagate(x, v, dt, mu=GM_SUN):
    r0 = np.linalg.norm(x, axis=-1)
    a = semimajor(x, v, mu)
    n = np.sqrt(mu / a**3)
    sig = np.einsum("...i,...i->...", x, v) / np.sqrt(mu)
    sa = np.sqrt(a)
    M = n * dt
    E = M.copy()
    for _ in range(30):
        s, c = np.sin(E), np.cos(E)
        f = E + sig / sa * (1 - c) - (1 - r0 / a) * s - M
        fp = 1 + sig / sa * s - (1 - r0 / a) * c
        dE = f / fp
        E = E - dE
        if np.all(np.abs(dE) < 1e-12):
            break
    s, c = np.sin(E), np.cos(E)
    f = 1 - a / r0 * (1 - c)
    g = dt + (s - E) / n
    r = a + (r0 - a) * c + sig * sa * s
    fd = -np.sqrt(mu * a) / (r * r0) * s
    gd = 1 - a / r * (1 - c)
    return f[..., None] * x + g[..., None] * v, fd[..., None] * x + gd[..., None] * v

def elements_to_state(a, e, inc, Om, om, M, mu=GM_SUN):
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nu))
    xo = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros_like(r)], -1)
    vo = np.stack([-np.sqrt(mu / p) * np.sin(nu), np.sqrt(mu / p) * (e + np.cos(nu)), np.zeros_like(r)], -1)
    cO, sO, ci, si, co, so = np.cos(Om), np.sin(Om), np.cos(inc), np.sin(inc), np.cos(om), np.sin(om)
    R = np.stack([
        np.stack([cO * co - sO * so * ci, -cO * so - sO * co * ci, sO * si], -1),
        np.stack([sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si], -1),
        np.stack([so * si, co * si, ci], -1)], -2)
    return np.einsum("...ij,...j->...i", R, xo), np.einsum("...ij,...j->...i", R, vo)

def state_to_elements(x, v, mu=GM_SUN):
    r = np.linalg.norm(x, axis=-1)
    h = np.cross(x, v)
    hn = np.linalg.norm(h, axis=-1)
    a = semimajor(x, v, mu)
    ev = np.cross(v, h) / mu - x / r[..., None]
    e = np.linalg.norm(ev, axis=-1)
    inc = np.arccos(np.clip(h[..., 2] / hn, -1, 1))
    return a, e, inc

EPS = np.radians(23.43927944)
def ecl_to_eq(x):
    c, s = np.cos(EPS), np.sin(EPS)
    return np.stack([x[..., 0], c * x[..., 1] - s * x[..., 2], s * x[..., 1] + c * x[..., 2]], -1)
def eq_to_ecl(x):
    c, s = np.cos(EPS), np.sin(EPS)
    return np.stack([x[..., 0], c * x[..., 1] + s * x[..., 2], -s * x[..., 1] + c * x[..., 2]], -1)
