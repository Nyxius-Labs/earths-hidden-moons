import gzip
import numpy as np

KEEP_NOTE2 = set("CBcP ")

def _f(s, default=np.nan):
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return default

def parse_lines(lines):
    rows = []
    for ln in lines:
        ln = ln.rstrip("\n")
        if len(ln) < 80:
            ln = ln.ljust(80)
        if ln[14] not in KEEP_NOTE2:
            continue
        try:
            y = int(ln[15:19]); m = int(ln[20:22]); d = float(ln[23:32])
            rh = int(ln[32:34]); rm = int(ln[35:37]); rs = float(ln[38:44])
            sg = -1.0 if ln[44] == "-" else 1.0
            dd = int(ln[45:47]); dm = int(ln[48:50]); ds = float(ln[51:56])
        except ValueError:
            continue
        yy = y + 4800 - (14 - m) // 12
        mm = m + 12 * ((14 - m) // 12) - 3
        jdn = 1 + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
        mjd = jdn - 2400002 + d
        ra = 15.0 * (rh + rm / 60.0 + rs / 3600.0)
        dec = sg * (dd + dm / 60.0 + ds / 3600.0)
        rows.append((mjd, ra, dec, _f(ln[65:70]), ln[70], ln[77:80], ln[5:12].strip(), ln[0:5].strip()))
    return rows

def to_arrays(rows):
    if not rows:
        return dict(mjd=np.zeros(0), ra=np.zeros(0), dec=np.zeros(0), mag=np.zeros(0),
                    band=np.zeros(0, "U1"), code=np.zeros(0, "U3"), trk=np.zeros(0, "U7"), num=np.zeros(0, "U5"))
    mjd, ra, dec, mag, band, code, trk, num = zip(*rows)
    return dict(mjd=np.array(mjd), ra=np.array(ra), dec=np.array(dec), mag=np.array(mag),
                band=np.array(band, "U1"), code=np.array(code, "U3"), trk=np.array(trk, "U7"), num=np.array(num, "U5"))

def read_file(path, chunk=500000):
    op = gzip.open if str(path).endswith(".gz") else open
    parts = []
    with op(path, "rt", encoding="latin-1") as fh:
        buf = []
        for ln in fh:
            buf.append(ln)
            if len(buf) >= chunk:
                parts.append(to_arrays(parse_lines(buf)))
                buf = []
        parts.append(to_arrays(parse_lines(buf)))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
