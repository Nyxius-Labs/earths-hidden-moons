import numpy as np
from obs80 import read_file
d = read_file("data/itf.txt.gz")
np.savez("data/itf_parsed.npz", **d)
print("rows", len(d["mjd"]))
y = np.floor((d["mjd"] - 51544.5) / 365.25 + 2000).astype(int)
u, c = np.unique(y, return_counts=True)
print(dict(zip(u.tolist(), c.tolist())))
u, c = np.unique(d["code"], return_counts=True)
o = np.argsort(-c)[:15]
print([(u[i], int(c[i])) for i in o])
