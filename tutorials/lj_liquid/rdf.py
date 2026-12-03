"""Radial distribution function g(r) from an .xyz trajectory.

Usage:  python rdf.py traj.xyz --box Lx Ly Lz [--every 10] [--nbins 200]

The box lengths default to those of the tutorial (N = 1000, rho* = 0.8, cubic box).
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt


def read_xyz(path):
    """Return an array of shape (n_frames, n_atoms, 3)."""
    frames = []
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            n = int(line)
            f.readline()  # comment line
            frames.append(np.loadtxt([f.readline() for _ in range(n)], usecols=(1, 2, 3)))
    return np.array(frames)


L = (1000 / 0.8) ** (1 / 3)  # cubic box side for N = 1000 at rho* = 0.8
p = argparse.ArgumentParser()
p.add_argument("traj")
p.add_argument("--box", nargs=3, type=float, default=[L, L, L])
p.add_argument("--every", type=int, default=10, help="use every n-th frame")
p.add_argument("--nbins", type=int, default=200)
args = p.parse_args()

box = np.array(args.box)
pos = read_xyz(args.traj)[:: args.every]
n_frames, n = pos.shape[:2]
rho = n / box.prod()
r_max = box.min() / 2
edges = np.linspace(0, r_max, args.nbins + 1)
hist = np.zeros(args.nbins)

i, j = np.triu_indices(n, k=1)  # every pair once
for frame in pos:
    d = frame[i] - frame[j]
    d -= box * np.round(d / box)  # minimum image convention
    hist += np.histogram(np.linalg.norm(d, axis=1), bins=edges)[0]

r = 0.5 * (edges[1:] + edges[:-1])
shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
g = 2 * hist / (n_frames * n * rho * shell)  # x2: each pair counted once

np.savetxt("rdf.dat", np.column_stack([r, g]), header="r  g(r)")
plt.plot(r, g)
plt.axhline(1, color="grey", lw=0.8, ls="--")
plt.xlabel(r"$r/\sigma$")
plt.ylabel(r"$g(r)$")
plt.title(r"LJ liquid, $\rho^*=0.8$, $T^*=1.0$")
plt.savefig("rdf.png", dpi=150, bbox_inches="tight")
print(f"first peak: g = {g.max():.2f} at r = {r[g.argmax()]:.2f}")
