"""Mean squared displacement and diffusion coefficient (Einstein relation).

    MSD(t) = < |r_i(t0 + t) - r_i(t0)|^2 >   (average over particles i and origins t0)
    D      = lim_{t -> inf} MSD(t) / (6 t)

Usage:  python msd.py traj.xyz --box Lx Ly Lz [--dt 0.005] [--dump-every 10]

The .xyz positions are wrapped into the periodic box. They are unwrapped here by
adding up the minimum-image displacement between consecutive frames, which is valid
as long as no particle moves more than half a box length between two frames.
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
p.add_argument("--dt", type=float, default=0.005, help="MD timestep")
p.add_argument("--dump-every", type=int, default=10, help="steps between frames")
args = p.parse_args()

box = np.array(args.box)
pos = read_xyz(args.traj)
step = np.diff(pos, axis=0)
step -= box * np.round(step / box)  # undo jumps across the periodic boundary
pos = np.concatenate([pos[:1], pos[0] + np.cumsum(step, axis=0)])
n_frames = len(pos)
lags = np.arange(1, n_frames // 2)  # longer lags have too few time origins
msd = np.array([np.mean(np.sum((pos[k:] - pos[:-k]) ** 2, axis=2)) for k in lags])
t = lags * args.dt * args.dump_every

# Fit the linear (diffusive) regime: second half of the lag range
fit = t > t[-1] / 2
slope, intercept = np.polyfit(t[fit], msd[fit], 1)
D = slope / 6

np.savetxt("msd.dat", np.column_stack([t, msd]), header="t  MSD")
plt.loglog(t, msd, label="MSD")
plt.loglog(t[fit], slope * t[fit] + intercept, "--", label=rf"fit $6Dt$, $D={D:.3f}$")
plt.loglog(t[:15], 3 * 1.0 * t[:15] ** 2, ":", color="grey", label=r"ballistic $3k_BTt^2/m$")
plt.xlabel(r"$t/\tau$")
plt.ylabel(r"MSD $/\sigma^2$")
plt.title(r"LJ liquid, $\rho^*=0.8$, $T^*=1.0$")
plt.legend()
plt.savefig("msd.png", dpi=150, bbox_inches="tight")
print(f"D = {D:.4f} sigma^2/tau")
