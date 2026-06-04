import os
import sys

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cgdnb import (
    LangevinSystem,
    Mesh,
    TransitionPathMesh,
    committor,
    probability_last_A_from_committor,
    probability_reactive_from_committor,
    reactive_current_from_committor,
    reactive_rate_from_committor,
)


def build_rectangular_mesh(xmin, xmax, ymin, ymax, nx, ny):
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    xv, yv = np.meshgrid(xs, ys, indexing="xy")
    pts = np.column_stack([xv.ravel(), yv.ravel()])
    tri = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            idx = j * nx + i
            i0 = idx
            i1 = idx + 1
            i2 = idx + nx
            i3 = idx + nx + 1
            tri.append([i0, i1, i3])
            tri.append([i0, i3, i2])
    tri = np.asarray(tri, dtype=int)
    return Mesh(pts=pts, tri=tri)


def make_langevin_double_well():
    def Hamiltonian(x, y):
        return x**4 / 4.0 - x**2 / 2.0 + y**2 / 2.0

    def driftfree(x, y):
        return np.array([0.0, 1.0], dtype=float)

    def kinetic(x, y):
        return y**2 / 2.0

    return LangevinSystem(
        Hamiltonian=Hamiltonian,
        driftfree=driftfree,
        kinetic=kinetic,
        gamma=1.0,
        beta=5.0,
    )


def run_tpt_demo():
    sys = make_langevin_double_well()

    mesh = build_rectangular_mesh(
        xmin=-2.0,
        xmax=2.0,
        ymin=-2.0,
        ymax=2.0,
        nx=41,
        ny=41,
    )

    tpmesh = TransitionPathMesh(
        mesh=mesh,
        Amesh=mesh,
        Bmesh=mesh,
        point_a=(-1.0, 0.0),
        point_b=(1.0, 0.0),
        radii=(0.4, 0.4),
        density=0.1,
    )

    q = committor(sys, tpmesh)

    Rcurr, Rrate = reactive_current_from_committor(sys, q)
    kr = reactive_rate_from_committor(sys, q)
    prob_reactive = probability_reactive_from_committor(sys, q)
    prob_last_A = probability_last_A_from_committor(sys, q)

    print("Reactive rate Rrate =", Rrate)
    print("Reactive rate kr    =", kr)
    print("Probability reactive =", prob_reactive)
    print("Probability last visited A =", prob_last_A)

    pts = mesh.pts
    tri = mesh.tri
    qf = q.forward

    output_dir = os.path.join("paper", "output")
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(6, 4))
    tpc = plt.tricontourf(pts[:, 0], pts[:, 1], tri, qf, levels=21, cmap="viridis")
    plt.colorbar(tpc, label="forward committor q")
    plt.scatter([-1.0, 1.0], [0.0, 0.0], c="red", s=40)
    plt.xlabel("x")
    plt.ylabel("p")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_tpt_committor.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    skip = max(1, len(pts) // 200)
    plt.triplot(pts[:, 0], pts[:, 1], tri, color="lightgray", linewidth=0.3)
    plt.quiver(
        pts[::skip, 0],
        pts[::skip, 1],
        Rcurr[::skip, 0],
        Rcurr[::skip, 1],
        scale=20.0,
        width=0.003,
        color="tab:blue",
    )
    plt.xlabel("x")
    plt.ylabel("p")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_tpt_reactive_current.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    run_tpt_demo()
