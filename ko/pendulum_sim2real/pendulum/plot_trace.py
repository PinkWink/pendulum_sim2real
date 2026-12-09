"""기록(CSV) 두 개를 겹쳐 그림. 시뮬레이터를 켜지 않음.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/plot_trace.py 시뮬.csv 실물.csv
    옵션: --zoom 0.4 (처음 0.4초만 크게)  --out 그림.png (기본: pendulum/trace.png)

CSV 는 play.py --trace · run_on_real.py --trace 가 만든 것 (time, pendulum_deg, arm_deg, action).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("sim")
parser.add_argument("real")
parser.add_argument("--zoom", type=float, default=0.0, help="처음 이 시간만 그림 [초]. 0 이면 전체")
parser.add_argument("--out", default=None)
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
out = args.out or os.path.join(HERE, "trace.png")
sim = np.loadtxt(args.sim, delimiter=",", skiprows=1)
real = np.loadtxt(args.real, delimiter=",", skiprows=1)
if args.zoom > 0:
    sim, real = sim[sim[:, 0] <= args.zoom], real[real[:, 0] <= args.zoom]
fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), dpi=120, sharex=True)
for ax, col, name in zip(axes, (1, 2, 3), ("pendulum [deg]  0 = up", "arm [deg]", "action")):
    marker = "o" if args.zoom > 0 else None
    ax.plot(sim[:, 0], sim[:, col], color="#0052CC", lw=1.6, marker=marker, ms=3, label="my simulation")
    ax.plot(real[:, 0], real[:, col], color="#E03131", lw=1.6, marker=marker, ms=3, label="red pendulum")
    ax.set_ylabel(name); ax.grid(alpha=0.3)
axes[0].legend(loc="upper right"); axes[-1].set_xlabel("time [s]")
fig.tight_layout(); fig.savefig(out)
print(f"그림: {out}", flush=True)
if args.zoom > 0:
    def first_move(data):
        moved = data[np.abs(data[:, 2] - data[0, 2]) > 1.0]
        return float(moved[0, 0]) if len(moved) else float("nan")
    print(f"팔이 1° 넘게 움직인 때: 시뮬레이션 {first_move(sim):.3f}초 · 빨간 진자 {first_move(real):.3f}초", flush=True)
