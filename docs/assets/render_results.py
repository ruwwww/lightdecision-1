"""Render a simple, quantitative LightDecision quantization results chart."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#0d1117"
FG = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#1f6feb"
GREEN = "#238636"
GRAY = "#484f58"
PANEL = "#161b22"

fig = plt.figure(figsize=(16, 9), dpi=170)
fig.patch.set_facecolor(BG)
fig.text(0.035, 0.945, "LightDecision-1 4B — quantization, measured",
         fontsize=24, weight="bold", color=FG, ha="left")
fig.text(0.035, 0.905, "RTX 5060 Ti 16 GB · bf16 baseline vs ConvRot INT8 / W4A8 · same 36-case decision suite",
         fontsize=12.5, color=MUTED, ha="left")

# ---- VRAM ----
ax = fig.add_axes([0.06, 0.30, 0.46, 0.50])
ax.set_facecolor(BG)
labels = ["bf16", "INT8", "W4A8"]
vals = [9.12, 4.59, 2.88]
peak = [9.68, 5.15, 3.44]
colors = [GRAY, BLUE, GREEN]
y = [2, 1, 0]
bars = ax.barh(y, vals, color=colors, height=0.55, edgecolor="#30363d")
for yy, v, p, tag in zip(y, vals, peak, ["", "2.0x smaller", "3.2x smaller"]):
    ax.text(v + 0.15, yy, f"{v:.2f} GB", va="center", ha="left",
            color=FG, fontsize=15, weight="bold")
    ax.text(v + 0.15, yy - 0.24, f"peak {p:.2f} GB", va="center", ha="left",
            color=MUTED, fontsize=9.5)
    if tag:
        ax.text(0.15, yy, tag, va="center", ha="left", color="#0d1117",
                fontsize=11, weight="bold")
ax.set_yticks(y, labels, fontsize=13, color=FG)
ax.set_xlim(0, 11.5)
ax.set_xlabel("steady GPU weights (GB)", color=MUTED, fontsize=11)
ax.set_title("VRAM per model", color=FG, fontsize=14, weight="bold", loc="left")
ax.tick_params(colors=MUTED)
for spine in ax.spines.values():
    spine.set_color("#30363d")
ax.grid(axis="x", color="#21262d", linewidth=0.8)
ax.set_axisbelow(True)

# ---- latency ----
ax2 = fig.add_axes([0.60, 0.30, 0.36, 0.50])
ax2.set_facecolor(BG)
work = ["ex3\n(short, 3 opts)", "opt8", "opt32", "long1200\n(~1.3k tok)", "vision"]
int8 = [0.74, 1.20, 1.20, 1.45, 0.74]
w4a8 = [0.75, 1.16, 1.17, 1.38, 0.74]
y = list(range(len(work)))[::-1]
ax2.barh([v + 0.19 for v in y], int8, height=0.34, color=BLUE, label="INT8")
ax2.barh([v - 0.19 for v in y], w4a8, height=0.34, color=GREEN, label="W4A8")
ax2.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.2)
ax2.text(1.02, y[0] + 0.52, "1.0x = bf16", color=MUTED, fontsize=9)
for i, v in enumerate(y):
    ax2.text(int8[i] + 0.02, v + 0.19, f"{int8[i]:.2f}x", va="center", color=BLUE, fontsize=9)
    ax2.text(w4a8[i] + 0.02, v - 0.19, f"{w4a8[i]:.2f}x", va="center", color=GREEN, fontsize=9)
ax2.set_yticks(y, work, fontsize=10.5, color=FG)
ax2.set_xlim(0, 1.7)
ax2.set_xlabel("latency vs bf16 (higher = faster)", color=MUTED, fontsize=11)
ax2.set_title("Speed is workload-dependent", color=FG, fontsize=14, weight="bold", loc="left")
ax2.tick_params(colors=MUTED)
ax2.legend(facecolor=PANEL, edgecolor="#30363d", labelcolor=FG, fontsize=10, loc="upper right")
for spine in ax2.spines.values():
    spine.set_color("#30363d")
ax2.grid(axis="x", color="#21262d", linewidth=0.8)
ax2.set_axisbelow(True)

# ---- stat cards ----
cards = [
    ("24/24", "top-1 decisions preserved\n(bf16 vs quantized)"),
    ("5e-5 / 1.4e-3", "mean JS divergence\nINT8 / W4A8"),
    ("9 s", "packed checkpoint load\n2.88 GB peak, no bf16"),
]
cw, gap = 0.285, 0.022
x0 = 0.06
for i, (big, small) in enumerate(cards):
    x = x0 + i * (cw + gap)
    axc = fig.add_axes([x, 0.045, cw, 0.18])
    axc.set_facecolor(PANEL); axc.set_xticks([]); axc.set_yticks([])
    for spine in axc.spines.values():
        spine.set_color("#30363d")
    axc.text(0.5, 0.66, big, ha="center", va="center", color=FG, fontsize=19, weight="bold")
    axc.text(0.5, 0.26, small, ha="center", va="center", color=MUTED, fontsize=9.5, linespacing=1.2)

fig.text(0.06, 0.012,
         "github.com/ruwwww/lightdecision-1   |   "
         "huggingface.co/ruwwww/lightdecision-1-4b-w4a8-convrot",
         fontsize=8.8, color=MUTED, ha="left")

out = Path(__file__).resolve().parent
fig.savefig(out / "quantization-results.png", facecolor=BG, bbox_inches="tight")
fig.savefig(out / "quantization-results.svg", facecolor=BG, bbox_inches="tight")
print("wrote", out / "quantization-results.png", "and .svg")
