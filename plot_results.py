from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SECONDS = 5
BLUE = "#2a78d6"
ANSWERS = [
    ("Apogee", "m"),
    ("Time to apogee", "s"),
    ("Max speed", "m/s"),
    ("Downrange at apogee", "m"),
    ("Landing east", "m"),
    ("Landing north", "m"),
    ("Drag coefficient", "Cd"),
]

results = np.load(Path("data") / f"results_{SECONDS}s.npz")
predictions = results["predictions"]
truth = results["truth"]

fig, axes = plt.subplots(2, 4, figsize=(20, 10.5))
plots = axes.flat

print(f"{'':22}{'Average':>10}{'Half within':>13}{'90% within':>12}{'Worst':>10}")
for i, (name, unit) in enumerate(ANSWERS):
    true = truth[:, i]
    predicted = predictions[:, i]
    error = np.abs(predicted - true)
    half = np.percentile(error, 50)
    most = np.percentile(error, 90)
    print(f"{name:22}{error.mean():10.3f}{half:13.3f}{most:12.3f}{error.max():10.3f}")

    low = min(true.min(), predicted.min())
    high = max(true.max(), predicted.max())
    ax = plots[i]
    ax.scatter(true, predicted, s=8, alpha=0.2, color=BLUE, linewidths=0)
    ax.plot([low, high], [low, high], color="black", linewidth=1)
    ax.set_title(f"{name}\naverage error {error.mean():.3f} {unit}")
    ax.set_xlabel(f"True ({unit})")
    ax.set_ylabel(f"Predicted ({unit})")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

miss_east = predictions[:, 4] - truth[:, 4]
miss_north = predictions[:, 5] - truth[:, 5]
distance = np.hypot(miss_east, miss_north)
half = np.percentile(distance, 50)
most = np.percentile(distance, 90)
print(f"{'Landing distance':22}{distance.mean():10.1f}{half:13.1f}{most:12.1f}{distance.max():10.1f}")

ax = plots[7]
ax.scatter(miss_east, miss_north, s=8, alpha=0.2, color=BLUE, linewidths=0)
ax.add_patch(plt.Circle((0, 0), half, fill=False, color="black", linewidth=1.5, label=f"50% within {half:.0f} m"))
ax.add_patch(plt.Circle((0, 0), most, fill=False, color="black", linewidth=1.5, linestyle="--", label=f"90% within {most:.0f} m"))
ax.set_title(f"Landing miss\naverage distance {distance.mean():.0f} m")
ax.set_xlabel("Predicted too far east (m)")
ax.set_ylabel("Predicted too far north (m)")
limit = distance.max() * 1.05
ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_aspect("equal")
ax.grid(alpha=0.2)
ax.legend(loc="upper right")

fig.suptitle(f"Predicted vs true on {len(truth)} validation flights, using the first {SECONDS} s", fontsize=16)
fig.tight_layout(h_pad=3)
fig.savefig(f"predictions_{SECONDS}s.png", dpi=150)