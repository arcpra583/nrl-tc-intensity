import numpy as np, matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
c, f = np.load("preds_cnn.npz"), np.load("preds_fusion.npz")
true = c["true"]
models = [("Model 1: IR only", c["pred"], BLUE),
          ("Model 2: IR + features", f["pred"], ORANGE)]

# Figure A: predicted vs actual
fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
for a, (name, p, col) in zip(ax, models):
    rmse = np.sqrt(np.mean((p - true) ** 2))
    a.scatter(true, p, s=10, alpha=0.4, color=col, edgecolors="none")
    a.plot([0, 180], [0, 180], color="gray", lw=1, ls="--")
    a.set_title(f"{name}\nTest RMSE {rmse:.1f} kt")
    a.set_xlabel("Actual (best-track) intensity, kt")
    a.grid(alpha=0.2)
ax[0].set_ylabel("Predicted intensity, kt")
ax[0].set_xlim(0, 180); ax[0].set_ylim(0, 180)
plt.tight_layout(); plt.savefig("results_scatter.png", dpi=150)

# Figure B: error by storm category
bins  = [0, 34, 64, 83, 96, 113, 137, 200]
names = ["TD", "TS", "Cat1", "Cat2", "Cat3", "Cat4", "Cat5"]
cat = np.digitize(true, bins) - 1
counts = [int((cat == i).sum()) for i in range(7)]
x, w = np.arange(7), 0.38
fig, a = plt.subplots(figsize=(10, 5))
for k, (name, p, col) in enumerate(models):
    r = [np.sqrt(np.mean((p[cat == i] - true[cat == i]) ** 2)) for i in range(7)]
    a.bar(x + (k - 0.5) * w, r, w * 0.95, color=col, label=name)
a.set_xticks(x, [f"{nm}\n(n={n})" for nm, n in zip(names, counts)])
a.set_ylabel("Test RMSE, kt")
a.set_title("Error by storm category (test set, 2024-2025)")
a.legend(frameon=False); a.grid(axis="y", alpha=0.2)
a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("results_by_category.png", dpi=150)
plt.show()
