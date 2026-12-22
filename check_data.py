import numpy as np, glob
import matplotlib.pyplot as plt

parts = [np.load(f) for f in sorted(glob.glob("tcprimed_al/AL_*.npz"))]
X   = np.concatenate([p["images"] for p in parts])
F   = np.concatenate([p["features"] for p in parts])
y   = np.concatenate([p["intensity"] for p in parts])
sid = np.concatenate([p["storm_id"] for p in parts])
yr  = np.array([int(s[-4:]) for s in sid])

print("Samples:", len(y), "| storms:", len(set(sid)))
print("Image NaNs:", int(np.isnan(X).sum()))
print("Feature NaNs per column:", np.isnan(F).sum(0))

bins  = [0, 34, 64, 83, 96, 113, 137, 200]
names = ["TD", "TS", "Cat1", "Cat2", "Cat3", "Cat4", "Cat5"]
print("By category:", dict(zip(names, np.histogram(y, bins)[0].tolist())))

split = np.where(yr <= 2022, "train", np.where(yr == 2023, "val", "test"))
for s in ["train", "val", "test"]:
    m = split == s
    print(f"{s}: {m.sum()} samples, {len(set(sid[m]))} storms, mean {y[m].mean():.1f} kt")

np.savez_compressed("tcprimed_al_all.npz", images=X, features=F,
                    intensity=y, storm_id=sid, split=split)
print("Saved tcprimed_al_all.npz")

fig, ax = plt.subplots(1, 4, figsize=(14, 4))
for a, k in zip(ax, [30, 65, 100, 140]):
    i = np.argmin(abs(y - k))
    a.imshow(X[i], cmap="gray_r")
    a.set_title(f"{y[i]:.0f} kt")
    a.axis("off")
plt.savefig("sample_storms.png", dpi=120)
plt.show()
