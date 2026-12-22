import numpy as np, torch, torch.nn as nn, time, os

MODEL = os.environ.get("MODEL", "cnn")       # "cnn" = Model 1 (IR only) | "fusion" = Model 2 (IR + 46 features)
SEED = int(os.environ.get("SEED", 0))
EPOCHS, BATCH, LR = 30, 64, 1e-3
torch.manual_seed(SEED); np.random.seed(SEED)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", dev, "| model:", MODEL, "| seed:", SEED)

d = np.load("tcprimed_al_all.npz")
X, F = d["images"], d["features"]
y, split = d["intensity"].astype("float32"), d["split"]
tr = split == "train"

# normalize with TRAIN stats only
xm, xs = X[tr].mean(), X[tr].std()
X = ((X - xm) / xs).astype("float32")
med = np.nanmedian(F[tr], axis=0)
F = np.where(np.isnan(F), med, F)
F = ((F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)).astype("float32")
ym, ys = y[tr].mean(), y[tr].std()

def tensors(m):
    return torch.tensor(X[m][:, None]), torch.tensor(F[m]), torch.tensor((y[m] - ym) / ys)

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

class Net(nn.Module):
    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion
        self.cnn = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128),
                                 nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                 nn.Linear(128 * 16, 128), nn.ReLU())
        if fusion:
            self.mlp = nn.Sequential(nn.Linear(F.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128 + (64 if fusion else 0), 64), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(self, img, feat):
        z = self.cnn(img)
        if self.fusion:
            z = torch.cat([z, self.mlp(feat)], 1)
        return self.head(z).squeeze(1)

def predict(model, img, feat):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(img), 256):
            out.append(model(img[i:i+256].to(dev), feat[i:i+256].to(dev)).cpu())
    return torch.cat(out).numpy() * ys + ym

Xtr, Ftr, ytr = tensors(tr)
Xva, Fva, _ = tensors(split == "val")
Xte, Fte, _ = tensors(split == "test")
yva, yte = y[split == "val"], y[split == "test"]

model = Net(MODEL == "fusion").to(dev)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
best, best_state = 1e9, None

for ep in range(EPOCHS):
    model.train(); t0 = time.time()
    perm = torch.randperm(len(ytr))
    for i in range(0, len(perm), BATCH):
        b = perm[i:i+BATCH]
        img = torch.rot90(Xtr[b], k=np.random.randint(4), dims=(2, 3))   # rotation augmentation
        loss = nn.functional.mse_loss(model(img.to(dev), Ftr[b].to(dev)), ytr[b].to(dev))
        opt.zero_grad(); loss.backward(); opt.step()
    rmse = np.sqrt(np.mean((predict(model, Xva, Fva) - yva) ** 2))
    if rmse < best:
        best, best_state = rmse, {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"epoch {ep+1:2d} | val RMSE {rmse:5.2f} kt | best {best:5.2f} | {time.time()-t0:.0f} s", flush=True)

model.load_state_dict(best_state)
p = predict(model, Xte, Fte); err = p - yte
print(f"\nTEST ({MODEL}): RMSE {np.sqrt((err**2).mean()):.2f} kt | "
      f"MAE {np.abs(err).mean():.2f} kt | bias {err.mean():+.2f} kt")
bins  = [0, 34, 64, 83, 96, 113, 137, 200]
names = ["TD", "TS", "Cat1", "Cat2", "Cat3", "Cat4", "Cat5"]
cat = np.digitize(yte, bins) - 1
for c, n in enumerate(names):
    m = cat == c
    if m.any():
        print(f"  {n:5s} n={m.sum():4d}  RMSE {np.sqrt((err[m]**2).mean()):6.2f} kt")

torch.save(best_state, f"model_{MODEL}_s{SEED}.pt")
np.savez(f"preds_{MODEL}_s{SEED}.npz", pred=p, true=yte)
