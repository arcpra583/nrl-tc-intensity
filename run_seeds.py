import subprocess, sys, os, re, numpy as np

here = os.path.dirname(os.path.abspath(__file__))
rmse = {"cnn": [13.44], "fusion": [14.14]}   # seed 0 (earlier runs)
mae  = {"cnn": [9.79],  "fusion": [10.05]}

for model in ["cnn", "fusion"]:
    for seed in [1, 2, 3]:
        env = dict(os.environ, MODEL=model, SEED=str(seed))
        r = subprocess.run([sys.executable, "train.py"], env=env, cwd=here,
                           capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("TEST")]
        if not lines:
            print("ERROR", model, seed, r.stderr[-1500:]); continue
        rmse[model].append(float(re.search(r"RMSE ([\d.]+)", lines[0]).group(1)))
        mae[model].append(float(re.search(r"MAE ([\d.]+)", lines[0]).group(1)))
        print(model, "seed", seed, "|", lines[0], flush=True)

for m in rmse:
    print(f"\n{m}: RMSE {np.mean(rmse[m]):.2f} ± {np.std(rmse[m]):.2f} kt | "
          f"MAE {np.mean(mae[m]):.2f} ± {np.std(mae[m]):.2f} kt | runs {rmse[m]}")
