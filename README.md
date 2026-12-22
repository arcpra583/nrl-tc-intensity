# Tropical Cyclone Intensity from Infrared Satellite Imagery

NRL Monterey AI Internship, Project 4 (Oct–Dec 2026). Mentor: Dr. Biswanath Chowdhury.
Author: Archish Prakhya.

## Question

Does fusing precomputed infrared (IR) cloud-structure features with the IR image improve
CNN estimates of tropical cyclone intensity over the image alone?

## Result

| Model | Test RMSE (kt) | Test MAE (kt) |
|---|---|---|
| Model 1: IR only (CNN) | **13.25 ± 0.18** | **9.81 ± 0.10** |
| Model 2: IR + 46 features (CNN + MLP) | 14.19 ± 0.54 | 10.13 ± 0.23 |

Mean ± standard deviation over 4 random seeds. Test set: 2024–2025 North Atlantic seasons
(1,317 samples, 31 storms). The IR-only model was more accurate in all 4 paired runs
(mean difference 0.95 kt; paired t-test p ≈ 0.08, n = 4). Both models underestimate
major hurricanes (Category 3–4 RMSE 22–28 kt).

![Predicted vs actual](results_scatter.png)
![Error by category](results_by_category.png)

## Data

[TC PRIMED](https://rammb-data.cira.colostate.edu/tcprimed/) v01r01 (final), read anonymously
from the public AWS bucket `s3://noaa-nesdis-tcprimed-pds/`.

- North Atlantic, 2015–2025: 26,823 files, 205 storms
- Input: geostationary IR window channel (`infrared/IRWIN`, 10.30 µm)
- Label: best-track 1-minute maximum sustained wind (kt), interpolated to observation time
- One sample per storm per 3 hours; 256 × 256 px crop (~±450 km) averaged to 128 × 128
- 46 precomputed IR structure features from the `infrared` group
- Split by year: train 2015–2022, validation 2023, test 2024–2025 (no storm in two sets)

![Sample storms](sample_storms.png)

## Setup

Python 3.13. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Training uses the Apple-silicon GPU (`mps`) when available, otherwise CPU.

## How to run

Run the scripts from the repository folder, in this order:

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `inspect_tcprimed.py` | Lists the bucket and prints one file's groups and variables (optional) | ~1 min |
| 2 | `build_dataset.py` | Reads IR subsets from AWS; thins, crops, extracts features; saves `tcprimed_al/AL_<year>.npz` | ~1.5 h |
| 3 | `check_data.py` | Combines years, checks for gaps, makes the split; saves `tcprimed_al_all.npz` and `sample_storms.png` | ~1 min |
| 4 | `train.py` | Trains one model for one seed; prints test RMSE, MAE, bias and per-category RMSE | ~6 min |
| 5 | `run_seeds.py` | Runs both models for seeds 1–3 and prints mean ± std | ~40 min |
| 6 | `make_figures.py` | Draws `results_scatter.png` and `results_by_category.png` | seconds |

`train.py` reads the model and seed from environment variables (defaults: `cnn`, seed 0):

```bash
MODEL=cnn SEED=0 python3 train.py
MODEL=fusion SEED=0 python3 train.py
```

Seed 0 reproduces exactly on the same machine.

## Not in this repository

The extracted dataset (`tcprimed_al/`, `tcprimed_al_all.npz`) and the sample NetCDF file are
large and are rebuilt by steps 2–3 from the public bucket.

## References

- Razin, N., et al., 2023: Tropical Cyclone Precipitation, Infrared, Microwave, and
  Environmental Dataset (TC PRIMED). *Bull. Amer. Meteor. Soc.*, 104, E1980–E1998.
- Velden, C., et al., 2006: The Dvorak tropical cyclone intensity estimation technique.
  *Bull. Amer. Meteor. Soc.*, 87, 1195–1210.
- Full list in the final report.
