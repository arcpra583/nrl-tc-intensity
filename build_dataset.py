import s3fs, h5netcdf, numpy as np, re, os, time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

YEARS = range(2015, 2026)   # 2015 already done -> skipped automatically
BIN_HOURS = 3               # keep 1 sample per storm per 3 h
HALF = 128                  # pixels each side of center (~±450 km) -> 2x2 average -> 128x128
OUT = "tcprimed_al"
FEATS = ["brightness_temperature_eye_mean", "brightness_temperature_eye_maximum",
         "brightness_temperature_annulus_mean", "brightness_temperature_annulus_standard_deviation",
         "percent_pixel_below_threshold", "brightness_temperature_mean_radial_profile",
         "brightness_temperature_radial_profile_eye_maximum_radius",
         "brightness_temperature_radial_profile_annulus_minimum",
         "brightness_temperature_radial_profile_annulus_mean",
         "brightness_temperature_radial_profile_annulus_minimum_radius"]

fs = s3fs.S3FileSystem(anon=True)
base = "noaa-nesdis-tcprimed-pds/v01r01/final"
os.makedirs(OUT, exist_ok=True)

def pick_files(year):
    keep = {}
    for s in fs.ls(f"{base}/{year}/AL"):
        for p in fs.ls(s):
            name = p.split("/")[-1]
            m = re.search(r"_AL(\d{6})_.*_(\d{14})\.nc$", name)
            if not m or "_env_" in name:
                continue
            t = datetime.strptime(m.group(2), "%Y%m%d%H%M%S")
            key = (m.group(1), int(t.timestamp() // (BIN_HOURS * 3600)))
            keep.setdefault(key, p)
    return list(keep.values())

def val(ds, path):
    v = ds[path]
    a = np.asarray(v[:], dtype="float64")
    fill = v.attrs.get("_FillValue")
    if fill is not None:
        a[a == fill] = np.nan
    return a * v.attrs.get("scale_factor", 1) + v.attrs.get("add_offset", 0)

def process(p):
    try:
        with fs.open(p, "rb") as fh, h5netcdf.File(fh, "r") as ds:
            if val(ds, "infrared/infrared_availability_flag").ravel()[0] != 1:
                return None
            kt = val(ds, "overpass_storm_metadata/intensity").ravel()[0]
            if np.isnan(kt):
                return None
            img = val(ds, "infrared/IRWIN")
            x, y = val(ds, "infrared/x"), val(ds, "infrared/y")
            feats = np.concatenate([val(ds, f"infrared/{n}").ravel() for n in FEATS])
            t = val(ds, "infrared/time").ravel()[0]
        cy, cx = np.unravel_index(np.nanargmin(x**2 + y**2), x.shape)
        crop = np.pad(img, HALF, constant_values=np.nan)[cy:cy + 2*HALF, cx:cx + 2*HALF]
        if np.isnan(crop).mean() > 0.05:
            return None
        crop = np.where(np.isnan(crop), np.nanmean(crop), crop)
        small = crop.reshape(HALF, 2, HALF, 2).mean(axis=(1, 3))
        sid = re.search(r"_AL(\d{6})_", p).group(1)
        return small.astype("float32"), feats.astype("float32"), kt, sid, t
    except Exception as e:
        print("skip", p.split("/")[-1], "->", e)
        return None

for yr in YEARS:
    out = f"{OUT}/AL_{yr}.npz"
    if os.path.exists(out):
        print(yr, "already done, skipping")
        continue
    t0 = time.time()
    files = pick_files(yr)
    print(f"{yr}: {len(files)} files selected, reading...", flush=True)
    with ThreadPoolExecutor(16) as ex:
        res = [r for r in ex.map(process, files) if r is not None]
    imgs, feats, kt, sid, tt = zip(*res)
    imgs = np.stack(imgs)
    np.savez_compressed(out, images=imgs, features=np.stack(feats),
                        intensity=np.array(kt), storm_id=np.array(sid), time=np.array(tt))
    print(f"{yr}: picked {len(files)}, kept {len(res)}, {round(time.time()-t0)} s | "
          f"image {imgs.shape} K range {imgs.min():.0f}-{imgs.max():.0f} | "
          f"features per sample {len(feats[0])} | kt range {min(kt):.0f}-{max(kt):.0f}", flush=True)

print("ALL DONE")
