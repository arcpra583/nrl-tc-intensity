import s3fs, h5netcdf, time

fs = s3fs.S3FileSystem(anon=True)
storm = "noaa-nesdis-tcprimed-pds/v01r01/final/2018/AL/16"
f = fs.ls(storm)[0]
print("Full file size (MB):", round(fs.size(f) / 1e6, 1))

t = time.time()
with fs.open(f, "rb") as fh, h5netcdf.File(fh, "r") as ds:
    img = ds["infrared/IRWIN"][:]
    kt = ds["overpass_storm_metadata/intensity"][:]
print("IR-only read took", round(time.time() - t, 1), "s | shape", img.shape, "| kt", kt)
