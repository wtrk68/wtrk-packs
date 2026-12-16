import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import ee
import requests

PROJECT = "wtrksatellite"
YEARS = [2021, 2022, 2023, 2024, 2025]
DIM = 1600
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def num(key):
    return float(os.environ[key].replace(",", "."))


name = re.sub(r"[^a-z0-9_-]", "", os.environ["PACK_NAME"].strip().lower())
if not name:
    sys.exit("Gecersiz paket adi")
LON, LAT = num("LON"), num("LAT")
W, H = num("WIDTH_M"), num("HEIGHT_M")
if not (-180 <= LON <= 180 and -90 <= LAT <= 90):
    sys.exit("Gecersiz koordinat")
if not (300 <= W <= 3000 and 300 <= H <= 3000):
    sys.exit("En ve boy 300-3000 m araliginda olmali")

key = os.environ["EE_KEY"]
email = json.loads(key)["client_email"]
ee.Initialize(ee.ServiceAccountCredentials(email, key_data=key), project=PROJECT)
try:
    ee.data.setDeadline(0)
except Exception:
    pass

d_lat = (H / 2) / 111320
d_lon = (W / 2) / (111320 * math.cos(math.radians(LAT)))
minx, maxx = LON - d_lon, LON + d_lon
miny, maxy = LAT - d_lat, LAT + d_lat
aoi = ee.Geometry.Rectangle([minx, miny, maxx, maxy], None, False)
zoom = 16 if max(W, H) <= 1500 else 14
version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def mask_s2(img):
    scl = img.select("SCL")
    ok = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
    return img.updateMask(ok).divide(10000).copyProperties(img, ["system:time_start"])


def s2_season(sm, em):
    merged = None
    for y in YEARS:
        c = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi)
            .filterDate(f"{y}-{sm}", f"{y}-{em}")
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
            .map(mask_s2)
        )
        merged = c if merged is None else merged.merge(c)
    return merged


def ndvi_of(img):
    return img.normalizedDifference(["B8", "B4"]).rename("NDVI")


def bsi_of(img):
    return img.expression(
        "((SW + R) - (N + B)) / ((SW + R) + (N + B))",
        {"SW": img.select("B11"), "R": img.select("B4"), "N": img.select("B8"), "B": img.select("B2")},
    ).rename("BSI")


spring = s2_season("04-01", "06-15")
summer = s2_season("07-15", "09-30")
spr_med = spring.median()
sum_med = summer.median()

ndvi_diff = ndvi_of(spr_med).subtract(ndvi_of(sum_med)).rename("NDVI_SPR_MINUS_SUM")
bsi_diff = bsi_of(spr_med).subtract(bsi_of(sum_med)).rename("BSI_SPR_MINUS_SUM")
ndvi_std = spring.merge(summer).map(ndvi_of).reduce(ee.Reducer.stdDev()).rename("NDVI_STD")

s1 = (
    ee.ImageCollection("COPERNICUS/S1_GRD")
    .filterBounds(aoi)
    .filter(ee.Filter.eq("instrumentMode", "IW"))
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
    .filterDate(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31")
)
s1_std = s1.select("VV").reduce(ee.Reducer.stdDev()).rename("S1_VV_STD")

dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(aoi).select("DEM")
dem = dem_col.mosaic().setDefaultProjection(dem_col.first().projection()).rename("ELEV")
lrm25 = dem.subtract(dem.focalMean(25, "circle", "meters")).rename("LRM_25M")
lrm60 = dem.subtract(dem.focalMean(60, "circle", "meters")).rename("LRM_60M")
hill = (
    ee.ImageCollection([ee.Terrain.hillshade(dem, a, 40) for a in [0, 90, 180, 270]])
    .mean()
    .rename("HILLSHADE_MULTI")
)

SCORE_BANDS = ["NDVI_SPR_MINUS_SUM", "BSI_SPR_MINUS_SUM", "NDVI_STD", "S1_VV_STD", "LRM_25M", "LRM_60M"]
bands = ee.Image.cat([ndvi_diff, bsi_diff, ndvi_std, s1_std, lrm25, lrm60]).float().clip(aoi)

stats = bands.reduceRegion(
    reducer=ee.Reducer.mean().combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True),
    geometry=aoi, scale=10, maxPixels=1e9, bestEffort=True,
)
sv = stats.getInfo()
print("istatistikler hazir", flush=True)

zs = [
    bands.select(n)
    .subtract(float(sv[n + "_mean"]))
    .divide(float(sv[n + "_stdDev"]))
    .abs()
    .rename("z")
    for n in SCORE_BANDS
]
score = (
    ee.ImageCollection.fromImages(zs).mean()
    .focalMean(1, "circle", "pixels").rename("SKOR").clip(aoi)
)

thr_dict = score.reduceRegion(
    reducer=ee.Reducer.percentile([95]), geometry=aoi, scale=10, maxPixels=1e9, bestEffort=True,
)
thr = float(ee.Dictionary(thr_dict).values().get(0).getInfo())
print("esik hazir", thr, flush=True)

LAYERS = [
    ("SKOR", 0, 3, ["000004", "3b0f70", "8c2981", "de4968", "fe9f6d", "fcfdbf"]),
    ("LRM_25M", -3, 3, ["2166ac", "f7f7f7", "b2182b"]),
    ("LRM_60M", -6, 6, ["2166ac", "f7f7f7", "b2182b"]),
    ("HILLSHADE_MULTI", 0, 255, ["000000", "ffffff"]),
    ("NDVI_SPR_MINUS_SUM", -0.4, 0.4, ["2166ac", "f7f7f7", "1b7837"]),
    ("BSI_SPR_MINUS_SUM", -0.3, 0.3, ["2166ac", "f7f7f7", "b2182b"]),
    ("NDVI_STD", 0, 0.25, ["000004", "8c2981", "fcfdbf"]),
    ("S1_VV_STD", 0, 3, ["000004", "8c2981", "fcfdbf"]),
]

stack = ee.Image.cat([score, lrm25, lrm60, hill, ndvi_diff, bsi_diff, ndvi_std, s1_std]).float().clip(aoi)

folder = f"projects/{PROJECT}/assets/wtrkpacks"
try:
    ee.data.createAsset({"type": "FOLDER"}, folder)
except Exception:
    pass
asset_id = f"{folder}/{name}_{version}"

task = ee.batch.Export.image.toAsset(
    image=stack, description=f"pack_{name}", assetId=asset_id,
    region=aoi, scale=10, crs="EPSG:4326", maxPixels=1e9,
)
task.start()
print("export basladi", flush=True)
t0 = time.time()
last_print = 0
while True:
    st = task.status()
    state = st.get("state")
    if state == "COMPLETED":
        break
    if state in ("FAILED", "CANCELLED", "CANCEL_REQUESTED"):
        sys.exit("Export basarisiz: " + str(state) + " " + str(st.get("error_message")))
    if time.time() - t0 > 1500:
        sys.exit("Export zaman asimi")
    if time.time() - last_print > 60:
        print("export durumu", state, int(time.time() - t0), "sn", flush=True)
        last_print = time.time()
    time.sleep(15)
print("export tamam", int(time.time() - t0), "sn", flush=True)

asset_img = ee.Image(asset_id)
sc = asset_img.select("SKOR")
opened = sc.gte(thr).focalMin(1, "square", "pixels").focalMax(1, "square", "pixels").rename("m")
vectors = opened.selfMask().addBands(sc).reduceToVectors(
    geometry=aoi, scale=10, geometryType="polygon", eightConnected=True,
    labelProperty="m", reducer=ee.Reducer.mean(), maxPixels=1e9, bestEffort=True,
)
cand = (
    vectors.map(lambda f: f.set({"area_m2": f.geometry().area(1), "score": f.get("mean")}))
    .filter(ee.Filter.gte("area_m2", 400))
    .sort("score", False)
    .limit(300)
)

out_dir = os.path.join("packs", name)
os.makedirs(out_dir, exist_ok=True)


def fetch_layer(item):
    lname, vmin, vmax, pal = item
    vis = asset_img.select(lname).visualize(min=vmin, max=vmax, palette=pal)
    last = "bilinmiyor"
    for attempt in range(3):
        try:
            url = vis.getThumbURL({"region": aoi, "dimensions": DIM, "format": "png", "crs": "EPSG:4326"})
            r = requests.get(url, timeout=(30, 300))
            if r.status_code != 200:
                last = "HTTP " + str(r.status_code) + ": " + r.text[:200].replace("\n", " ")
                raise RuntimeError("http")
            if r.content[:8] != PNG_MAGIC:
                last = "PNG degil"
                raise RuntimeError("png")
            with open(os.path.join(out_dir, lname + ".png"), "wb") as fh:
                fh.write(r.content)
            return lname
        except Exception as e:
            if str(e) not in ("http", "png"):
                last = type(e).__name__
            print("tekrar", lname, attempt + 1, last, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{lname} indirilemedi: {last}") from None


with ThreadPoolExecutor(max_workers=2) as ex:
    for done in ex.map(fetch_layer, LAYERS):
        print("kaydedildi", done, flush=True)

fc = cand.getInfo()
features = []
for i, f in enumerate(fc.get("features", [])):
    p = f.get("properties", {})
    features.append({
        "type": "Feature",
        "geometry": f["geometry"],
        "properties": {"id": i + 1, "score": p.get("score"), "area_m2": p.get("area_m2")},
    })
with open(os.path.join(out_dir, "candidates.geojson"), "w", encoding="utf-8") as fh:
    json.dump({"type": "FeatureCollection", "features": features}, fh)
print("aday sayisi", len(features), flush=True)

try:
    ee.data.deleteAsset(asset_id)
except Exception:
    pass

quad = [[minx, maxy], [maxx, maxy], [maxx, miny], [minx, miny]]
meta = {
    "name": name,
    "version": version,
    "center": [LON, LAT],
    "zoom": zoom,
    "width_m": W,
    "height_m": H,
    "layers": [{"name": l[0], "file": l[0] + ".png", "quad": quad} for l in LAYERS],
}
with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
    json.dump(meta, fh)

files = [l[0] + ".png" for l in LAYERS] + ["candidates.geojson", "meta.json"]
manifest = {"packs": []}
if os.path.exists("manifest.json"):
    with open("manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)
manifest["packs"] = [p for p in manifest.get("packs", []) if p.get("name") != name]
manifest["packs"].append({
    "name": name,
    "version": version,
    "path": "packs/" + name,
    "center": [LON, LAT],
    "width_m": W,
    "height_m": H,
    "candidates": len(features),
    "files": files,
})
manifest["packs"].sort(key=lambda p: p["name"])
with open("manifest.json", "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=2)
print("paket hazir", name, version, flush=True)
