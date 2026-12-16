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

PROJECT = 'wtrksatellite'
YEARS = [2021, 2022, 2023, 2024, 2025]
DIM = 1000
DEM_ID = 'COPERNICUS/DEM/GLO30_2024_1'
DW_ID = 'GOOGLE/DYNAMICWORLD/V1'
WC_ID = 'ESA/WorldCover/v200'
MINING_ID = 'projects/sat-io/open-datasets/global-mining/global_mining_polygons'
BUILT_P = 0.5
BARE_P = 0.6
MIN_S1 = 12
MIN_MONTH_IMAGES = 3
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def num(key):
    return float(os.environ[key].replace(',', '.'))


name = re.sub(r'[^a-z0-9_-]', '', os.environ['PACK_NAME'].strip().lower())
if not name:
    sys.exit('Gecersiz paket adi')
LON, LAT = num('LON'), num('LAT')
W, H = num('WIDTH_M'), num('HEIGHT_M')
if not (-180 <= LON <= 180 and -90 <= LAT <= 90):
    sys.exit('Gecersiz koordinat')
if abs(LAT) > 70:
    sys.exit('Enlem 70 dereceden buyuk: Sentinel-2 kapsami yetersiz')
if not (300 <= W <= 3000 and 300 <= H <= 3000):
    sys.exit('En ve boy 300-3000 m araliginda olmali')

key = os.environ['EE_KEY']
email = json.loads(key)['client_email']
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
version = datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')


def mask_s2(img):
    scl = img.select('SCL')
    ok = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(7))
    return img.updateMask(ok).divide(10000).copyProperties(img, ['system:time_start'])


def ndvi_of(img):
    return img.normalizedDifference(['B8', 'B4']).rename('NDVI')


def bsi_of(img):
    return img.expression(
        '((SW + R) - (N + B)) / ((SW + R) + (N + B))',
        {'SW': img.select('B11'), 'R': img.select('B4'), 'N': img.select('B8'), 'B': img.select('B2')},
    ).rename('BSI')


s2_all = (
    ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60))
    .map(mask_s2)
)


def month_stat(m):
    m = ee.Number(m)
    col = s2_all.filter(ee.Filter.calendarRange(m, m, 'month'))
    img = col.map(ndvi_of).median()
    d = img.reduceRegion(ee.Reducer.mean(), aoi, 20, maxPixels=1e9, bestEffort=True)
    return ee.Feature(None, {'m': m, 'ndvi': ee.Dictionary(d).get('NDVI', -9999), 'n': col.size()})


feats = ee.FeatureCollection(ee.List.sequence(1, 12).map(month_stat)).getInfo()['features']
mm = {int(f['properties']['m']): f['properties'] for f in feats}
print('aylik NDVI ve goruntu sayisi:', flush=True)
for k in sorted(mm):
    v = mm[k].get('ndvi')
    print(' ', k, None if v is None or v < -1 else round(v, 3), mm[k].get('n'), flush=True)


def month_ok(m):
    p = mm.get(m)
    if not p:
        return False
    v = p.get('ndvi')
    return v is not None and v > -1 and p.get('n', 0) >= MIN_MONTH_IMAGES


wins = []
for s in range(1, 13):
    ms = [((s - 1 + k) % 12) + 1 for k in range(3)]
    if all(month_ok(m) for m in ms):
        wins.append((sum(mm[m]['ndvi'] for m in ms) / 3, ms))

auto = False
amp = None
if len(wins) >= 2:
    wins.sort(key=lambda w: w[0])
    gsel = wins[-1]
    dsel = next((w for w in wins if not set(w[1]) & set(gsel[1])), None)
    if dsel:
        auto = True
        green_m, dry_m = gsel[1], dsel[1]
        amp = round(gsel[0] - dsel[0], 3)
if not auto:
    if LAT >= 0:
        green_m, dry_m = [4, 5, 6], [7, 8, 9]
    else:
        green_m, dry_m = [10, 11, 12], [1, 2, 3]
    print('uyari: aylik veri yetersiz, varsayilan mevsimler kullaniliyor', flush=True)
print('mevsim', 'otomatik' if auto else 'varsayilan', 'yesil', green_m, 'kurak', dry_m, 'fark', amp, flush=True)


def season(months):
    f = ee.Filter.Or(*[ee.Filter.calendarRange(m, m, 'month') for m in months])
    return s2_all.filter(f)


s_green = season(green_m)
s_dry = season(dry_m)
green_med = s_green.median()
dry_med = s_dry.median()
ndvi_diff = ndvi_of(green_med).subtract(ndvi_of(dry_med)).rename('NDVI_MEVSIM_FARKI')
bsi_diff = bsi_of(green_med).subtract(bsi_of(dry_med)).rename('BSI_MEVSIM_FARKI')
ndvi_std = season(green_m + dry_m).map(ndvi_of).reduce(ee.Reducer.stdDev()).rename('NDVI_STD')
ndvi_max = ee.Image.cat([ndvi_of(green_med), ndvi_of(dry_med)]).reduce(ee.Reducer.max()).rename('NDVI_MAX')

s1 = (
    ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
)
s1_n = s1.size().getInfo()
use_s1 = s1_n >= MIN_S1
print('S1 goruntu sayisi', s1_n, 'kullanilacak' if use_s1 else 'yetersiz, atlanacak', flush=True)
s1_std = s1.select('VV').reduce(ee.Reducer.stdDev()).rename('S1_VV_STD')

dem_col = ee.ImageCollection(DEM_ID).filterBounds(aoi)
proj = dem_col.first().projection()
dem = dem_col.select('DEM').mosaic().setDefaultProjection(proj).rename('ELEV')
land = dem_col.select('WBM').mosaic().setDefaultProjection(proj).eq(0)
lrm25 = dem.subtract(dem.focalMean(25, 'circle', 'meters')).rename('LRM_25M')
lrm60 = dem.subtract(dem.focalMean(60, 'circle', 'meters')).rename('LRM_60M')
hill = (
    ee.ImageCollection([ee.Terrain.hillshade(dem, a, 40) for a in [0, 90, 180, 270]])
    .mean()
    .rename('HILLSHADE_MULTI')
)

dw = (
    ee.ImageCollection(DW_ID)
    .filterBounds(aoi)
    .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
    .select(['built', 'bare'])
    .median()
)
dw_built = dw.select('built').rename('YAPI_OLASILIGI')
dw_bare = dw.select('bare').rename('CIPLAK_OLASILIGI')
wc = ee.ImageCollection(WC_ID).first().select('Map')
wc_built = wc.eq(50).rename('WC_BUILT')
wc_bare = wc.eq(60).rename('WC_BARE')

cands = [('NDVI_MEVSIM_FARKI', ndvi_diff), ('BSI_MEVSIM_FARKI', bsi_diff), ('NDVI_STD', ndvi_std)]
if use_s1:
    cands.append(('S1_VV_STD', s1_std))
cands += [('LRM_25M', lrm25), ('LRM_60M', lrm60)]
bands = ee.Image.cat([i for _, i in cands]).float().updateMask(land).clip(aoi)

stats = bands.reduceRegion(
    reducer=ee.Reducer.mean().combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True),
    geometry=aoi, scale=10, maxPixels=1e9, bestEffort=True,
)
sv = stats.getInfo()
used = []
for n, _ in cands:
    mean = sv.get(n + '_mean')
    sd = sv.get(n + '_stdDev')
    if mean is not None and sd is not None and sd > 1e-9:
        used.append(n)
if len(used) < 3:
    sys.exit('Yeterli olcu yok, kullanilabilen: ' + ', '.join(used))
print('istatistikler hazir, kullanilan olculer', used, flush=True)

zs = [
    bands.select(n)
    .subtract(float(sv[n + '_mean']))
    .divide(float(sv[n + '_stdDev']))
    .abs()
    .rename('z')
    for n in used
]
score = (
    ee.ImageCollection.fromImages(zs).mean()
    .focalMean(1, 'circle', 'pixels').rename('SKOR').clip(aoi)
)

thr_dict = score.reduceRegion(
    reducer=ee.Reducer.percentile([95]), geometry=aoi, scale=10, maxPixels=1e9, bestEffort=True,
)
thr = float(ee.Dictionary(thr_dict).values().get(0).getInfo())
print('esik hazir', thr, flush=True)

imgs = {
    'SKOR': score, 'LRM_25M': lrm25, 'LRM_60M': lrm60, 'HILLSHADE_MULTI': hill,
    'NDVI_MEVSIM_FARKI': ndvi_diff, 'BSI_MEVSIM_FARKI': bsi_diff, 'NDVI_STD': ndvi_std, 'S1_VV_STD': s1_std,
    'YAPI_OLASILIGI': dw_built, 'CIPLAK_OLASILIGI': dw_bare,
}
LAYERS = [
    ('SKOR', 0, 3, ['000004', '3b0f70', '8c2981', 'de4968', 'fe9f6d', 'fcfdbf']),
    ('YAPI_OLASILIGI', 0, 1, ['000000', '1565c0', '90caf9', 'ffffff']),
    ('CIPLAK_OLASILIGI', 0, 1, ['000000', '6d4c41', 'ffcc80', 'ffffff']),
    ('LRM_25M', -3, 3, ['2166ac', 'f7f7f7', 'b2182b']),
    ('LRM_60M', -6, 6, ['2166ac', 'f7f7f7', 'b2182b']),
    ('HILLSHADE_MULTI', 0, 255, ['000000', 'ffffff']),
    ('NDVI_MEVSIM_FARKI', -0.4, 0.4, ['2166ac', 'f7f7f7', '1b7837']),
    ('BSI_MEVSIM_FARKI', -0.3, 0.3, ['2166ac', 'f7f7f7', 'b2182b']),
    ('NDVI_STD', 0, 0.25, ['000004', '8c2981', 'fcfdbf']),
]
if use_s1:
    LAYERS.append(('S1_VV_STD', 0, 3, ['000004', '8c2981', 'fcfdbf']))

stack = ee.Image.cat([imgs[l[0]] for l in LAYERS] + [wc_built, wc_bare, ndvi_max]).float().clip(aoi)

folder = f'projects/{PROJECT}/assets/wtrkpacks'
try:
    ee.data.createAsset({'type': 'FOLDER'}, folder)
except Exception:
    pass
asset_id = f'{folder}/{name}_{version}'

task = ee.batch.Export.image.toAsset(
    image=stack, description=f'pack_{name}', assetId=asset_id,
    region=aoi, scale=10, crs='EPSG:4326', maxPixels=1e9,
)
task.start()
print('export basladi', flush=True)
t0 = time.time()
last_print = 0
while True:
    st = task.status()
    state = st.get('state')
    if state == 'COMPLETED':
        break
    if state in ('FAILED', 'CANCELLED', 'CANCEL_REQUESTED'):
        sys.exit('Export basarisiz: ' + str(state) + ' ' + str(st.get('error_message')))
    if time.time() - t0 > 1500:
        sys.exit('Export zaman asimi')
    if time.time() - last_print > 60:
        print('export durumu', state, int(time.time() - t0), 'sn', flush=True)
        last_print = time.time()
    time.sleep(15)
print('export tamam', int(time.time() - t0), 'sn', flush=True)

asset_img = ee.Image(asset_id)
sc = asset_img.select('SKOR')
bl = asset_img.select('YAPI_OLASILIGI')
br = asset_img.select('CIPLAK_OLASILIGI')
wcb = asset_img.select('WC_BUILT')
wcr = asset_img.select('WC_BARE')
nmax = asset_img.select('NDVI_MAX')


def clean(mask):
    return mask.rename('m').focalMin(1, 'square', 'pixels').focalMax(1, 'square', 'pixels')


def vec(mask, kind, min_area, limit, sort_key):
    v = clean(mask).selfMask().addBands(sc).reduceToVectors(
        geometry=aoi, scale=10, geometryType='polygon', eightConnected=True,
        labelProperty='m', reducer=ee.Reducer.mean(), maxPixels=1e9, bestEffort=True,
    )
    v = v.map(lambda f: f.set({'area_m2': f.geometry().area(1), 'kind': kind}))
    return v.filter(ee.Filter.gte('area_m2', min_area)).sort(sort_key, False).limit(limit)


anomaly = vec(sc.gte(thr), 'anomali', 400, 300, 'mean')
blue = vec(bl.gte(BUILT_P).Or(wcb.eq(1)), 'yapi', 200, 200, 'area_m2')
orange = vec(
    br.gte(BARE_P).And(wcr.eq(1)).And(nmax.lt(0.25)).And(sc.gte(thr)),
    'maden_benzeri', 2000, 100, 'area_m2',
)

red = None
try:
    mining_fc = ee.FeatureCollection(MINING_ID).filterBounds(aoi)
    n_mine = mining_fc.size().getInfo()
    print('bilinen maden poligonu', n_mine, flush=True)
    if n_mine > 0:
        def clip_mine(f):
            g = f.geometry().intersection(aoi, 1)
            return ee.Feature(g, {'kind': 'maden_bilinen', 'area_m2': g.area(1)})

        red = mining_fc.map(clip_mine).filter(ee.Filter.gt('area_m2', 0)).limit(100)
except Exception as e:
    print('maden verisi okunamadi', type(e).__name__, flush=True)

parts = [anomaly, blue, orange] + ([red] if red is not None else [])
allv = parts[0]
for p in parts[1:]:
    allv = allv.merge(p)
evid = asset_img.select(['SKOR', 'YAPI_OLASILIGI', 'CIPLAK_OLASILIGI', 'WC_BUILT', 'WC_BARE', 'NDVI_MAX', 'LRM_60M'])
allv = evid.reduceRegions(collection=allv, reducer=ee.Reducer.mean(), scale=10)

out_dir = os.path.join('packs', name)
os.makedirs(out_dir, exist_ok=True)


def fetch_layer(item):
    lname, vmin, vmax, pal = item
    vis = asset_img.select(lname).visualize(min=vmin, max=vmax, palette=pal)
    last = 'bilinmiyor'
    for attempt in range(3):
        try:
            url = vis.getThumbURL({'region': aoi, 'dimensions': DIM, 'format': 'png', 'crs': 'EPSG:4326'})
            r = requests.get(url, timeout=(30, 300))
            if r.status_code != 200:
                last = 'HTTP ' + str(r.status_code) + ': ' + r.text[:200].replace('\n', ' ')
                raise RuntimeError('http')
            if r.content[:8] != PNG_MAGIC:
                last = 'PNG degil'
                raise RuntimeError('png')
            with open(os.path.join(out_dir, lname + '.png'), 'wb') as fh:
                fh.write(r.content)
            return lname
        except Exception as e:
            if str(e) not in ('http', 'png'):
                last = type(e).__name__
            print('tekrar', lname, attempt + 1, last, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'{lname} indirilemedi: {last}') from None


with ThreadPoolExecutor(max_workers=2) as ex:
    for done in ex.map(fetch_layer, LAYERS):
        print('kaydedildi', done, flush=True)

fc = allv.getInfo()


def rnd(v, n=2):
    return None if v is None else round(float(v), n)


order = {'anomali': 0, 'yapi': 1, 'maden_benzeri': 2, 'maden_bilinen': 3}
raw = [f for f in fc.get('features', []) if f.get('geometry')]
raw.sort(key=lambda f: order.get(f['properties'].get('kind'), 9))
features = []
counts = {}
for f in raw:
    p = f.get('properties', {})
    kind = p.get('kind', 'anomali')
    counts[kind] = counts.get(kind, 0) + 1
    props = {
        'id': len(features) + 1,
        'kind': kind,
        'score': rnd(p.get('SKOR')),
        'area_m2': rnd(p.get('area_m2'), 0),
        'built_p': rnd(p.get('YAPI_OLASILIGI')),
        'bare_p': rnd(p.get('CIPLAK_OLASILIGI')),
        'wc_built': rnd(p.get('WC_BUILT')),
        'wc_bare': rnd(p.get('WC_BARE')),
        'ndvi_max': rnd(p.get('NDVI_MAX')),
        'relief60': rnd(p.get('LRM_60M')),
    }
    if kind == 'yapi':
        both = (props.get('built_p') or 0) >= 0.4 and (props.get('wc_built') or 0) >= 0.5
        props['conf'] = 2 if both else 1
    props = {k: v for k, v in props.items() if v is not None}
    features.append({'type': 'Feature', 'geometry': f['geometry'], 'properties': props})
with open(os.path.join(out_dir, 'candidates.geojson'), 'w', encoding='utf-8') as fh:
    json.dump({'type': 'FeatureCollection', 'features': features}, fh)
print('adaylar', counts, flush=True)

try:
    ee.data.deleteAsset(asset_id)
except Exception:
    pass

quad = [[minx, maxy], [maxx, maxy], [maxx, miny], [minx, miny]]
meta = {
    'name': name,
    'version': version,
    'center': [LON, LAT],
    'zoom': zoom,
    'width_m': W,
    'height_m': H,
    'season': {'auto': auto, 'green_months': green_m, 'dry_months': dry_m, 'ndvi_amplitude': amp},
    'bands_used': used,
    'threshold': thr,
    'dem': DEM_ID,
    's1_images': s1_n,
    'counts': counts,
    'layers': [{'name': l[0], 'file': l[0] + '.png', 'quad': quad} for l in LAYERS],
}
with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as fh:
    json.dump(meta, fh)

files = [l[0] + '.png' for l in LAYERS] + ['candidates.geojson', 'meta.json']
manifest = {'packs': []}
if os.path.exists('manifest.json'):
    with open('manifest.json', encoding='utf-8') as fh:
        manifest = json.load(fh)
manifest['packs'] = [p for p in manifest.get('packs', []) if p.get('name') != name]
manifest['packs'].append({
    'name': name,
    'version': version,
    'path': 'packs/' + name,
    'center': [LON, LAT],
    'width_m': W,
    'height_m': H,
    'candidates': len(features),
    'files': files,
})
manifest['packs'].sort(key=lambda p: p['name'])
with open('manifest.json', 'w', encoding='utf-8') as fh:
    json.dump(manifest, fh, indent=2)
print('paket hazir', name, version, flush=True)
