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
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
LABELS_FILE = 'packs/mokisos_plan/yapilar.geojson'
TRAIN_LON, TRAIN_LAT, TRAIN_SIZE = 34.2067, 38.1849, 1300
POS_BUFFER_M = 8
NEG_POINTS = 450
SEASONS = {'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11], 'DJF': [12, 1, 2]}
LOCAL_BASE = [
    'NDVI_MAM', 'NDRE_MAM', 'NDVI_SON', 'NDRE_SON', 'NDVI_AMP', 'BSI_SON', 'CLAY_SON',
    'IRON_SON', 'NDMI_JJA', 'SWIR_SON', 'VV', 'VH', 'VHVV', 'VV_STD', 'LST_JJA', 'LST_DJF',
]
GROUPS = {
    'bitki': ['NDVI_MAM_L', 'NDRE_MAM_L', 'NDVI_SON_L', 'NDRE_SON_L', 'NDVI_AMP_L'],
    'toprak': ['BSI_SON_L', 'CLAY_SON_L', 'IRON_SON_L', 'NDMI_JJA_L', 'SWIR_SON_L'],
    'radar': ['VV_L', 'VH_L', 'VHVV_L', 'VV_STD_L'],
    'arazi': ['LRM_25M', 'LRM_60M', 'LRM_150M', 'ROUGH'],
    'isi': ['LST_JJA_L', 'LST_DJF_L'],
}

EXTRA_ORDER = ['palsar', 'sarseason', 'interann', 'edges']
EXTRA_LOCAL = {
    'palsar': ['PAL_HH', 'PAL_HV', 'PAL_HVHH'],
    'sarseason': ['VV_WETDRY', 'VH_WETDRY'],
    'interann': ['NDVI_SPR_STD', 'NDVI_SPR_RNG', 'NDMI_LSU_STD', 'BSI_LSU_STD'],
    'edges': [],
}


def num(key):
    return float(os.environ[key].replace(',', '.'))


def auc_of(pairs):
    pos = [p for c, p in pairs if c == 1]
    neg = [p for c, p in pairs if c == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a > b else (0.5 if a == b else 0.0)
    return wins / (len(pos) * len(neg))


def youden(pairs):
    best_j, best_t = -1.0, 0.5
    npos = sum(1 for c, _ in pairs if c == 1)
    nneg = len(pairs) - npos
    if npos == 0 or nneg == 0:
        return 0.5, None
    for k in range(5, 96):
        t = k / 100.0
        tp = sum(1 for c, p in pairs if c == 1 and p >= t)
        fp = sum(1 for c, p in pairs if c == 0 and p >= t)
        j = tp / npos - fp / nneg
        if j > best_j:
            best_j, best_t = j, t
    return best_t, best_j


def box(lon, lat, w, h):
    d_lat = (h / 2) / 111320
    d_lon = (w / 2) / (111320 * math.cos(math.radians(lat)))
    return ee.Geometry.Rectangle([lon - d_lon, lat - d_lat, lon + d_lon, lat + d_lat], None, False)


def mask_s2(img):
    scl = img.select('SCL')
    ok = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(7))
    return img.updateMask(ok).divide(10000).copyProperties(img, ['system:time_start'])


def ndvi_of(img):
    return img.normalizedDifference(['B8', 'B4']).rename('NDVI')


def s2_indices(c, tag):
    c = c.select(['B2', 'B4', 'B5', 'B8', 'B11', 'B12'])
    ndvi = c.normalizedDifference(['B8', 'B4']).rename('NDVI_' + tag)
    ndre = c.normalizedDifference(['B8', 'B5']).rename('NDRE_' + tag)
    ndmi = c.normalizedDifference(['B8', 'B11']).rename('NDMI_' + tag)
    nbr2 = c.normalizedDifference(['B11', 'B12']).rename('NBR2_' + tag)
    bsi = c.expression(
        '((SW + R) - (N + B)) / ((SW + R) + (N + B))',
        {'SW': c.select('B11'), 'R': c.select('B4'), 'N': c.select('B8'), 'B': c.select('B2')},
    ).rename('BSI_' + tag)
    clay = c.select('B11').divide(c.select('B12')).rename('CLAY_' + tag)
    iron = c.select('B4').divide(c.select('B2')).rename('IRON_' + tag)
    swir = c.select('B11').rename('SWIR_' + tag)
    return ee.Image.cat([ndvi, ndre, ndmi, nbr2, bsi, clay, iron, swir])


def month_filter(months):
    return ee.Filter.Or(*[ee.Filter.calendarRange(m, m, 'month') for m in months])


def safe_mean(col, band, name):
    img = ee.Image(ee.Algorithms.If(
        col.size().gt(0), col.select(band).mean(), ee.Image.constant(0).rename(band)))
    return img.select(band).rename(name)


def loc_anom(feat, base):
    b = feat.select(base)
    return b.subtract(b.focalMedian(10, 'circle', 'pixels')).rename(base + '_L')


def lst_collection(aoi):
    def prep(img):
        qa = img.select('QA_PIXEL')
        bad = qa.bitwiseAnd(26).neq(0)
        lst = img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('LST')
        return lst.updateMask(bad.Not()).copyProperties(img, ['system:time_start'])
    l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
    return (l8.merge(l9).filterBounds(aoi)
            .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01').map(prep))


def s2_collection(aoi):
    return (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(aoi)
        .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60))
        .map(mask_s2)
    )


def bsi_of(c):
    return c.expression(
        '((SW + R) - (N + B)) / ((SW + R) + (N + B))',
        {'SW': c.select('B11'), 'R': c.select('B4'), 'N': c.select('B8'), 'B': c.select('B2')},
    )


def palsar_features(aoi):
    col = (ee.ImageCollection('JAXA/ALOS/PALSAR/YEARLY/SAR_EPOCH')
           .filterBounds(aoi).filterDate('2015-01-01', '2025-01-01'))

    def to_db(img):
        ok = img.select('HH').gt(0).And(img.select('HV').gt(0))
        hh = img.select('HH').pow(2).log10().multiply(10).subtract(83).rename('PAL_HH')
        hv = img.select('HV').pow(2).log10().multiply(10).subtract(83).rename('PAL_HV')
        return ee.Image.cat([hh, hv]).updateMask(ok)

    m = col.map(to_db).mean()
    ratio = m.select('PAL_HV').subtract(m.select('PAL_HH')).rename('PAL_HVHH')
    return ee.Image.cat([m, ratio])


def sar_season_features(aoi):
    s1 = (
        ee.ImageCollection('COPERNICUS/S1_GRD')
        .filterBounds(aoi)
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
    )
    wet = s1.filter(month_filter([3, 4]))
    dry = s1.filter(month_filter([8, 9]))
    vv = safe_mean(wet, 'VV', 'W').subtract(safe_mean(dry, 'VV', 'D')).rename('VV_WETDRY')
    vh = safe_mean(wet, 'VH', 'W').subtract(safe_mean(dry, 'VH', 'D')).rename('VH_WETDRY')
    return ee.Image.cat([vv, vh])


def yearly_index(s2, y, start, end, fn, name):
    col = s2.filterDate(f'{y}-{start}', f'{y}-{end}')
    empty = ee.Image.constant(0).rename(name).updateMask(ee.Image.constant(0))
    return ee.Image(ee.Algorithms.If(col.size().gt(0), fn(col.median()).rename(name), empty))


def interannual_features(s2):
    spr = ee.ImageCollection.fromImages([
        yearly_index(s2, y, '04-01', '07-01', lambda c: c.normalizedDifference(['B8', 'B4']), 'NDVI')
        for y in YEARS])
    lsu_ndmi = ee.ImageCollection.fromImages([
        yearly_index(s2, y, '08-01', '10-01', lambda c: c.normalizedDifference(['B8', 'B11']), 'NDMI')
        for y in YEARS])
    lsu_bsi = ee.ImageCollection.fromImages([
        yearly_index(s2, y, '08-01', '10-01', bsi_of, 'BSI') for y in YEARS])
    spr_std = spr.reduce(ee.Reducer.stdDev()).rename('NDVI_SPR_STD')
    spr_rng = spr.max().subtract(spr.min()).rename('NDVI_SPR_RNG')
    ndmi_std = lsu_ndmi.reduce(ee.Reducer.stdDev()).rename('NDMI_LSU_STD')
    bsi_std = lsu_bsi.reduce(ee.Reducer.stdDev()).rename('BSI_LSU_STD')
    return ee.Image.cat([spr_std, spr_rng, ndmi_std, bsi_std])


def edge_features(s2):
    sw = s2.filter(month_filter([6, 7, 8, 9])).median().select('B11').unitScale(0, 0.5)
    e1 = ee.Image(ee.Algorithms.CannyEdgeDetector(sw, 0.25, 1)).focalMean(2, 'circle', 'pixels')
    nd = s2.filter(month_filter([3, 4, 5])).median().normalizedDifference(['B8', 'B4']).unitScale(-0.2, 0.8)
    e2 = ee.Image(ee.Algorithms.CannyEdgeDetector(nd, 0.25, 1)).focalMean(2, 'circle', 'pixels')
    return ee.Image.cat([e1.rename('EDGE_DENS'), e2.rename('EDGE_VEG')])


def extra_group(g, aoi, s2):
    if g == 'palsar':
        return palsar_features(aoi)
    if g == 'sarseason':
        return sar_season_features(aoi)
    if g == 'interann':
        return interannual_features(s2)
    if g == 'edges':
        return edge_features(s2)
    raise ValueError(g)


def probe_image(img, aoi):
    try:
        d = img.reduceRegion(ee.Reducer.mean(), aoi, 60, maxPixels=1e8, bestEffort=True).getInfo()
        return bool(d) and any(v is not None for v in d.values())
    except Exception as e:
        print('ek grup hatasi', str(e)[:200], flush=True)
        return False


def build_features(aoi, active):
    s2 = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(aoi)
        .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60))
        .map(mask_s2)
    )
    parts = []
    for tag, months in SEASONS.items():
        comp = s2.filter(month_filter(months)).median()
        parts.append(s2_indices(comp, tag))
    ndvi_all = s2.map(ndvi_of)
    ndvi_std = ndvi_all.reduce(ee.Reducer.stdDev()).rename('NDVI_STD')
    pct = ndvi_all.reduce(ee.Reducer.percentile([10, 90]))
    ndvi_amp = pct.select('NDVI_p90').subtract(pct.select('NDVI_p10')).rename('NDVI_AMP')

    s1 = (
        ee.ImageCollection('COPERNICUS/S1_GRD')
        .filterBounds(aoi)
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
    )
    vv = safe_mean(s1, 'VV', 'VV')
    vh = safe_mean(s1, 'VH', 'VH')
    vhvv = vh.subtract(vv).rename('VHVV')
    vv_std = s1.select('VV').reduce(ee.Reducer.stdDev()).rename('VV_STD')
    vv_asc = safe_mean(s1.filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING')), 'VV', 'VV_ASC')
    vv_desc = safe_mean(s1.filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING')), 'VV', 'VV_DESC')

    lst = lst_collection(aoi)

    def lst_season(months, name):
        col = lst.filter(month_filter(months))
        return ee.Image(ee.Algorithms.If(
            col.size().gt(0), col.median(), ee.Image.constant(0).rename('LST'))).select('LST').rename(name)

    lst_jja = lst_season(SEASONS['JJA'], 'LST_JJA')
    lst_djf = lst_season(SEASONS['DJF'], 'LST_DJF')

    dem_col = ee.ImageCollection(DEM_ID).filterBounds(aoi)
    proj = dem_col.first().projection()
    dem = dem_col.select('DEM').mosaic().setDefaultProjection(proj).rename('ELEV')
    land = dem_col.select('WBM').mosaic().setDefaultProjection(proj).eq(0)
    lrm25 = dem.subtract(dem.focalMean(25, 'circle', 'meters')).rename('LRM_25M')
    lrm60 = dem.subtract(dem.focalMean(60, 'circle', 'meters')).rename('LRM_60M')
    lrm150 = dem.subtract(dem.focalMean(150, 'circle', 'meters')).rename('LRM_150M')
    slope = ee.Terrain.slope(dem).rename('SLOPE')
    rough = dem.reduceNeighborhood(ee.Reducer.stdDev(), ee.Kernel.circle(45, 'meters')).rename('ROUGH')
    hill = (
        ee.ImageCollection([ee.Terrain.hillshade(dem, a, 40) for a in [0, 90, 180, 270]])
        .mean().rename('HILLSHADE_MULTI')
    )

    extras = [extra_group(g, aoi, s2) for g in active]
    base = ee.Image.cat(
        parts + [ndvi_std, ndvi_amp, vv, vh, vhvv, vv_std, vv_asc, vv_desc, lst_jja, lst_djf,
                 lrm25, lrm60, lrm150, slope, rough] + extras
    ).float()
    local = LOCAL_BASE + [b for g in active for b in EXTRA_LOCAL.get(g, [])]
    locs = [loc_anom(base, b) for b in local]
    feat = ee.Image.cat([base] + locs).float()
    ndvi_max = ee.Image.cat([base.select('NDVI_' + t) for t in SEASONS]).reduce(ee.Reducer.max()).rename('NDVI_MAX')
    return {'feat': feat, 'land': land, 'hill': hill, 'ndvi_max': ndvi_max}


def read_label_polygons():
    with open(LABELS_FILE, encoding='utf-8') as fh:
        gj = json.load(fh)
    out = []
    for f in gj.get('features', []):
        g = f.get('geometry')
        if g and g.get('type') == 'Polygon':
            out.append(ee.Feature(ee.Geometry(g, None, False).buffer(POS_BUFFER_M)))
    return ee.FeatureCollection(out)


def collect_rows(feat_f, names, train_aoi, pos_fc):
    pos = feat_f.sampleRegions(collection=pos_fc, properties=[], scale=10, geometries=True, tileScale=4)
    neg_region = train_aoi.difference(pos_fc.geometry().buffer(40), 1)
    neg_pts = ee.FeatureCollection.randomPoints(neg_region, NEG_POINTS, 11)
    neg = feat_f.sampleRegions(collection=neg_pts, properties=[], scale=10, geometries=True, tileScale=4)
    rows = []
    for cls, fc in ((1, pos), (0, neg)):
        for f in fc.getInfo()['features']:
            p = f.get('properties', {})
            if any(p.get(n) is None for n in names):
                continue
            row = {n: float(p[n]) for n in names}
            row['cls'] = cls
            row['x'] = float(f['geometry']['coordinates'][0])
            rows.append(row)
    return rows


def rows_to_fc(rows, names):
    return ee.FeatureCollection([
        ee.Feature(None, {**{n: r[n] for n in names}, 'cls': r['cls']}) for r in rows
    ])


def make_rf():
    return ee.Classifier.smileRandomForest(
        numberOfTrees=200, minLeafPopulation=2, bagFraction=0.6, seed=7
    ).setOutputMode('PROBABILITY')


def prob_value(v):
    if isinstance(v, list):
        return float(v[1]) if len(v) > 1 else float(v[0])
    return float(v)


def cross_validate(rows, names, split_x):
    west = [r for r in rows if r['x'] < split_x]
    east = [r for r in rows if r['x'] >= split_x]
    pairs = []
    for tr, te in ((west, east), (east, west)):
        ntr = sum(r['cls'] for r in tr)
        nte = sum(r['cls'] for r in te)
        if ntr < 5 or nte < 3 or len(tr) - ntr < 5 or len(te) - nte < 3:
            continue
        clf = make_rf().train(rows_to_fc(tr, names), 'cls', names)
        out = rows_to_fc(te, names).classify(clf, 'p').getInfo()['features']
        pairs += [(int(f['properties']['cls']), prob_value(f['properties']['p'])) for f in out]
    return pairs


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

if not os.path.exists(LABELS_FILE):
    sys.exit('Etiket dosyasi yok: ' + LABELS_FILE)

print('ozellikler hazirlaniyor', flush=True)
train_aoi = box(TRAIN_LON, TRAIN_LAT, TRAIN_SIZE, TRAIN_SIZE)
active = []
for g in EXTRA_ORDER:
    ok = True
    for a in (train_aoi, aoi):
        if not probe_image(extra_group(g, a, s2_collection(a)), a):
            ok = False
            break
    print('ek grup', g, 'tamam' if ok else 'atlandi', flush=True)
    if ok:
        active.append(g)
Ftrain = build_features(train_aoi, active)
names = Ftrain['feat'].bandNames().getInfo()
print('ozellik sayisi', len(names), flush=True)
feat_train = Ftrain['feat'].unmask(-999)
pos_fc = read_label_polygons()
rows = collect_rows(feat_train, names, train_aoi, pos_fc)
n_pos = sum(r['cls'] for r in rows)
n_neg = len(rows) - n_pos
print('egitim ornekleri pozitif', n_pos, 'negatif', n_neg, flush=True)
if n_pos < 20 or n_neg < 50:
    sys.exit('Yeterli egitim ornegi yok')

pairs = cross_validate(rows, names, TRAIN_LON)
cv_auc = auc_of(pairs)
thr_model, youden_j = youden(pairs) if pairs else (0.5, None)
thr_model = min(max(thr_model, 0.35), 0.8)
print('capraz dogrulama AUC', cv_auc, 'esik', thr_model, 'youden', youden_j, flush=True)

clf = make_rf().train(rows_to_fc(rows, names), 'cls', names)
importance = {}
try:
    imp = clf.explain().getInfo().get('importance', {})
    importance = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:12])
    print('onemli ozellikler', importance, flush=True)
except Exception as e:
    print('onem hesaplanamadi', type(e).__name__, flush=True)

Ft = build_features(aoi, active)
feat = Ft['feat']
land = Ft['land']
feat_f = feat.unmask(-999)
prob = feat_f.classify(clf)
bt = prob.bandTypes().getInfo()
bn = list(bt.keys())[0]
if isinstance(bt[bn], dict) and bt[bn].get('dimensions'):
    prob = prob.arrayGet([1])
prob = prob.select(0).rename('OLASILIK').updateMask(land)

groups_eff = {k: list(v) for k, v in GROUPS.items()}
if 'palsar' in active:
    groups_eff['lband'] = ['PAL_HH_L', 'PAL_HV_L', 'PAL_HVHH_L']
if 'interann' in active:
    groups_eff['bitki'] += ['NDVI_SPR_STD_L', 'NDVI_SPR_RNG_L']
    groups_eff['toprak'] += ['NDMI_LSU_STD_L', 'BSI_LSU_STD_L']
if 'sarseason' in active:
    groups_eff['radar'] += ['VV_WETDRY_L', 'VH_WETDRY_L']
if 'edges' in active:
    groups_eff['cizgi'] = ['EDGE_DENS', 'EDGE_VEG']
gbands = sorted({b for v in groups_eff.values() for b in v})
gimg = feat.select(gbands).updateMask(land).clip(aoi)
stats = gimg.reduceRegion(
    reducer=ee.Reducer.mean().combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True),
    geometry=aoi, scale=10, maxPixels=1e9, bestEffort=True,
).getInfo()
gscore = {}
for g, bl in groups_eff.items():
    zs = []
    for b in bl:
        m, s = stats.get(b + '_mean'), stats.get(b + '_stdDev')
        if m is not None and s is not None and s > 1e-9:
            zs.append(gimg.select(b).subtract(float(m)).divide(float(s)).abs().rename('z'))
    if zs:
        gscore[g] = ee.ImageCollection.fromImages(zs).mean().focalMean(1, 'circle', 'pixels').rename(g)
print('kanit gruplari', list(gscore.keys()), flush=True)
if len(gscore) < 3:
    sys.exit('Yeterli kanit grubu yok: ' + ','.join(gscore.keys()))

gstack = ee.Image.cat(list(gscore.values()))
gthr_raw = gstack.reduceRegion(
    ee.Reducer.percentile([90]), aoi, 10, maxPixels=1e9, bestEffort=True).getInfo()
gthr = {}
for g in gscore:
    vals = [v for k, v in gthr_raw.items() if k.startswith(g) and v is not None]
    gthr[g] = float(vals[0]) if vals else 1e9
flags = [gstack.select(g).gte(gthr[g]).rename('F_' + g) for g in gscore]
evid = ee.Image.cat(flags).reduce(ee.Reducer.sum()).rename('KANIT')
score = gstack.reduce(ee.Reducer.mean()).rename('SKOR').clip(aoi)

thr_dict = score.reduceRegion(
    reducer=ee.Reducer.percentile([95]), geometry=aoi, scale=10, maxPixels=1e9, bestEffort=True,
).getInfo()
thr = float(list(thr_dict.values())[0])
print('skor esigi', thr, flush=True)

g1 = feat.select(['NDVI_MAM', 'NDVI_SON', 'BSI_MAM', 'BSI_SON'])
ndvi_diff = g1.select('NDVI_MAM').subtract(g1.select('NDVI_SON')).rename('NDVI_MEVSIM_FARKI')
bsi_diff = g1.select('BSI_MAM').subtract(g1.select('BSI_SON')).rename('BSI_MEVSIM_FARKI')

dw = (
    ee.ImageCollection(DW_ID).filterBounds(aoi)
    .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
    .select(['built', 'bare']).median()
)
dw_built = dw.select('built').rename('YAPI_OLASILIGI')
dw_bare = dw.select('bare').rename('CIPLAK_OLASILIGI')
wc = ee.ImageCollection(WC_ID).first().select('Map')
wc_built = wc.eq(50).rename('WC_BUILT')
wc_bare = wc.eq(60).rename('WC_BARE')

imgs = {
    'SKOR': score, 'OLASILIK': prob, 'KANIT': evid,
    'LRM_25M': feat.select('LRM_25M'), 'LRM_60M': feat.select('LRM_60M'),
    'HILLSHADE_MULTI': Ft['hill'],
    'NDVI_MEVSIM_FARKI': ndvi_diff, 'BSI_MEVSIM_FARKI': bsi_diff,
    'NDVI_STD': feat.select('NDVI_STD'), 'S1_VV_STD': feat.select('VV_STD').rename('S1_VV_STD'),
    'YAPI_OLASILIGI': dw_built, 'CIPLAK_OLASILIGI': dw_bare,
}
LAYERS = [
    ('SKOR', 0, 3, ['000004', '3b0f70', '8c2981', 'de4968', 'fe9f6d', 'fcfdbf']),
    ('OLASILIK', 0, 1, ['000004', '51127c', 'b73779', 'fc8961', 'fcfdbf']),
    ('KANIT', 0, max(len(gscore), 1), ['000000', '3b0f70', '8c2981', 'fe9f6d', 'fcfdbf']),
    ('YAPI_OLASILIGI', 0, 1, ['000000', '1565c0', '90caf9', 'ffffff']),
    ('CIPLAK_OLASILIGI', 0, 1, ['000000', '6d4c41', 'ffcc80', 'ffffff']),
    ('LRM_25M', -3, 3, ['2166ac', 'f7f7f7', 'b2182b']),
    ('LRM_60M', -6, 6, ['2166ac', 'f7f7f7', 'b2182b']),
    ('HILLSHADE_MULTI', 0, 255, ['000000', 'ffffff']),
    ('NDVI_MEVSIM_FARKI', -0.4, 0.4, ['2166ac', 'f7f7f7', '1b7837']),
    ('BSI_MEVSIM_FARKI', -0.3, 0.3, ['2166ac', 'f7f7f7', 'b2182b']),
    ('NDVI_STD', 0, 0.25, ['000004', '8c2981', 'fcfdbf']),
    ('S1_VV_STD', 0, 3, ['000004', '8c2981', 'fcfdbf']),
]

stack = ee.Image.cat(
    [imgs[l[0]] for l in LAYERS] + flags + [wc_built, wc_bare, Ft['ndvi_max']]
).float().clip(aoi)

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
    if time.time() - t0 > 2000:
        sys.exit('Export zaman asimi')
    if time.time() - last_print > 60:
        print('export durumu', state, int(time.time() - t0), 'sn', flush=True)
        last_print = time.time()
    time.sleep(15)
print('export tamam', int(time.time() - t0), 'sn', flush=True)

asset_img = ee.Image(asset_id)
sc = asset_img.select('SKOR')
pr = asset_img.select('OLASILIK')
ev = asset_img.select('KANIT')
bl = asset_img.select('YAPI_OLASILIGI')
br = asset_img.select('CIPLAK_OLASILIGI')
wcb = asset_img.select('WC_BUILT')
wcr = asset_img.select('WC_BARE')
nmax = asset_img.select('NDVI_MAX')


def clean(mask):
    return mask.rename('m').focalMin(1, 'square', 'pixels').focalMax(1, 'square', 'pixels')


def vec(mask, kind, min_area, limit, sort_key):
    v = clean(mask).selfMask().addBands(pr).reduceToVectors(
        geometry=aoi, scale=10, geometryType='polygon', eightConnected=True,
        labelProperty='m', reducer=ee.Reducer.mean(), maxPixels=1e9, bestEffort=True,
    )
    v = v.map(lambda f: f.set({'area_m2': f.geometry().area(1), 'kind': kind}))
    return v.filter(ee.Filter.gte('area_m2', min_area)).sort(sort_key, False).limit(limit)


min_evid = 2 if len(gscore) <= 5 else 3
anomaly = vec(pr.gte(thr_model).And(ev.gte(min_evid)), 'anomali', 300, 150, 'mean')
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
sel_bands = ['SKOR', 'OLASILIK', 'KANIT', 'YAPI_OLASILIGI', 'CIPLAK_OLASILIGI', 'WC_BUILT',
             'WC_BARE', 'NDVI_MAX', 'LRM_60M'] + ['F_' + g for g in gscore]
allv = asset_img.select(sel_bands).reduceRegions(collection=allv, reducer=ee.Reducer.mean(), scale=10)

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
        'prob': rnd(p.get('OLASILIK')),
        'evid': rnd(p.get('KANIT'), 1),
        'area_m2': rnd(p.get('area_m2'), 0),
        'built_p': rnd(p.get('YAPI_OLASILIGI')),
        'bare_p': rnd(p.get('CIPLAK_OLASILIGI')),
        'wc_built': rnd(p.get('WC_BUILT')),
        'wc_bare': rnd(p.get('WC_BARE')),
        'ndvi_max': rnd(p.get('NDVI_MAX')),
        'relief60': rnd(p.get('LRM_60M')),
    }
    gl = [g for g in gscore if (p.get('F_' + g) or 0) >= 0.5]
    if gl:
        props['groups'] = ','.join(gl)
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
    'threshold': thr,
    'dem': DEM_ID,
    'counts': counts,
    'model': {
        'type': 'random_forest_probability',
        'train_pos': n_pos,
        'train_neg': n_neg,
        'cv_auc': None if cv_auc is None else round(cv_auc, 3),
        'cv_pairs': len(pairs),
        'threshold': thr_model,
        'youden_j': None if youden_j is None else round(youden_j, 3),
        'groups': list(gscore.keys()),
        'extra_groups': active,
        'min_evidence': min_evid,
        'top_features': {k: round(float(v), 2) for k, v in importance.items()},
    },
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
