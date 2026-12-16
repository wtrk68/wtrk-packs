import bisect
import json
import math
import os

import ee

PROJECT = 'wtrksatellite'
YEARS = [2021, 2022, 2023, 2024, 2025]
DEM_ID = 'COPERNICUS/DEM/GLO30_2024_1'
RADII = [30, 60, 100]
CTX = 500.0

LON = float(os.environ['LON'].replace(',', '.'))
LAT = float(os.environ['LAT'].replace(',', '.'))

key = os.environ['EE_KEY']
email = json.loads(key)['client_email']
ee.Initialize(ee.ServiceAccountCredentials(email, key_data=key), project=PROJECT)
try:
    ee.data.setDeadline(0)
except Exception:
    pass

d_lat = CTX / 111320
d_lon = CTX / (111320 * math.cos(math.radians(LAT)))
aoi = ee.Geometry.Rectangle([LON - d_lon, LAT - d_lat, LON + d_lon, LAT + d_lat], None, False)
site = ee.Geometry.Point([LON, LAT])
circles = ee.FeatureCollection([ee.Feature(site.buffer(r), {'r': r}) for r in RADII])


def mask_s2(img):
    scl = img.select('SCL')
    ok = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(7))
    return img.updateMask(ok).divide(10000).copyProperties(img, ['system:time_start'])


def ndvi_of(img):
    return img.normalizedDifference(['B8', 'B4'])


def ndre_of(img):
    return img.normalizedDifference(['B8A', 'B5'])


def bsi_of(img):
    return img.expression(
        '((SW + R) - (N + B)) / ((SW + R) + (N + B))',
        {'SW': img.select('B11'), 'R': img.select('B4'), 'N': img.select('B8'), 'B': img.select('B2')},
    )


s2_all = (
    ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60))
    .map(mask_s2)
)


def season(months):
    f = ee.Filter.Or(*[ee.Filter.calendarRange(m, m, 'month') for m in months])
    return s2_all.filter(f)


bands = []
for tag, months in [('DJF', [12, 1, 2]), ('MAM', [3, 4, 5]), ('JJA', [6, 7, 8]), ('SON', [9, 10, 11])]:
    med = season(months).median()
    bands.append(ndvi_of(med).rename('NDVI_' + tag))
    bands.append(ndre_of(med).rename('NDRE_' + tag))
    if tag in ('DJF', 'JJA'):
        bands.append(bsi_of(med).rename('BSI_' + tag))

s1 = (
    ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
)
s1_n = s1.size().getInfo()
print('S1 goruntu sayisi', s1_n, flush=True)
if s1_n >= 12:
    bands.append(s1.select('VV').mean().rename('S1_VV_MEAN'))
    bands.append(s1.select('VV').reduce(ee.Reducer.stdDev()).rename('S1_VV_STD'))

dem_col = ee.ImageCollection(DEM_ID).filterBounds(aoi)
proj = dem_col.first().projection()
dem = dem_col.select('DEM').mosaic().setDefaultProjection(proj)
bands.append(dem.subtract(dem.focalMean(25, 'circle', 'meters')).rename('LRM_25M'))
bands.append(dem.subtract(dem.focalMean(60, 'circle', 'meters')).rename('LRM_60M'))

stack = ee.Image.cat(bands).float().clip(aoi)
names = stack.bandNames().getInfo()
print('olculer', names, flush=True)

ctx = stack.reduceRegion(
    ee.Reducer.percentile(list(range(1, 100))), aoi, 10, maxPixels=1e9, bestEffort=True,
).getInfo()
print('cevre dagilimi hazir', flush=True)
site_fc = stack.reduceRegions(collection=circles, reducer=ee.Reducer.mean(), scale=10).getInfo()['features']
site_vals = {int(f['properties']['r']): f['properties'] for f in site_fc}

rows = []
for n in names:
    dist = [ctx.get(f'{n}_p{p}') for p in range(1, 100)]
    if any(v is None for v in dist):
        continue
    row = {'band': n, 'median': dist[49]}
    for r in RADII:
        v = site_vals.get(r, {}).get(n)
        row[r] = None if v is None else (v, bisect.bisect_left(dist, v))
    rows.append(row)

rows.sort(key=lambda x: -abs((x[60][1] if x[60] else 50) - 50))
print('')
print('Nokta', LON, LAT, '| baglam: 1 km kare | yuzdelik = bagliamdaki piksellerin yuzde kaci bu degerden dusuk')
print('olcu                  medyan   |  r=30 m          |  r=60 m          |  r=100 m')
for x in rows:
    parts = []
    for r in RADII:
        if x[r] is None:
            parts.append('      -         ')
        else:
            parts.append(f'{x[r][0]:8.3f} %{x[r][1]:3d}  ')
    print(f'{x["band"]:<20} {x["median"]:8.3f}  | ' + ' | '.join(parts))
print('')
print('Not: %50 baglamin ortasi demek; %5 altinda veya %95 ustunde olan olculer cevreden belirgin ayrisiyor.')
