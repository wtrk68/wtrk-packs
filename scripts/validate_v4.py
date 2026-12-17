import json
import os
import re
import sys

sys.path.insert(0, 'scripts')
from v4_patch import patched_source

head = patched_source().split("\nname = re.sub(")[0]
exec(compile(head, 'v4_head', 'exec'), globals())

key = os.environ['EE_KEY']
email = json.loads(key)['client_email']
ee.Initialize(ee.ServiceAccountCredentials(email, key_data=key), project=PROJECT)

ACTIVE = ['palsar', 'sarseason', 'interann', 'edges']
OUT_V = 'diagnostics/dogrulama_v4.json'
os.makedirs('diagnostics', exist_ok=True)
PTS = {
    'kilise': (38.142424, 34.249416),
    'golet': (38.141805, 34.249026),
    'kuyu1': (38.142203, 34.249325),
    'kuyu2': (38.142242, 34.249160),
    'kuyu3': (38.142242, 34.249118),
    'kuyu4': (38.142248, 34.249082),
    'kuyu5': (38.142252, 34.249043),
    'kuyu6': (38.142267, 34.248890),
}


def rd(v):
    return None if v is None else round(float(v), 3)


def save(obj):
    with open(OUT_V, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=1)


train_aoi = box(TRAIN_LON, TRAIN_LAT, TRAIN_SIZE, TRAIN_SIZE)
Ft = build_features(train_aoi, ACTIVE)
names = Ft['feat'].bandNames().getInfo()
rows = collect_rows(Ft['feat'].unmask(-999), names, train_aoi, read_label_polygons())
hard_aoi = box(HARD_LON, HARD_LAT, HARD_SIZE, HARD_SIZE)
Fh = build_features(hard_aoi, ACTIVE)
feat_h = Fh['feat'].unmask(-999)
water = Fh['water']
water_rows = collect_water_rows(feat_h, names, water, hard_aoi, 200)
train_rows = rows + water_rows
names_loc = [n for n in names if n.endswith('_L')]
print('egitim', len(rows), 'su negatif', len(water_rows), flush=True)

out = {'egitim_satir': len(rows), 'su_negatif': len(water_rows), 'noktalar': {}, 'modeller': {}}
dist = water.distance(ee.Kernel.euclidean(150, 'meters'))
water_buf = water.focalMax(WATER_DIST_M, 'circle', 'meters')
info_img = ee.Image.cat([dist.rename('dist'), water_buf.rename('buf')])
for nm_pt, (la, lo) in PTS.items():
    try:
        st = info_img.reduceRegion(ee.Reducer.first(), ee.Geometry.Point([lo, la]), 10).getInfo()
        out['noktalar'][nm_pt] = {'su_uzakligi_m': rd(st.get('dist')), 'maskeli_halka_icinde': st.get('buf')}
    except Exception as e:
        out['noktalar'][nm_pt] = {'hata': str(e)[:100]}
save(out)

dc = out['noktalar']['kilise'].get('su_uzakligi_m')
coords = [[lo, la] for (la, lo) in PTS.values()]
excl = ee.Geometry.MultiPoint(coords).buffer(80)
far = ee.Image.constant(1).paint(ee.FeatureCollection([ee.Feature(excl)]), 0)
ctrl = dist.gte((dc or 30) - 10).And(dist.lte((dc or 30) + 10)).And(water.eq(0)).And(far.eq(1))


def qtile(vals, q):
    s = sorted(vals)
    return None if not s else rd(s[min(len(s) - 1, int(q * len(s)))])


for label, nm in (('hepsi', names), ('yerel', names_loc)):
    res = {}
    try:
        clf = make_rf().train(rows_to_fc(train_rows, nm), 'cls', nm)
        p = feat_h.select(nm).classify(clf).select(0)
        k15 = ee.Kernel.circle(15, 'meters')
        img = ee.Image.cat([
            p.reduceNeighborhood(ee.Reducer.mean(), k15).rename('pm'),
            p.reduceNeighborhood(ee.Reducer.max(), k15).rename('px'),
        ])
        smp = img.updateMask(ctrl).sample(region=hard_aoi, scale=10, numPixels=400, seed=2, tileScale=4).getInfo()
        cm = [f['properties']['pm'] for f in smp['features'] if f['properties'].get('pm') is not None]
        cx = [f['properties']['px'] for f in smp['features'] if f['properties'].get('px') is not None]
        res['kontrol_sayisi'] = len(cm)
        res['kontrol_pm_q50_q90_q95'] = [qtile(cm, 0.5), qtile(cm, 0.9), qtile(cm, 0.95)]
        res['kontrol_px_q50_q90_q95'] = [qtile(cx, 0.5), qtile(cx, 0.9), qtile(cx, 0.95)]
        res['noktalar'] = {}
        for nm_pt, (la, lo) in PTS.items():
            st = img.reduceRegion(ee.Reducer.first(), ee.Geometry.Point([lo, la]), 10).getInfo()
            pm, px = st.get('pm'), st.get('px')
            res['noktalar'][nm_pt] = {
                'pm': rd(pm), 'px': rd(px),
                'kontrol_orani_pm_ustu': rd(sum(1 for v in cm if v >= pm) / len(cm)) if cm and pm is not None else None,
                'kontrol_orani_px_ustu': rd(sum(1 for v in cx if v >= px) / len(cx)) if cx and px is not None else None,
            }
    except Exception as e:
        res['hata'] = str(e)[:200]
    out['modeller'][label] = res
    save(out)
    print(label, json.dumps(res), flush=True)
print('dogrulama v4 tamam', flush=True)
