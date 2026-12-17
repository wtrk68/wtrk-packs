import json
import os
import re

src = open('scripts/diagnose.py', encoding='utf-8').read()
head = src.split("\ntrain_aoi = box(")[0]
exec(compile(head, 'diagnose_head', 'exec'), globals())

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
OUT_V = 'diagnostics/dogrulama.json'
test_aoi = box(34.2492, 38.1421, 1200, 1200)

train_aoi = box(TRAIN_LON, TRAIN_LAT, TRAIN_SIZE, TRAIN_SIZE)
Ft = build_features(train_aoi, ACTIVE)
names = Ft['feat'].bandNames().getInfo()
pos_fc = read_label_polygons()
rows = collect_rows_xy(Ft['feat'].unmask(-999), names, train_aoi, pos_fc)
print('ornekler', sum(r['cls'] for r in rows), len(rows), flush=True)

sets = {
    'hepsi': names,
    'sadece_yerel_L': [n for n in names if n.endswith('_L')],
    'sadece_mutlak': [n for n in names if not n.endswith('_L')],
    'sadece_lband': [n for n in names if n.startswith('PAL_')],
}
Fte = build_features(test_aoi, ACTIVE)
feat_te = Fte['feat'].unmask(-999)
land = Fte['land']
out = {'modeller': {}, 'kara_maskesi': {}}
for nm_pt, (la, lo) in PTS.items():
    g = ee.Geometry.Point([lo, la]).buffer(15)
    try:
        st = land.reduceRegion(ee.Reducer.mean(), g, 10, maxPixels=1e7).getInfo()
        out['kara_maskesi'][nm_pt] = rd(list(st.values())[0])
    except Exception as e:
        out['kara_maskesi'][nm_pt] = str(e)[:100]

for label, nm in sets.items():
    res = {'n_ozellik': len(nm), 'noktalar': {}}
    try:
        clf = make_rf().train(rows_to_fc(rows, nm), 'cls', nm)
        p = feat_te.select(nm).classify(clf).select(0).rename('p')
        raw = p.reduceRegion(ee.Reducer.percentile(list(range(1, 100))), test_aoi, 10,
                             maxPixels=1e9, bestEffort=True).getInfo()
        pct = {}
        for k, v in raw.items():
            m = re.search(r'p(\d+)$', k)
            if m and v is not None:
                pct[int(m.group(1))] = float(v)
        fr = p.gte(0.35).reduceRegion(ee.Reducer.mean(), test_aoi, 10, maxPixels=1e9, bestEffort=True).getInfo()
        res['alan_oran_p_0.35_ustu'] = rd(list(fr.values())[0])
        res['esik_ilk3_yuzde'] = rd(pct.get(97))
        res['medyan_p'] = rd(pct.get(50))
        for nm_pt, (la, lo) in PTS.items():
            g = ee.Geometry.Point([lo, la]).buffer(15)
            st = p.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.max(), sharedInputs=True),
                                g, 10, maxPixels=1e7).getInfo()
            vm, vx = st.get('p_mean'), st.get('p_max')

            def rank(v):
                return None if v is None else sum(1 for q in pct.values() if q <= v)

            res['noktalar'][nm_pt] = {'p_ort': rd(vm), 'p_max': rd(vx),
                                      'sira_ort': rank(vm), 'sira_max': rank(vx)}
    except Exception as e:
        res['hata'] = str(e)[:200]
    out['modeller'][label] = res
    with open(OUT_V, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print(label, json.dumps(res), flush=True)
print('dogrulama tamam', flush=True)
