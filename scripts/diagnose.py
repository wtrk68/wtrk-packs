import json
import os
import random
import sys
import time

src = open('scripts/build_pack_v3.py', encoding='utf-8').read()
head = src.split("\nname = re.sub(")[0]
exec(compile(head, 'build_pack_v3_head', 'exec'), globals())

key = os.environ['EE_KEY']
email = json.loads(key)['client_email']
ee.Initialize(ee.ServiceAccountCredentials(email, key_data=key), project=PROJECT)

ACTIVE = ['palsar', 'sarseason', 'interann', 'edges']
OUT = 'diagnostics/tani.json'
os.makedirs('diagnostics', exist_ok=True)
results = {'sets': {}, 'shift': {}}


def save():
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, indent=1)


def rd(v):
    return None if v is None else round(float(v), 3)


def collect_rows_xy(feat_f, nms, aoi_t, pos_fc):
    pos = feat_f.sampleRegions(collection=pos_fc, properties=[], scale=10, geometries=True, tileScale=4)
    neg_region = aoi_t.difference(pos_fc.geometry().buffer(40), 1)
    neg_pts = ee.FeatureCollection.randomPoints(neg_region, NEG_POINTS, 11)
    neg = feat_f.sampleRegions(collection=neg_pts, properties=[], scale=10, geometries=True, tileScale=4)
    out = []
    for cls, fc in ((1, pos), (0, neg)):
        for f in fc.getInfo()['features']:
            p = f.get('properties', {})
            if any(p.get(n) is None for n in nms):
                continue
            row = {n: float(p[n]) for n in nms}
            row['cls'] = cls
            row['x'] = float(f['geometry']['coordinates'][0])
            row['y'] = float(f['geometry']['coordinates'][1])
            out.append(row)
    return out


def cv_axis(rows, nm, axis, split):
    a = [r for r in rows if r[axis] < split]
    b = [r for r in rows if r[axis] >= split]
    pairs = []
    for tr, te in ((a, b), (b, a)):
        ntr = sum(r['cls'] for r in tr)
        nte = sum(r['cls'] for r in te)
        if ntr < 5 or nte < 3 or len(tr) - ntr < 5 or len(te) - nte < 3:
            continue
        clf = make_rf().train(rows_to_fc(tr, nm), 'cls', nm)
        res = rows_to_fc(te, nm).classify(clf, 'p').getInfo()['features']
        pairs += [(int(f['properties']['cls']), prob_value(f['properties']['p'])) for f in res]
    return auc_of(pairs) if pairs else None


def eval_set(label, nm, rws):
    res = {'n_ozellik': len(nm)}
    for axis, split in (('x', TRAIN_LON), ('y', TRAIN_LAT)):
        try:
            res['auc_' + axis] = rd(cv_axis(rws, nm, axis, split))
        except Exception as e:
            res['hata_' + axis] = str(e)[:150]
    results['sets'][label] = res
    save()
    print(label, res, flush=True)


train_aoi = box(TRAIN_LON, TRAIN_LAT, TRAIN_SIZE, TRAIN_SIZE)
Ft = build_features(train_aoi, ACTIVE)
names = Ft['feat'].bandNames().getInfo()
print('ozellik sayisi', len(names), flush=True)
pos_fc = read_label_polygons()
rows = collect_rows_xy(Ft['feat'].unmask(-999), names, train_aoi, pos_fc)
print('ornekler', sum(r['cls'] for r in rows), len(rows) - sum(r['cls'] for r in rows), flush=True)
results['ornek'] = {'pozitif': sum(r['cls'] for r in rows), 'negatif': len(rows) - sum(r['cls'] for r in rows)}

G = {k: list(v) for k, v in GROUPS.items()}
G['lband'] = ['PAL_HH_L', 'PAL_HV_L', 'PAL_HVHH_L']
G['bitki'] += ['NDVI_SPR_STD_L', 'NDVI_SPR_RNG_L']
G['toprak'] += ['NDMI_LSU_STD_L', 'BSI_LSU_STD_L']
G['radar'] += ['VV_WETDRY_L', 'VH_WETDRY_L']
G['cizgi'] = ['EDGE_DENS', 'EDGE_VEG']


def base_of(n):
    return n[:-2] if n.endswith('_L') else n


sets = {
    'hepsi': names,
    'sadece_yerel_L': [n for n in names if n.endswith('_L')],
    'sadece_mutlak': [n for n in names if not n.endswith('_L')],
}
for g, bl in G.items():
    bases = {base_of(b) for b in bl}
    sets['sadece_' + g] = [n for n in names if base_of(n) in bases]
    sets['haric_' + g] = [n for n in names if base_of(n) not in bases]

rr = random.Random(5)
labs = [r['cls'] for r in rows]
rr.shuffle(labs)
rows_shuf = [dict(r, cls=l) for r, l in zip(rows, labs)]
eval_set('kontrol_karisik_etiket', names, rows_shuf)

for label, nm in sets.items():
    if len(nm) < 2:
        continue
    t0 = time.time()
    try:
        eval_set(label, nm, rows)
    except Exception as e:
        results['sets'][label] = {'hata': str(e)[:150]}
        save()
    print('sure', label, int(time.time() - t0), 'sn', flush=True)

areas = {
    'mokisos_egitim': train_aoi,
    'guneydogu_6km': box(34.2496, 38.1419, 1000, 1000),
    'kuzey_3km': box(TRAIN_LON, TRAIN_LAT + 0.027, 1000, 1000),
}
feats = {k: build_features(a, ACTIVE) for k, a in areas.items()}
for label in ('hepsi', 'sadece_yerel_L', 'sadece_mutlak'):
    nm = sets[label]
    clf = make_rf().train(rows_to_fc(rows, nm), 'cls', nm)
    results['shift'][label] = {}
    for k, a in areas.items():
        try:
            p = feats[k]['feat'].unmask(-999).select(nm).classify(clf).select(0).updateMask(feats[k]['land'])
            img = ee.Image.cat([p.gte(0.35).rename('frac'), p.rename('mean')])
            st = img.reduceRegion(ee.Reducer.mean(), a, 10, maxPixels=1e9, bestEffort=True).getInfo()
            results['shift'][label][k] = {'oran_p_0.35_ustu': rd(st.get('frac')), 'ort_p': rd(st.get('mean'))}
        except Exception as e:
            results['shift'][label][k] = {'hata': str(e)[:150]}
        save()
    print('kayma', label, results['shift'][label], flush=True)

print('tani tamam', flush=True)
