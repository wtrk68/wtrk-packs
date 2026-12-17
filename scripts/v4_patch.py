def patched_source():
    src = open('scripts/build_pack_v3.py', encoding='utf-8').read()

    def rep(s, old, new):
        if s.count(old) != 1:
            raise SystemExit('v4 yama bulunamadi: ' + old[:60])
        return s.replace(old, new)

    water_fn = """WATER_DIST_M = 15
HARD_LON, HARD_LAT, HARD_SIZE = 34.2492, 38.1421, 1200


def water_core_image(aoi):
    s2w = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(aoi)
        .filterDate(f'{YEARS[0]}-01-01', f'{YEARS[-1] + 1}-01-01')
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60))
        .filter(month_filter([3, 4, 5]))
        .map(mask_s2)
    )
    wet = s2w.map(lambda i: i.normalizedDifference(['B3', 'B11']).gt(0.1).rename('W'))
    freq = wet.mean().rename('W')
    big = freq.gt(0.15).selfMask().connectedPixelCount(60, True).gte(15)
    return big.unmask(0).rename('WATER')


def build_features(aoi, active):"""
    src = rep(src, "def build_features(aoi, active):", water_fn)

    src = rep(src, "    land = dem_col.select('WBM').mosaic().setDefaultProjection(proj).eq(0)\n",
              "    land = dem_col.select('WBM').mosaic().setDefaultProjection(proj).eq(0)\n"
              "    water = water_core_image(aoi)\n"
              "    water_buf = water.focalMax(WATER_DIST_M, 'circle', 'meters')\n"
              "    land = land.And(water_buf.Not())\n")
    src = rep(src, "return {'feat': feat, 'land': land, 'hill': hill, 'ndvi_max': ndvi_max}",
              "return {'feat': feat, 'land': land, 'hill': hill, 'ndvi_max': ndvi_max, 'water': water}")

    water_rows_fn = """def collect_water_rows(feat_f, names, water, aoi_h, n):
    core = water.focalMin(10, 'circle', 'meters').selfMask()
    smp = feat_f.updateMask(core).sample(
        region=aoi_h, scale=10, numPixels=n, seed=3, geometries=True, tileScale=4)
    rows_w = []
    for f in smp.getInfo()['features']:
        p = f.get('properties', {})
        if any(p.get(k) is None for k in names):
            continue
        row = {k: float(p[k]) for k in names}
        row['cls'] = 0
        row['x'] = float(f['geometry']['coordinates'][0])
        rows_w.append(row)
    return rows_w


def rows_to_fc(rows, names):"""
    src = rep(src, "def rows_to_fc(rows, names):", water_rows_fn)

    src = rep(src, "    sys.exit('Yeterli egitim ornegi yok')\n",
              "    sys.exit('Yeterli egitim ornegi yok')\n"
              "water_rows = []\n"
              "try:\n"
              "    hard_aoi = box(HARD_LON, HARD_LAT, HARD_SIZE, HARD_SIZE)\n"
              "    Fhard = build_features(hard_aoi, active)\n"
              "    water_rows = collect_water_rows(Fhard['feat'].unmask(-999), names, Fhard['water'], hard_aoi, 200)\n"
              "except Exception as e:\n"
              "    print('su negatif ornekleri alinamadi', str(e)[:200], flush=True)\n"
              "print('su negatif ornekleri', len(water_rows), flush=True)\n"
              "train_rows = rows + water_rows\n"
              "names_loc = [n for n in names if n.endswith('_L')]\n")
    src = rep(src, "clf = make_rf().train(rows_to_fc(rows, names), 'cls', names)\nimportance = {}",
              "clf = make_rf().train(rows_to_fc(train_rows, names), 'cls', names)\n"
              "clf_loc = make_rf().train(rows_to_fc(train_rows, names_loc), 'cls', names_loc)\n"
              "importance = {}")

    src = rep(src, "prob = prob.select(0).rename('OLASILIK').updateMask(land)\n",
              "prob = prob.select(0).rename('OLASILIK').updateMask(land)\n"
              "prob_loc = feat_f.select(names_loc).classify(clf_loc).select(0).rename('OLASILIK_YEREL').updateMask(land)\n"
              "QS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 97, 99]\n\n\n"
              "def pct_thr(img):\n"
              "    d = img.reduceRegion(ee.Reducer.percentile(QS), aoi, 10, maxPixels=1e9, bestEffort=True).getInfo()\n"
              "    out_t = {}\n"
              "    for k, v in d.items():\n"
              "        m = re.search(r'p(\\d+)$', k)\n"
              "        if m and v is not None:\n"
              "            out_t[int(m.group(1))] = float(v)\n"
              "    return out_t\n\n\n"
              "def rank_img(img, th):\n"
              "    return ee.Image.cat([img.gte(th[q]) for q in sorted(th)]).reduce(ee.Reducer.sum()).divide(len(th))\n\n\n"
              "th_all = pct_thr(prob)\n"
              "th_loc = pct_thr(prob_loc)\n"
              "if 90 not in th_all or 90 not in th_loc:\n"
              "    sys.exit('Yuzdelik esikleri hesaplanamadi')\n"
              "print('esik ilk10 hepsi', th_all[90], 'yerel', th_loc[90], flush=True)\n"
              "sira = ee.Image.cat([rank_img(prob, th_all), rank_img(prob_loc, th_loc)]).reduce(ee.Reducer.min()).rename('SIRA')\n")

    src = rep(src, "if 'palsar' in active:\n    groups_eff['lband'] = ['PAL_HH_L', 'PAL_HV_L', 'PAL_HVHH_L']\n", "")
    src = rep(src, "if 'edges' in active:\n    groups_eff['cizgi'] = ['EDGE_DENS', 'EDGE_VEG']\n", "")

    src = rep(src, "    'SKOR': score, 'OLASILIK': prob, 'KANIT': evid,\n",
              "    'SKOR': score, 'OLASILIK': prob, 'SIRA': sira, 'KANIT': evid,\n")
    src = rep(src, "    ('OLASILIK', 0, 1, ['000004', '51127c', 'b73779', 'fc8961', 'fcfdbf']),\n",
              "    ('OLASILIK', 0, 1, ['000004', '51127c', 'b73779', 'fc8961', 'fcfdbf']),\n"
              "    ('SIRA', 0, 1, ['000004', '3b0f70', '8c2981', 'fe9f6d', 'fcfdbf']),\n")
    src = rep(src, "+ flags + [wc_built, wc_bare, Ft['ndvi_max']]", "+ flags + [prob_loc, wc_built, wc_bare, Ft['ndvi_max']]")

    src = rep(src, "anomaly = vec(pr.gte(thr_model).And(ev.gte(min_evid)), 'anomali', 300, 150, 'mean')",
              "pl = asset_img.select('OLASILIK_YEREL')\n"
              "anomaly = vec(pr.gte(th_all[90]).And(pl.gte(th_loc[90])).And(ev.gte(min_evid)), 'anomali', 300, 150, 'mean')")
    src = rep(src, "sel_bands = ['SKOR', 'OLASILIK', 'KANIT',", "sel_bands = ['SKOR', 'OLASILIK', 'OLASILIK_YEREL', 'SIRA', 'KANIT',")
    src = rep(src, "        'prob': rnd(p.get('OLASILIK')),\n",
              "        'prob': rnd(p.get('OLASILIK')),\n"
              "        'prob_loc': rnd(p.get('OLASILIK_YEREL')),\n"
              "        'sira': rnd(p.get('SIRA')),\n")
    src = rep(src, "        'min_evidence': min_evid,\n",
              "        'min_evidence': min_evid,\n"
              "        'water_rows': len(water_rows),\n"
              "        'rank_rule': 'top10pct_both_models',\n")
    return src
