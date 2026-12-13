"""Independent check against Sen1Floods11 hand labels (Bonafilia et al., 2020).

Sen1Floods11 hand-labels water on 10 m Sentinel-1/2 chips from 11 flood events (2016-2019).
We aggregate the labels onto a 250 m grid with the GFD cell size, remove permanent water (JRC GSW),
compute the same 17 predictors in Earth Engine and score models trained on GFD only.

Differences from GFD labels (state these in the paper): a single-date snapshot instead of the
maximum extent over the event; 10 m optical/radar hand labels instead of MODIS; all water is labelled,
so permanent water is removed with JRC GSW (seasonality = 12 months) instead of GFD's own band.

Usage: python scripts/sen1floods11_check.py extract   # local aggregation + Earth Engine sampling
       python scripts/sen1floods11_check.py evaluate
"""

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import rasterio

from src.preprocessing.feature_engineering import ALL_FEATURES

SEED = 42
RAW = REPO / "data/raw/sen1floods11"
OUT = REPO / "data/processed/sen1floods11_v1"
CELL = 0.002245788210298804  # GFD flooded-band pixel size (degrees), read from the GFD projection
EVENT_DAYS = 12  # median GFD event duration; the meteorological window ends on the Sentinel-1 date
PER_CLASS_PER_CHIP = 30
MIN_PIXELS = 560  # of ~622 10 m pixels in a full 250 m cell
FLOODED_MIN, DRY_MAX = 0.5, 0.05  # cell water fraction; cells in between are mixed and dropped
CHIP_PREFIX_TO_ISO = {"Bolivia": "BOL", "Ghana": "GHA", "India": "IND", "Mekong": "KHM", "Nigeria": "NGA",
                      "Pakistan": "PAK", "Paraguay": "PRY", "Somalia": "SOM", "Spain": "ESP",
                      "Sri-Lanka": "LKA", "USA": "USA"}


def chip_cells(path: Path) -> pd.DataFrame:
    """Aggregate one 10 m label chip (-1 nodata, 0 dry, 1 water) onto global 250 m GFD-sized cells."""
    with rasterio.open(path) as r:
        a, t = r.read(1), r.transform
    rows, cols = np.indices(a.shape)
    lon, lat = t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e
    i, j = np.floor((90 - lat) / CELL).astype(int), np.floor((lon + 180) / CELL).astype(int)
    df = pd.DataFrame({"i": i.ravel(), "j": j.ravel(), "valid": (a >= 0).ravel(), "water": (a == 1).ravel()})
    g = df.groupby(["i", "j"]).agg(n=("valid", "size"), n_valid=("valid", "sum"), n_water=("water", "sum")).reset_index()
    g = g[(g.n >= MIN_PIXELS) & (g.n_valid >= 0.9 * g.n)]
    g["water_frac"] = g.n_water / g.n_valid
    g["lon"], g["lat"] = -180 + (g.j + 0.5) * CELL, 90 - (g.i + 0.5) * CELL
    g["chip"] = path.stem.replace("_LabelHand", "")
    return g


def candidate_points() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    parts = []
    for f in sorted((RAW / "LabelHand").glob("*.tif")):
        g = chip_cells(f)
        for cls, sel in [(1, g.water_frac >= FLOODED_MIN), (0, g.water_frac <= DRY_MAX)]:
            c = g[sel]
            parts.append(c.iloc[rng.permutation(len(c))[:PER_CLASS_PER_CHIP]].assign(candidate=cls))
    pts = pd.concat(parts, ignore_index=True)
    pts["s1f11_event"] = pts.chip.str.split("_").str[0]
    pts["iso3"] = pts.s1f11_event.map(CHIP_PREFIX_TO_ISO)
    meta = {f["properties"]["ISO_CC"]: f["properties"]["s1_date"].replace("/", "-")
            for f in json.load(open(RAW / "Sen1Floods11_Metadata.geojson"))["features"]}
    pts["s1_date"] = pts.iso3.map(meta)
    return pts.drop_duplicates(["s1f11_event", "i", "j"])


def extract():
    import ee

    from src.data.earth_engine import init_ee
    from src.data.inventory import GFD_ID
    from src.preprocessing.feature_engineering import all_features

    init_ee()
    OUT.mkdir(parents=True, exist_ok=True)
    pts = candidate_points()
    proj = ee.Projection("EPSG:4326", [CELL, 0, -180, 0, -CELL, 90])
    gfd = ee.ImageCollection(GFD_ID)
    perm = (ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("seasonality").eq(12).unmask(0)
            .reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(proj).rename("perm_frac"))
    for (event, date), p in pts.groupby(["s1f11_event", "s1_date"]):
        out = OUT / f"{event}.parquet"
        if out.exists():
            continue
        d = ee.Date(date)
        pseudo = ee.Image(0).set("system:time_start", d.advance(-EVENT_DAYS, "day").millis(),
                                 "system:time_end", d.millis())
        region = ee.Geometry.MultiPoint(p[["lon", "lat"]].to_numpy().tolist()).bounds()
        hits = (gfd.filterBounds(region).filter(ee.Filter.lte("system:time_start", d.advance(15, "day").millis()))
                .filter(ee.Filter.gte("system:time_end", d.advance(-15, "day").millis())))
        overlap_ids = hits.aggregate_array("id").getInfo()
        gfd_lab = (hits.select("flooded").max().unmask(-1) if overlap_ids else ee.Image(-1)).rename("gfd_flooded")
        gfd_perm = (hits.select("jrc_perm_water").max().unmask(-1) if overlap_ids else ee.Image(-1)).rename("gfd_perm")
        stack = ee.Image.cat(all_features(pseudo, proj), perm, gfd_lab.reproject(proj), gfd_perm.reproject(proj))
        rows = []
        for k in range(0, len(p), 250):
            chunk = p.iloc[k:k + 250]
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([x, y]), {"pid": int(idx)})
                                       for idx, x, y in zip(chunk.index, chunk.lon, chunk.lat)])
            for attempt in range(4):  # transient EE errors (incl. an empty "Ok" exception) on large requests
                try:
                    res = stack.sampleRegions(fc, scale=250, projection=proj, tileScale=4).getInfo()["features"]
                    break
                except ee.EEException:
                    if attempt == 3:
                        raise
                    time.sleep(10 * (attempt + 1))
            rows += [f["properties"] for f in res]
        s = pd.DataFrame(rows).set_index("pid").join(p, how="inner")
        s["gfd_overlap_ids"] = ",".join(map(str, overlap_ids))
        s.to_parquet(out)
        print(event, len(p), "points ->", len(s), "with predictors; GFD overlaps", overlap_ids, flush=True)


def evaluate():
    from src.data.extraction import load_samples
    from src.evaluation.metrics import score
    from src.evaluation.run_cv import save_run
    from src.models.baselines import make_model

    s = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("*.parquet"))])
    # Flooded = mostly water that is not permanent water; dry = (almost) no water at all.
    s["label"] = np.where((s.candidate == 1) & (s.water_frac - s.perm_frac >= FLOODED_MIN), 1,
                          np.where((s.candidate == 0) & (s.perm_frac < 0.5), 0, -1))
    s = s[s.label >= 0].dropna(subset=ALL_FEATURES)

    gfd_ids = sorted({int(x) for ids in s.gfd_overlap_ids.unique() for x in ids.split(",") if x})
    events = pd.read_csv(REPO / "configs/study_events.csv")
    train = (load_samples(REPO / "data/processed/global_v1").merge(events, left_on="event_id", right_on="id")
             .dropna(subset=ALL_FEATURES))
    setups = {
        "GFD minus overlapping events": train[~train.event_id.isin(gfd_ids)],
        "GFD minus the 11 countries": train[~train.primary_iso3.isin(s.iso3.unique())],
    }
    rows = []
    for setup, tr in setups.items():
        for m in ["lr", "rf", "xgb"]:
            p = make_model(m, SEED).fit(tr[ALL_FEATURES].to_numpy(), tr["label"].to_numpy()).predict_proba(
                s[ALL_FEATURES].to_numpy())[:, 1]
            rows.append({"setup": setup, "model": m, "event": "all", **score(s.label.to_numpy(), p)})
            if m == "xgb":
                for ev, g in s.assign(prob=p).groupby("s1f11_event"):
                    if g.label.nunique() == 2:
                        rows.append({"setup": setup, "model": m, "event": ev, **score(g.label.to_numpy(), g.prob.to_numpy())})
    res = pd.DataFrame(rows)
    save_run("sen1floods11_check", {"seed": SEED, "event_days": EVENT_DAYS, "flooded_min": FLOODED_MIN,
                                    "dry_max": DRY_MAX, "per_class_per_chip": PER_CLASS_PER_CHIP,
                                    "n_points": len(s), "excluded_gfd_events": gfd_ids}, res)
    res.round(3).to_csv(REPO / "outputs/tables/s_sen1floods11_check.csv", index=False)
    print(res[res.event == "all"].round(3).to_string())
    print(res[res.event != "all"][["setup", "event", "roc_auc", "n"]].round(3).to_string())

    # Label agreement where a GFD event covers the same place within +-15 days of the Sentinel-1 date
    a = s[(s.gfd_flooded >= 0) & (s.gfd_perm != 1)]
    if len(a):
        from sklearn.metrics import cohen_kappa_score
        agree = pd.DataFrame([{"s1f11_event": ev, "n": len(g), "agreement": (g.label == g.gfd_flooded).mean(),
                               "kappa": cohen_kappa_score(g.label, g.gfd_flooded),
                               "gfd_flooded_given_s1f11_flooded": g.loc[g.label == 1, "gfd_flooded"].mean(),
                               "gfd_flooded_given_s1f11_dry": g.loc[g.label == 0, "gfd_flooded"].mean()}
                              for ev, g in [("all", a), *a.groupby("s1f11_event")]]).round(3)
        agree.to_csv(REPO / "outputs/tables/s_sen1floods11_gfd_agreement.csv", index=False)
        print(agree.to_string())
    print("class balance:", s.label.value_counts().to_dict(), "| points per event:", s.s1f11_event.value_counts().to_dict())


if __name__ == "__main__":
    extract() if sys.argv[1] == "extract" else evaluate()
