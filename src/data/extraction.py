"""Per-event label/predictor stacks and stratified sampling on Earth Engine."""

import ee
import pandas as pd

from src.data.inventory import GFD_ID

DEM_ID = "COPERNICUS/DEM/GLO30_2024_1"  # GLO30 (v1) is deprecated
GFD_SCALE = 250  # flooded band nominal scale (m), measured in notebook 02


def event_image(event_id: int) -> ee.Image:
    return ee.Image(ee.ImageCollection(GFD_ID).filter(ee.Filter.eq("id", event_id)).first())


def label_image(event: ee.Image, min_clear_frac: float = 0.5) -> ee.Image:
    """`flooded` as 0/1, masked where permanent water or too few cloud-free views.

    Note: `clear_perc` is stored as a fraction (0-1), not a percentage.
    """
    valid = event.select("jrc_perm_water").neq(1).And(event.select("clear_perc").gte(min_clear_frac))
    return event.select("flooded").rename("label").toInt().updateMask(valid)


def terrain_features(target_proj: ee.Projection) -> ee.Image:
    """Elevation and slope at 30 m, aggregated by mean onto the 250 m GFD grid.

    Computing slope at 30 m first avoids the flattening you get from deriving slope
    on a coarse pyramid level. GLO-30 is a surface model (buildings/trees included).
    """
    dem = (ee.ImageCollection(DEM_ID).select("DEM").mosaic()
           .setDefaultProjection("EPSG:4326", None, 30).rename("elevation"))
    slope = ee.Terrain.slope(dem).rename("slope")
    return (dem.addBands(slope)
            .reduceResolution(ee.Reducer.mean(), maxPixels=1024)
            .reproject(target_proj))


def class_counts(event_id: int, min_clear_frac: float = 0.5) -> dict:
    """Number of valid flooded / non-flooded 250 m pixels inside the event footprint."""
    event = event_image(event_id)
    label = label_image(event, min_clear_frac)
    hist = label.reduceRegion(ee.Reducer.frequencyHistogram(), event.geometry(),
                              scale=GFD_SCALE, maxPixels=1e10, tileScale=4).get("label")
    counts = ee.Dictionary(hist).getInfo() or {}
    return {"n_dry": int(counts.get("0", 0)), "n_flooded": int(counts.get("1", 0))}


def sample_event(event_id: int, features_fn, n_per_class: int = 300, seed: int = 42,
                 min_clear_frac: float = 0.5, tile_scale: int = 4) -> pd.DataFrame:
    """Stratified 0/1 sample of one event with predictors from `features_fn(event, proj)`."""
    event = event_image(event_id)
    label = label_image(event, min_clear_frac)
    proj = event.select("flooded").projection()
    # Two stages: pick points from the cheap label band, then evaluate the (expensive)
    # predictors only at those points. Sampling the full stack timed out on large footprints.
    points = label.stratifiedSample(
        numPoints=n_per_class, classBand="label", region=event.geometry(),
        scale=GFD_SCALE, seed=seed, geometries=True, tileScale=tile_scale,
    )
    fc = features_fn(event, proj).sampleRegions(points, scale=GFD_SCALE, projection=proj,
                                                tileScale=tile_scale, geometries=True)
    rows = []
    for f in fc.getInfo()["features"]:
        props = f["properties"]
        props["lon"], props["lat"] = f["geometry"]["coordinates"]
        rows.append(props)
    df = pd.DataFrame(rows)
    df["event_id"] = event_id
    return df


def terrain_only(event: ee.Image, proj: ee.Projection) -> ee.Image:
    return terrain_features(proj)


def class_counts_many(event_ids, cache_csv, workers: int = 8, min_clear_frac: float = 0.5) -> pd.DataFrame:
    """class_counts for many events in parallel, appending each result to `cache_csv`."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from pathlib import Path

    cache_csv = Path(cache_csv)
    done = pd.read_csv(cache_csv) if cache_csv.exists() else pd.DataFrame(columns=["id"])
    todo = [int(i) for i in event_ids if int(i) not in set(done["id"])]

    def run(eid):
        try:
            return {"id": eid, **class_counts(eid, min_clear_frac), "error": ""}
        except ee.EEException as e:
            return {"id": eid, "n_dry": None, "n_flooded": None, "error": str(e)[:200]}

    with ThreadPoolExecutor(workers) as pool:
        for fut in as_completed(pool.submit(run, eid) for eid in todo):
            row = pd.DataFrame([fut.result()])
            row.to_csv(cache_csv, mode="a", header=not cache_csv.exists(), index=False)
    return pd.read_csv(cache_csv)


def extract_events(event_ids, features_fn, out_dir, n_per_class: int = 300, seed: int = 42,
                   min_clear_frac: float = 0.5, workers: int = 8) -> pd.DataFrame:
    """Sample many events in parallel; one parquet per event in `out_dir` so reruns resume.

    Retries a failed event once with a larger tileScale (memory errors on huge footprints).
    Failures are logged to `out_dir/failures.csv`.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [int(e) for e in event_ids if not (out_dir / f"event_{int(e)}.parquet").exists()]

    def run(eid):
        for tile_scale in (4, 16):
            try:
                df = sample_event(eid, features_fn, n_per_class, seed, min_clear_frac, tile_scale)
                tmp = out_dir / f".event_{eid}.parquet.tmp"  # atomic: readers never see partial files
                df.to_parquet(tmp, index=False)
                tmp.rename(out_dir / f"event_{eid}.parquet")
                return eid, ""
            except Exception as e:  # EE memory/timeouts surface as several exception types
                err = str(e)[:300]
                time.sleep(5)
        return eid, err

    with ThreadPoolExecutor(workers) as pool:
        for fut in as_completed(pool.submit(run, eid) for eid in todo):
            eid, err = fut.result()
            if err:
                pd.DataFrame([{"id": eid, "error": err}]).to_csv(
                    out_dir / "failures.csv", mode="a", header=not (out_dir / "failures.csv").exists(), index=False)
    return load_samples(out_dir)


def load_samples(out_dir) -> pd.DataFrame:
    from pathlib import Path
    files = sorted(Path(out_dir).glob("event_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()
