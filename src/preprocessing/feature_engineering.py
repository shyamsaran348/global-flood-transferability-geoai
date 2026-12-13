"""Multi-source predictor stack for one GFD event, on the event's 250 m grid (Milestone 02).

Feature groups (used for ablations in M05):
  terrain    elevation, slope                       Copernicus GLO-30 (2024_1), 30 m -> 250 m mean
  hydro      hand, log_upa, twi, dist_river         MERIT Hydro v1.0.1, ~90 m -> 250 m mean
  meteo      precip_event, precip_7d, precip_30d,   ERA5-Land daily (global; CHIRPS stops at 50 deg)
             sm_antecedent, snowmelt_30d
  landcover  lc_* one-hot (grouped IGBP)            MODIS MCD12Q1, year before the event (temporally matched)

Population is deliberately absent: it is only used in the separate exposure analysis.
"""

import ee

from src.data.extraction import terrain_features

MERIT_ID = "MERIT/Hydro/v1_0_1"
ERA5_ID = "ECMWF/ERA5_LAND/DAILY_AGGR"
LC_ID = "MODIS/061/MCD12Q1"

RIVER_UPA_KM2 = 100  # upstream area defining a "river" pixel for distance-to-river
DIST_MAX_PIXELS = 256  # fastDistanceTransform search radius (~23 km at 90 m); beyond this is capped

# IGBP LC_Type1 classes -> coarse groups (water=17 is masked out with permanent water anyway)
LC_GROUPS = {
    "lc_forest": [1, 2, 3, 4, 5],
    "lc_shrub_grass": [6, 7, 8, 9, 10],
    "lc_wetland": [11],
    "lc_cropland": [12, 14],
    "lc_urban": [13],
    "lc_barren_snow": [15, 16],
}

FEATURE_GROUPS = {
    "terrain": ["elevation", "slope"],
    "hydro": ["hand", "log_upa", "twi", "dist_river"],
    "meteo": ["precip_event", "precip_7d", "precip_30d", "sm_antecedent", "snowmelt_30d"],
    "landcover": list(LC_GROUPS),
}
ALL_FEATURES = [f for fs in FEATURE_GROUPS.values() for f in fs]


def hydro_features(target_proj: ee.Projection) -> ee.Image:
    merit = ee.Image(MERIT_ID)
    merit_proj = merit.select("elv").projection()
    upa = merit.select("upa")  # km2
    slope_rad = ee.Terrain.slope(merit.select("elv")).multiply(3.14159265 / 180).max(0.001)
    cell_m = merit_proj.nominalScale()
    # TWI = ln(a / tan(beta)), a = specific catchment area (m2 per m contour width)
    twi = upa.multiply(1e6).divide(cell_m).divide(slope_rad.tan()).log().rename("twi")
    rivers = upa.gte(RIVER_UPA_KM2)
    dist = (rivers.fastDistanceTransform(DIST_MAX_PIXELS).sqrt().multiply(cell_m)
            .reproject(merit_proj).rename("dist_river"))
    stack = ee.Image.cat(merit.select("hnd").rename("hand"), upa.log10().rename("log_upa"), twi, dist)
    return stack.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(target_proj)


def meteo_features(event: ee.Image, target_proj: ee.Projection) -> ee.Image:
    start = ee.Date(event.get("system:time_start"))
    end = ee.Date(event.get("system:time_end"))
    era5 = ee.ImageCollection(ERA5_ID)

    def window(band, d0, d1, reducer):
        return getattr(era5.filterDate(d0, d1).select(band), reducer)()

    m_to_mm = 1000
    return ee.Image.cat(
        window("total_precipitation_sum", start, end.advance(1, "day"), "sum").multiply(m_to_mm).rename("precip_event"),
        window("total_precipitation_sum", start.advance(-7, "day"), start, "sum").multiply(m_to_mm).rename("precip_7d"),
        window("total_precipitation_sum", start.advance(-30, "day"), start, "sum").multiply(m_to_mm).rename("precip_30d"),
        window("volumetric_soil_water_layer_1", start.advance(-3, "day"), start, "mean").rename("sm_antecedent"),
        window("snowmelt_sum", start.advance(-30, "day"), start, "sum").multiply(m_to_mm).rename("snowmelt_30d"),
    ).resample("bilinear").reproject(target_proj)


def landcover_features(event: ee.Image, target_proj: ee.Projection) -> ee.Image:
    """Grouped IGBP classes from the MCD12Q1 year before the event (2001 is the earliest)."""
    year = ee.Date(event.get("system:time_start")).get("year").subtract(1).max(2001).min(2024)
    lc = ee.Image(ee.ImageCollection(LC_ID).filter(ee.Filter.calendarRange(year, year, "year")).first()).select("LC_Type1")
    bands = [lc.remap(classes, [1] * len(classes), 0).rename(name) for name, classes in LC_GROUPS.items()]
    # mean of 0/1 flags onto the 250 m grid = fraction of the cell in each class
    return ee.Image.cat(bands).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(target_proj)


def all_features(event: ee.Image, target_proj: ee.Projection) -> ee.Image:
    return ee.Image.cat(
        terrain_features(target_proj),
        hydro_features(target_proj),
        meteo_features(event, target_proj),
        landcover_features(event, target_proj),
    )
