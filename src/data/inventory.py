"""Global Flood Database (GFD v1) event inventory: fetch, tidy and summarise."""

import re

import country_converter as coco
import ee
import pandas as pd

GFD_ID = "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1"


def fetch_inventory(collection_id: str = GFD_ID) -> pd.DataFrame:
    """Pull every event's metadata properties into a DataFrame (one row per event)."""
    gfd = ee.ImageCollection(collection_id)

    def to_feature(img):
        props = img.toDictionary().set("system_index", img.get("system:index"))
        props = props.set("time_start", img.get("system:time_start"))
        return ee.Feature(None, props)

    features = gfd.map(to_feature).getInfo()["features"]
    df = pd.DataFrame([f["properties"] for f in features])
    if "time_start" in df:
        df["time_start"] = pd.to_datetime(df["time_start"], unit="ms", utc=True)
    return df


def flooded_native_scale(collection_id: str = GFD_ID) -> dict:
    """Return the nominal scale (m) and CRS of the `flooded` band of the first event."""
    proj = ee.ImageCollection(collection_id).first().select("flooded").projection()
    return {"nominal_scale_m": proj.nominalScale().getInfo(), "crs": proj.crs().getInfo()}


def _split_codes(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [c for c in re.split(r"[,;/\s]+", str(value).strip()) if c]


CAUSE_GROUPS = [  # first match wins; order matters for mixed causes
    ("dam/levee failure", r"dam|levy|levee"),
    ("tropical cyclone", r"tropical|cyclone|hurricane|typhoon|storm"),
    ("snowmelt/ice", r"snow|ice"),
    ("monsoon", r"mon+so+n|rainy season|seasonal"),
    ("heavy/torrential rain", r"rain|heay"),
]


def cause_group(cause: str) -> str:
    for group, pattern in CAUSE_GROUPS:
        if re.search(pattern, cause):
            return group
    return "other"


NOT_FOUND = "__not_found__"

# Misspelt or sub-national names in DFO's dfo_country field
DFO_COUNTRY_FIXES = {
    "Columbia": "Colombia",
    "Guatamala": "Guatemala",
    "Venezulea": "Venezuela",
    "Inda": "India",
    "Kazahkstan": "Kazakhstan",
    "Texas": "United States",
    "Tasmania": "Australia",
    "Serbia-Montenegro": "Serbia",
}


def tidy_inventory(df: pd.DataFrame) -> pd.DataFrame:
    """Add primary country, continent, year and a normalised cause column."""
    df = df.copy()
    # cc lists every affected country (ISO3); its first entry is NOT the main one
    df["country_codes"] = df["cc"].map(_split_codes)
    df["n_countries"] = df["country_codes"].str.len()

    # DFO's main country is the primary country; fall back to the first cc code
    cc = coco.CountryConverter()
    names = df["dfo_country"].fillna("").str.strip().replace(DFO_COUNTRY_FIXES).tolist()
    iso_from_name = cc.convert(names, to="ISO3", not_found=NOT_FOUND)
    df["primary_iso3"] = [
        iso if iso != NOT_FOUND else (codes[0] if codes else None)
        for iso, codes in zip(iso_from_name, df["country_codes"])
    ]
    codes = df["primary_iso3"].fillna("").tolist()
    df["primary_country"] = cc.convert(codes, src="ISO3", to="name_short", not_found=None)
    # continent_7 separates North and South America (needed for leave-one-continent-out)
    df["continent"] = cc.convert(codes, src="ISO3", to="continent_7", not_found=None)

    if "dfo_main_cause" in df:
        df["cause"] = df["dfo_main_cause"].astype(str).str.strip().str.lower()
        df["cause_group"] = df["cause"].map(cause_group)
    df["time_start"] = pd.to_datetime(df["time_start"], utc=True)
    df["year"] = df["time_start"].dt.year
    return df


def summarise(df: pd.DataFrame, top_n: int = 15) -> dict[str, pd.DataFrame]:
    """Summary tables for the M01 feasibility report."""
    exploded = df.explode("country_codes")
    tables = {
        "top_countries": df["primary_country"].value_counts().head(top_n).rename_axis("country").reset_index(name="events"),
        "events_per_country_any": exploded["country_codes"].value_counts().rename_axis("iso3").reset_index(name="events"),
        "continents": df["continent"].value_counts(dropna=False).rename_axis("continent").reset_index(name="events"),
    }
    if "cause" in df:
        tables["causes"] = df["cause"].value_counts(dropna=False).rename_axis("cause").reset_index(name="events")
        tables["cause_groups"] = df["cause_group"].value_counts().rename_axis("cause_group").reset_index(name="events")
    if "dfo_severity" in df:
        tables["severity"] = df["dfo_severity"].value_counts(dropna=False).sort_index().rename_axis("severity").reset_index(name="events")
    if "year" in df:
        tables["years"] = df["year"].value_counts().sort_index().rename_axis("year").reset_index(name="events")
    return tables


def headline_numbers(df: pd.DataFrame) -> dict:
    return {
        "total_events": len(df),
        "unique_primary_countries": df["primary_iso3"].nunique(),
        "unique_countries_any": df.explode("country_codes")["country_codes"].nunique(),
        "missing_event_ids": int(df["id"].isna().sum()) if "id" in df else None,
        "unmapped_continent": int(df["continent"].isna().sum()),
    }
