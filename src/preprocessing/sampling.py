"""Event selection for the pilot and the full study."""

import pandas as pd

# Pilot design: (continent, cause_group, how many). Covers all continents and the main flood mechanisms.
PILOT_DESIGN = [
    ("Asia", "monsoon", 1), ("Asia", "heavy/torrential rain", 1), ("Asia", "tropical cyclone", 1),
    ("Asia", "snowmelt/ice", 1),
    ("Africa", "heavy/torrential rain", 2), ("Africa", "tropical cyclone", 1),
    ("Europe", "heavy/torrential rain", 1), ("Europe", "snowmelt/ice", 1),
    ("North America", "heavy/torrential rain", 1), ("North America", "tropical cyclone", 1),
    ("South America", "heavy/torrential rain", 2),
    ("Oceania", "heavy/torrential rain", 1), ("Oceania", "tropical cyclone", 1),
]


def eligible_events(inventory: pd.DataFrame, counts: pd.DataFrame, min_flooded: int = 1000) -> pd.DataFrame:
    df = inventory.merge(counts[["id", "n_dry", "n_flooded"]], on="id")
    return df[(df["n_flooded"] >= min_flooded) & (df["n_dry"] >= min_flooded)]


def select_pilot(eligible: pd.DataFrame, seed: int = 42, min_flooded: int = 5000) -> pd.DataFrame:
    """Random pick per design cell, preferring single-country events, one event per country."""
    pool = eligible[eligible["n_flooded"] >= min_flooded].sample(frac=1, random_state=seed)
    pool = pool.sort_values("n_countries", kind="stable")  # single-country first, random within ties
    picked, used_countries = [], set()
    for continent, cause, n in PILOT_DESIGN:
        cell = pool[(pool["continent"] == continent) & (pool["cause_group"] == cause)]
        fresh = cell[~cell["primary_iso3"].isin(used_countries)]
        rows = fresh.drop_duplicates("primary_iso3").head(n)
        if len(rows) < n:  # cell has too few distinct unused countries: allow a repeat country
            rows = pd.concat([rows, cell[~cell["id"].isin(rows["id"])].head(n - len(rows))])
        for _, row in rows.iterrows():
            picked.append(row)
            used_countries.add(row["primary_iso3"])
    return pd.DataFrame(picked)
