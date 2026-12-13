"""M01 stop-condition checks on an extracted sample table."""

import pandas as pd


def stop_checks(samples: pd.DataFrame, features: list[str], meta: pd.DataFrame,
                min_per_class: int = 100, max_nan_frac: float = 0.05, max_region_share: float = 0.5) -> pd.DataFrame:
    """One row per CLAUDE.md stop condition with the observed value and pass/fail."""
    per_event = samples.groupby("event_id")["label"].value_counts().unstack(fill_value=0)
    small = (per_event.min(axis=1) < min_per_class).mean()
    nan_frac = samples[features].isna().mean()
    region = samples.merge(meta[["id", "continent"]], left_on="event_id", right_on="id")["continent"]
    checks = [
        ("both classes present", samples["label"].nunique(), samples["label"].nunique() == 2),
        (f"share of events with < {min_per_class} samples in a class", round(small, 3), small < 0.5),
        ("worst feature NaN fraction", f"{nan_frac.max():.3f} ({nan_frac.idxmax()})", nan_frac.max() <= max_nan_frac),
        ("largest continent share of samples", round(region.value_counts(normalize=True).max(), 3),
         region.value_counts(normalize=True).max() <= max_region_share),
        ("missing event ids", int(samples["event_id"].isna().sum()), samples["event_id"].notna().all()),
    ]
    return pd.DataFrame(checks, columns=["check", "value", "pass"])
