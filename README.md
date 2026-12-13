# Global Flood Transferability GeoAI

Does an ML flood extent model trained on events from several regions still work in
geographically unseen regions? Are its uncertainty estimates calibrated there, and why does
it succeed or fail? Target: MDPI *Geographies*. See `CLAUDE.md` for the full brief.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
earthengine authenticate            # once
cp .env.example .env                # then set EE_PROJECT_ID
```

Select the **Python (flood-geoai)** kernel in the notebooks.

## Milestone 01 workflow
1. `notebooks/01_earth_engine_setup.ipynb`: check EE access
2. `notebooks/02_global_flood_inventory.ipynb`: inventory and summary tables (`outputs/tables/m01_*`)
3. `notebooks/03_dataset_feasibility.ipynb`: pilot sample extraction (to do)
4. `notebooks/04_baseline_experiment.ipynb`: LR + RF, random split vs GroupKFold (to do)

## Data licence
Global Flood Database v1 is CC BY-NC 4.0 (Tellman et al., 2021, *Nature*). Raw data is not
redistributed in this repository.
