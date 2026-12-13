"""Earth Engine initialisation helpers."""

import os
from pathlib import Path

import ee
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def get_project_id() -> str:
    load_dotenv(REPO_ROOT / ".env")
    project_id = os.getenv("EE_PROJECT_ID")
    if not project_id or project_id == "your-gcp-project-id":
        raise RuntimeError(
            "EE_PROJECT_ID is not set. Copy .env.example to .env and add your "
            "Google Cloud project ID."
        )
    return project_id


def init_ee(project_id: str | None = None) -> str:
    """Initialise Earth Engine, authenticating interactively if no token exists."""
    project_id = project_id or get_project_id()
    if not Path(ee.oauth.get_credentials_path()).exists():
        ee.Authenticate()
    ee.Initialize(project=project_id)
    return project_id
