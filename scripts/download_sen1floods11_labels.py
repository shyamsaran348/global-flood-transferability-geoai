"""Download the Sen1Floods11 v1.1 hand labels (446 small GeoTIFFs) and metadata from the public GCS bucket."""

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/raw/sen1floods11"
API = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
PREFIX = "v1.1/data/flood_events/HandLabeled/LabelHand/"


def list_names():
    names, token = [], None
    while True:
        q = {"prefix": PREFIX, "maxResults": 1000, **({"pageToken": token} if token else {})}
        page = json.load(urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(q)}", timeout=60))
        names += [i["name"] for i in page.get("items", [])]
        token = page.get("nextPageToken")
        if not token:
            return names


def fetch(name):
    dest = OUT / "LabelHand" / Path(name).name
    for attempt in range(5):  # the bucket drops connections occasionally on slow links
        if dest.exists():
            return
        try:
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(f"https://storage.googleapis.com/sen1floods11/{name}", tmp)
            tmp.rename(dest)
        except OSError:
            time.sleep(2 * (attempt + 1))


(OUT / "LabelHand").mkdir(parents=True, exist_ok=True)
names = [n for n in list_names() if n.endswith(".tif")]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, names))
print(len(names), "labels listed,", len(list((OUT / "LabelHand").glob("*.tif"))), "on disk")
