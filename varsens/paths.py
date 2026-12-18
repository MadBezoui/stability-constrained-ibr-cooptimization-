"""Locations of the input data.

Third-party datasets are not stored in this repository. ``data/fetch_data.py`` downloads the pinned versions to
``data/raw``; set the environment variable ``VARSENS_DATA`` to read them from another directory.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VARSENS_DATA", ROOT / "data" / "raw"))

PNNL_RAW = str(DATA / "pnnl39" / "IEEE39bus_original_Modified_v34.raw")
PNNL_DYD = str(DATA / "pnnl39" / "IEEE39_2.dyd")
