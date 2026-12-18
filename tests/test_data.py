"""Data provenance (manifest, fetch script) and, when the raw data are present, the PSS/E reader."""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FETCH = ROOT / "data" / "fetch_data.py"
MANIFEST = json.loads((ROOT / "data" / "checksums.json").read_text())
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _load_fetch():
    spec = importlib.util.spec_from_file_location("fetch_data", FETCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_is_complete_and_pinned():
    assert set(MANIFEST) == {"pnnl39", "rtsgmlc", "opsd", "pmu_lbnl"}
    for name, spec in MANIFEST.items():
        assert spec["description"] and spec["accessed"] and "license" in spec, name
        if "commit" in spec:
            assert HEX40.match(spec["commit"]), f"{name}: dataset must be pinned to a commit"
        for rel, info in spec.get("files", {}).items():
            assert HEX64.match(info["sha256"]), (name, rel)
            assert info["bytes"] > 0
    assert HEX64.match(MANIFEST["pmu_lbnl"]["tree"]["tree_sha256"])
    assert HEX64.match(MANIFEST["pmu_lbnl"]["license_file_sha256"])
    assert MANIFEST["opsd"]["doi"].startswith("10.25832/")


def test_urls_and_digests():
    f = _load_fetch()
    url = f.raw_url("https://github.com/o/r", "a" * 40, "dir with space/file.raw")
    assert url == "https://raw.githubusercontent.com/o/r/" + "a" * 40 + "/dir%20with%20space/file.raw"


def test_tree_digest_is_independent_of_creation_order(tmp_path):
    f = _load_fetch()
    files = {"Event_Library/a.csv": b"1,2\n", "Event_Library/sub/b.csv": b"3,4\n", "Event_Library/c.txt": b"x"}
    digests = []
    for order in (list(files), list(files)[::-1]):
        root = tmp_path / ("r" + str(len(digests)))
        for rel in order:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(files[rel])
        digests.append(f.tree_digest(root, "Event_Library"))
    assert digests[0] == digests[1] and digests[0][1] == 3
    # the digest changes with the content
    (tmp_path / "r0" / "Event_Library" / "c.txt").write_bytes(b"y")
    assert f.tree_digest(tmp_path / "r0", "Event_Library")[0] != digests[0][0]


def test_check_mode_reports_missing_files(tmp_path):
    r = subprocess.run([sys.executable, str(FETCH), "--check", "--dest", str(tmp_path), "pnnl39"],
                       capture_output=True, text=True)
    assert r.returncode == 1
    assert "MISSING or CHANGED" in r.stdout
    assert not any(tmp_path.iterdir())                       # --check never downloads


def test_check_mode_accepts_matching_files(tmp_path):
    f = _load_fetch()
    body = b"synthetic"
    spec = {"files": {"x/y.txt": {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}}}
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "y.txt").write_bytes(body)
    assert f.fetch_files("synthetic", spec, tmp_path, check_only=True)
    (tmp_path / "x" / "y.txt").write_bytes(b"tampered")
    assert not f.fetch_files("synthetic", spec, tmp_path, check_only=True)


def test_unknown_dataset_is_rejected():
    r = subprocess.run([sys.executable, str(FETCH), "--check", "nope"], capture_output=True, text=True)
    assert r.returncode == 2 and "unknown dataset" in r.stderr


# --------------------------------------------------------------------------- needs data/raw (see data/README.md)
def _pnnl_available():
    from varsens.paths import PNNL_DYD, PNNL_RAW
    return Path(PNNL_RAW).exists() and Path(PNNL_DYD).exists()


needs_pnnl = pytest.mark.skipif(not _pnnl_available(), reason="PNNL IEEE-39 files not downloaded (python data/fetch_data.py)")


@needs_pnnl
def test_pnnl_files_match_the_manifest():
    from varsens.paths import DATA
    f = _load_fetch()
    for rel, info in MANIFEST["pnnl39"]["files"].items():
        assert f.sha256_file(DATA / rel) == info["sha256"]


@needs_pnnl
def test_psse_reader_and_power_flow():
    from varsens.models.psse_raw import power_flow, read_dyd, read_raw, ybus
    from varsens.paths import PNNL_DYD, PNNL_RAW
    net = read_raw(PNNL_RAW)
    assert net["sbase"] == 100.0
    assert (len(net["buses"]), len(net["loads"]), len(net["gens"]), len(net["branches"])) == (39, 19, 10, 46)
    assert sum(l["P"] for l in net["loads"]) == pytest.approx(60.975, abs=1e-6)       # per unit on 100 MVA
    gen, gov = read_dyd(PNNL_DYD)
    assert len(gen) == 10 and len(gov) == 10
    Y, idx = ybus(net)
    assert Y.shape == (39, 39) and np.allclose(Y, Y.T)
    V, S, idx, it = power_flow(net)
    assert it <= 10
    assert 0.95 < np.abs(V).min() and np.abs(V).max() < 1.10
    # the converged voltages reproduce the scheduled active-power injections at every non-slack bus
    Sinj = V * np.conj(Y @ V)
    Pspec = np.zeros(39)
    for g in net["gens"]:
        if g["stat"] == 1:
            Pspec[idx[g["bus"]]] += g["P"]
    for l in net["loads"]:
        Pspec[idx[l["bus"]]] -= l["P"]
    slack = [i for i, b in enumerate(net["buses"]) if b["ide"] == 3]
    assert len(slack) == 1
    err = np.abs(Sinj.real - Pspec)
    err[slack] = 0.0
    assert err.max() < 1e-9
