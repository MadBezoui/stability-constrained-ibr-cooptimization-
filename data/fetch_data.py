#!/usr/bin/env python3
"""Download the third-party datasets used by the experiments and verify their SHA-256 checksums.

The datasets are not redistributed with this repository (size, and several of them declare no license). Each one is
downloaded from its original host at the version pinned in ``checksums.json`` to ``data/raw`` (or to the directory given
by ``--dest`` or the environment variable ``VARSENS_DATA``).

usage:
    python data/fetch_data.py                  # pnnl39, rtsgmlc, opsd (needed by all experiments except E6)
    python data/fetch_data.py pmu_lbnl         # LBNL PMU event library (E6 only, 17 MB)
    python data/fetch_data.py --check          # verify the files already present, download nothing

Set VARSENS_PMU_ZIP_URL to a mirror or a local copy (file:// URL) of the repository archive at the pinned commit.

Python standard library only.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "checksums.json").read_text())
DEFAULT = ["pnnl39", "rtsgmlc", "opsd"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_url(repository, commit, path):
    owner_repo = repository.replace("https://github.com/", "")
    return f"https://raw.githubusercontent.com/{owner_repo}/{commit}/{urllib.parse.quote(path)}"


def download(url, dest, expected_bytes=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "varsens-fetch-data"})
    done = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if sys.stderr.isatty() and expected_bytes and expected_bytes > 5 << 20:
                print(f"\r  {done / 1e6:7.1f} / {expected_bytes / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)
    if sys.stderr.isatty() and expected_bytes and expected_bytes > 5 << 20:
        print(file=sys.stderr)
    tmp.replace(dest)


def fetch_files(name, spec, dest, check_only):
    ok = True
    for rel, info in spec["files"].items():
        path = dest / rel
        if path.exists() and sha256_file(path) == info["sha256"]:
            print(f"  ok       {rel}")
            continue
        if check_only:
            print(f"  MISSING or CHANGED  {rel}")
            ok = False
            continue
        if "path_in_repository" in info:
            url = raw_url(spec["repository"], spec["commit"], info["path_in_repository"])
        else:
            url = spec["url"]
        print(f"  fetching {rel}  <-  {url}")
        download(url, path, info.get("bytes"))
        got = sha256_file(path)
        if got != info["sha256"]:
            path.unlink()
            print(f"  CHECKSUM MISMATCH for {rel}: expected {info['sha256']}, got {got}", file=sys.stderr)
            ok = False
        else:
            print(f"  ok       {rel}")
    return ok


def tree_digest(root, subdir):
    items = []
    for p in sorted((root / subdir).rglob("*")):
        if p.is_file():
            items.append((p.relative_to(root).as_posix(), sha256_file(p)))
    items.sort()
    return hashlib.sha256("".join(f"{r}\t{h}\n" for r, h in items).encode()).hexdigest(), len(items)


def fetch_pmu(spec, dest, check_only):
    tree = spec["tree"]
    root = dest / "pmu_lbnl"
    if (root / "Event_Library").exists():
        digest, n = tree_digest(root, "Event_Library")
        if digest == tree["tree_sha256"] and n == tree["n_files"]:
            print(f"  ok       pmu_lbnl/Event_Library ({n} files)")
            return True
    if check_only:
        print("  MISSING or CHANGED  pmu_lbnl/Event_Library")
        return False
    url = os.environ.get("VARSENS_PMU_ZIP_URL") or f"https://codeload.github.com/LBNL-ETA/pmu_event_library/zip/{spec['commit']}"
    print(f"  fetching pmu_lbnl  <-  {url}")
    buf = io.BytesIO()
    req = urllib.request.Request(url, headers={"User-Agent": "varsens-fetch-data"})
    with urllib.request.urlopen(req, timeout=300) as r:
        buf.write(r.read())
    with zipfile.ZipFile(buf) as z:
        for member in z.namelist():
            parts = member.split("/", 1)
            if len(parts) < 2 or member.endswith("/"):
                continue
            rel = parts[1]
            if rel.startswith("Event_Library/") or rel == "license.txt":
                target = (root / rel).resolve()
                if root.resolve() not in target.parents:      # never write outside the destination
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))
    digest, n = tree_digest(root, "Event_Library")
    lic = sha256_file(root / "license.txt")
    if digest != tree["tree_sha256"] or n != tree["n_files"] or lic != spec["license_file_sha256"]:
        print(f"  CHECKSUM MISMATCH for pmu_lbnl (tree {digest}, {n} files)", file=sys.stderr)
        return False
    print(f"  ok       pmu_lbnl/Event_Library ({n} files)")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="any of: " + ", ".join(MANIFEST) + " (default: " + " ".join(DEFAULT) + ")")
    ap.add_argument("--dest", default=os.environ.get("VARSENS_DATA", str(HERE / "raw")))
    ap.add_argument("--check", action="store_true", help="only verify the files already present")
    args = ap.parse_args()
    dest = Path(args.dest)
    names = args.datasets or DEFAULT
    unknown = [n for n in names if n not in MANIFEST]
    if unknown:
        ap.error(f"unknown dataset(s): {unknown}")
    all_ok = True
    for name in names:
        spec = MANIFEST[name]
        print(f"{name}: {spec['description']}")
        ok = fetch_pmu(spec, dest, args.check) if name == "pmu_lbnl" else fetch_files(name, spec, dest, args.check)
        all_ok &= ok
    print("all files verified" if all_ok else "SOME FILES FAILED VERIFICATION")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
