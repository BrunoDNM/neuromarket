"""Download the pinned Mendeley v2 behavioral files and verify publisher hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/mendeley-v2.json"
SOURCE = "https://data.mendeley.com/public-files/datasets/2pw2m39yct/files/"


def download(root, name, entry):
    if name != "dataset-description.txt" and not re.fullmatch(r"s-\d{2}/IGT\.csv", name):
        raise ValueError(f"Unexpected manifest path {name}")
    url = entry["url"]
    expected = entry["sha256"]
    if not url.startswith(SOURCE):
        raise ValueError(f"Unexpected source {url}")
    path = root / name
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Existing raw file failed SHA-256 validation: {path}")
        return
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "curl/8.0"}), timeout=30) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Downloaded file failed SHA-256 validation: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as scratch:
        scratch.write(data)
        temporary = Path(scratch.name)
    try:
        # A concurrent download can win the race without overwriting the raw file.
        try:
            path.hardlink_to(temporary)
        except FileExistsError:
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Existing raw file failed SHA-256 validation: {path}")
    finally:
        temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    files = json.loads(MANIFEST.read_text())["files"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(download, args.output, name, entry) for name, entry in files.items()]
        for job in jobs:
            job.result()
    print(f"Verified {len(files)} files in {args.output}")


if __name__ == "__main__":
    main()
