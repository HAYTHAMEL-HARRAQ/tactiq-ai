"""Download the stock YOLO11s detector (Ultralytics, AGPL-3.0) that finds the people in a
broadcast for the hybrid detector, and check it by sha256. Used by the Docker build; run it by
hand for a local install:

    python scripts/fetch_yolo.py models
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt"
SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"


def main(folder: str = "models") -> None:
    out = Path(folder) / "yolo11s.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or hashlib.sha256(out.read_bytes()).hexdigest() != SHA256:
        urllib.request.urlretrieve(URL, out)
    got = hashlib.sha256(out.read_bytes()).hexdigest()
    if got != SHA256:
        out.unlink()
        raise SystemExit(f"yolo11s.pt: sha256 {got} is not the expected {SHA256}")
    print("yolo11s.pt ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
