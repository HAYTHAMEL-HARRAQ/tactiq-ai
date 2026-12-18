"""Download the SoccerNet-trained pitch models ("No Bells, Just Whistles", GPL-2.0) into a folder
and check them by sha256. Used by the Docker build; run it by hand for a local install:

    python scripts/fetch_nbjw.py models/nbjw
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/mguti97/No-Bells-Just-Whistles/releases/download/v1.0.0"
FILES = {
    "SV_kp": "7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113",
    "SV_lines": "2751242917f8c0f858a396e0cfe4521be39fe07bf049590eb21714526acecac1",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(folder: str = "models/nbjw") -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        path = out / name
        if path.exists() and sha256(path) == want:
            print(name, "already there")
            continue
        urllib.request.urlretrieve(f"{BASE}/{name}", path)
        got = sha256(path)
        if got != want:
            path.unlink()
            raise SystemExit(f"{name}: sha256 {got} does not match {want}")
        print(name, "ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
