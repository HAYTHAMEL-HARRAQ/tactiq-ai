"""Send the FBref collector's files to a TACTIQ AI server.

    python -m tactiq.stats.upload data/fbref/processed --url http://144.91.92.37:8100

Takes every .csv under the folder (or the files you name) and posts them to /api/stats/import.
Only the files leave your machine; the server never contacts FBref.
"""

from __future__ import annotations

import argparse
import json
import uuid
import urllib.request
from pathlib import Path


def collect(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        out += sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    return out


def body(files: list[Path]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for f in files:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{f.name}"\r\n'
            "Content-Type: text/csv\r\n\r\n".encode() + f.read_bytes() + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="the processed folder, or CSV files")
    ap.add_argument("--url", default="http://localhost:8100", help="the TACTIQ AI server")
    a = ap.parse_args(argv)
    files = collect(a.paths)
    if not files:
        raise SystemExit("no .csv files found")
    total = 0
    # one request per 40 files keeps each upload small
    for i in range(0, len(files), 40):
        data, ctype = body(files[i : i + 40])
        req = urllib.request.Request(a.url.rstrip("/") + "/api/stats/import", data=data, headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=300) as r:
            res = json.load(r)
        for s in res["saved"]:
            print(f"saved {s['file']} ({s['rows']} rows)")
            total += 1
        for e in res["errors"]:
            print(f"skipped {e}")
    print(f"{total} tables imported")


if __name__ == "__main__":
    main()
