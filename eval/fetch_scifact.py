"""Download BEIR SciFact with checksum verification and constrained extraction."""

import argparse
import hashlib
from pathlib import Path
import urllib.request
import zipfile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MD5 = "5f7d1de60b170fc8027bb7898e2efca1"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    a.destination.mkdir(parents=True, exist_ok=True)
    archive = a.destination / "scifact.zip"
    with urllib.request.urlopen(URL, timeout=90) as response:
        content = response.read(20_000_001)
    if len(content) > 20_000_000 or hashlib.md5(content).hexdigest() != MD5:
        raise ValueError("dataset checksum/size mismatch")
    archive.write_bytes(content)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target = (a.destination / entry.filename).resolve()
            if (
                not target.is_relative_to(a.destination.resolve())
                or entry.file_size > 50_000_000
            ):
                raise ValueError("unsafe archive member")
        z.extractall(a.destination)
    print(a.destination / "scifact")


if __name__ == "__main__":
    main()
