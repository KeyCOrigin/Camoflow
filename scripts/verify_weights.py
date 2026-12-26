"""Verify downloaded CamoFlow archives without loading model objects."""

import argparse
import json
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(data, record, label):
    if (
        len(data) != record["bytes"]
        or hashlib.sha256(data).hexdigest() != record["sha256"]
    ):
        raise ValueError(f"Size or SHA-256 mismatch for {label}")


def main():
    models = json.loads(
        (ROOT / "weights/weights_manifest.json").read_text(encoding="utf8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "weights")
    parser.add_argument("--detector", choices=models)
    args = parser.parse_args()
    for name in ([args.detector] if args.detector else models):
        entry = models[name]
        path = args.directory / entry["archive"]
        verify(path.read_bytes(), entry, path)
        with zipfile.ZipFile(path) as archive:
            for item in entry["checkpoints"]:
                verify(archive.read(item["file"]), item, item["file"])
        print(name, len(entry["checkpoints"]), "checkpoints verified")


if __name__ == "__main__":
    main()
