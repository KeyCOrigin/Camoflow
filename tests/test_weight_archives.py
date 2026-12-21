import hashlib
import json
import zipfile
from pathlib import Path


def test_all_published_archives_match_manifest():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "weights/weights_manifest.json").read_text())
    assert len(manifest["camo_flow_checkpoints"]) == 5
    for item in manifest["camo_flow_checkpoints"]:
        archive = root / "weights/archives" / item["archive"]
        assert archive.stat().st_size == item["archive_size_bytes"]
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == item["archive_sha256"]
        with zipfile.ZipFile(archive) as container:
            assert container.testzip() is None
            assert {"checkpoint_epoch10.pth", "config.json", "WEIGHTS.md"} <= set(container.namelist())
    assert manifest["not_available"][0]["detector"] == "FPNet"
