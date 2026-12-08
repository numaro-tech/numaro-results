"""Restore frozen OpenCV patch records from their text representation."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "video-fixture": "21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6",
    "video_match-fixture": "e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3",
}
SOURCE = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"

for name, digest in DIGESTS.items():
    record = json.loads((HERE / (name + ".json")).read_text())
    payload = bytes.fromhex(record["pixels_hex"])
    assert hashlib.sha256(payload).hexdigest() == record["pixels_sha256"] == digest
    assert record["source_sha256"] == SOURCE
    pixels = np.frombuffer(payload, dtype=np.uint8).reshape(record["shape"])
    np.savez_compressed(HERE / (name + ".npz"), pixels=pixels,
                        **{k: record[k] for k in ("frames", "bounds", "source_sha256", "decoder", "seed")})
    print(f"{name} {digest}")
