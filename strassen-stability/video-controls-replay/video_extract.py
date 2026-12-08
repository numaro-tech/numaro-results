"""Download the pinned OpenCV sample temporarily and extract small paired patch fixtures."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

COMMIT = "71d3237a093b60a27601c20e9ee6c3e52154e8b1"
URL = f"https://raw.githubusercontent.com/opencv/opencv/{COMMIT}/samples/data/vtest.avi"
SOURCE_SHA256 = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"


def extract(output):
    source = subprocess.check_output(["curl", "-fsSL", "--max-time", "20",
                                      "--max-filesize", str(16 * 1024**2), URL], timeout=25)
    digest = hashlib.sha256(source).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Unexpected source video SHA-256 {digest}")
    frames = 13 + 7 * np.arange(36)
    seed = 624019
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "vtest.avi"
        path.write_bytes(source)
        video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if not video.isOpened():
            raise RuntimeError("Could not open the pinned sample")
        cv2.setNumThreads(1)
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        bounds = np.column_stack([rng.integers(0, height - 14, len(frames)),
                                  rng.integers(0, width - 14, len(frames))])
        needed = {int(old) + offset: (i, offset)
                  for i, old in enumerate(frames) for offset in (0, 1)}
        pixels = np.empty((len(frames), 2, 27, 13), dtype=np.uint8)
        for index in range(int(frames[-1]) + 2):
            if index not in needed:
                if not video.grab():
                    raise RuntimeError(f"Could not advance to frame {index}")
                continue
            ok, frame = video.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {index}")
            i, offset = needed[index]
            y, x = bounds[i]
            for j in range(13):
                dy, dx = 4 * (j // 4), 4 * (j % 4)
                pixels[i, offset, :, j] = frame[y+dy:y+dy+3, x+dx:x+dx+3].ravel()
        video.release()
    np.savez_compressed(output, pixels=pixels, frames=frames, bounds=bounds,
                        source_sha256=digest, decoder=cv2.__version__, seed=seed)
    print(digest, hashlib.sha256(pixels.tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    extract(parser.parse_args().output)
