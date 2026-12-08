"""Extract the independently positioned holdout video patches."""
from pathlib import Path
import hashlib
import subprocess
import tempfile

import cv2
import numpy as np

from video_extract import SOURCE_SHA256, URL

HERE = Path(__file__).resolve().parent


def main():
    source = subprocess.check_output(["curl", "-fsSL", "--max-time", "20",
                                      "--max-filesize", str(16 * 1024**2), URL], timeout=25)
    digest = hashlib.sha256(source).hexdigest()
    assert digest == SOURCE_SHA256
    frames = 16 + 7 * np.arange(36)
    seed = 4137151
    rng = np.random.default_rng(seed)
    needed = {int(old) + offset: (i, offset)
              for i, old in enumerate(frames) for offset in (0, 1)}
    pixels = np.empty((len(frames), 2, 27, 13), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "vtest.avi"
        path.write_bytes(source)
        video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        assert video.isOpened()
        cv2.setNumThreads(1)
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        bounds = np.column_stack([rng.integers(0, height - 14, len(frames)),
                                  rng.integers(0, width - 14, len(frames))])
        for frame_id in range(int(frames[-1]) + 2):
            if frame_id not in needed:
                assert video.grab()
                continue
            ok, frame = video.read()
            assert ok
            i, offset = needed[frame_id]
            y, x = bounds[i]
            for j in range(13):
                dy, dx = 4 * (j // 4), 4 * (j % 4)
                pixels[i, offset, :, j] = frame[y + dy:y + dy + 3, x + dx:x + dx + 3].ravel()
        video.release()
    np.savez_compressed(HERE / "video_match-fixture.npz", pixels=pixels, frames=frames, bounds=bounds,
                        source_sha256=digest, decoder=cv2.__version__, seed=seed)
    print(hashlib.sha256(pixels.tobytes()).hexdigest())


if __name__ == "__main__":
    main()
