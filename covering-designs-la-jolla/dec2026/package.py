"""Rebuild both download archives after running the independent checks."""
from pathlib import Path
import subprocess
import sys
import zipfile

root = Path(__file__).resolve().parent
(root/'downloads').mkdir(exist_ok=True)
for path, name, inputs in [
    (root, 'coverings', ['verify.py', 'baseline.json', 'results.json', 'C_*.txt']),
    (root/'matrices', 'matrices', ['verify_matrix.py', '*.csv']),
]:
    subprocess.run([sys.executable, inputs[0]], cwd=path, check=True)
    with zipfile.ZipFile(root/'downloads'/f'{name}.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for pattern in inputs:
            for file in sorted(path.glob(pattern)):
                z.write(file, file.name)
