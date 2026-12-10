#!/bin/sh
# Replay the published board, move list, and all-subsets check.
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
source_url='https://raw.githubusercontent.com/dimkadimon/No3InLine/e19b8a1b689eba392c7d26ec3733e88db566dc0e/paper/anc/no3-replay-r2.zip'
curl -fsSL "$source_url" -o "$work/replay.zip"
python3 - "$work/replay.zip" <<'PY'
import hashlib
import pathlib
import sys
archive = pathlib.Path(sys.argv[1]).read_bytes()
if hashlib.sha256(archive).hexdigest() != "238f38e60234b982cd0ba13045bfad4809fb00e764d0eb1278bfeb7378d6d9ca":
    raise SystemExit("Unexpected upstream verifier archive digest")
PY
unzip -p "$work/replay.zip" studies/improvements/code/verify_frame.cpp > "$work/verify_frame.cpp"
c++ -O3 -std=c++17 "$work/verify_frame.cpp" -o "$work/verify_frame"
"$work/verify_frame" secant-exchange/combined-131074.txt "$work/board.csv" > "$work/board.check"
diff -u secant-exchange/combined-131074.check "$work/board.check"
cat "$work/board.check"
python3 secant-exchange/neutral.py secant-exchange/neutral-options.txt secant-exchange/neutral-lines.txt "$work/moves.csv"
cmp secant-exchange/independent-moves.csv "$work/moves.csv"
c++ -O3 -std=c++17 check_family.cpp -o "$work/check_family"
"$work/check_family" "$work/board.csv" "$work/moves.csv"
