"""Check the coordinates, stated sizes and distances in the archived grid records."""
from pathlib import Path
import json

from ae_verify import no_isosceles_ok

records = Path(__file__).with_name("RECORDS.jsonl").read_text().splitlines()
checked = 0
for line in records:
    row = json.loads(line)
    if row["prob"] != "6.59":
        continue
    pts, n = row["pts"], row["n"]
    assert len(pts) == row["size"]
    assert all(len(p) == 2 and all(isinstance(x, int) and 0 <= x < n for x in p) for p in pts)
    assert no_isosceles_ok(pts), (n, row["who"])
    checked += 1
assert checked > 0
print(f"Verified {checked} grid witnesses")
