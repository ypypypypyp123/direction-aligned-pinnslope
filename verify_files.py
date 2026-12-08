"""Verify the checksums recorded for the distributed files."""
from hashlib import file_digest
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = root / "SHA256SUMS"
entries = manifest.read_text(encoding="utf-8").splitlines()
for line in entries:
    value, name = line.split("  ", 1)
    with (root / name).open("rb") as file:
        actual = file_digest(file, "sha256").hexdigest()
    if actual != value:
        raise SystemExit(f"Checksum mismatch: {name}")
print(f"Verified {len(entries)} distributed files.")
