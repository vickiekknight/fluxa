"""JSON Lines files: one JSON object per line, written atomically.

    rows = read_jsonl(path)            # [] if the file doesn't exist
    write_jsonl(path, rows)

Catalogues are JSONL (one asset or task per line) so they diff well and can
be read with nothing but the standard library. asset-library's catalog.py
has its own copy from before this module existed.
"""
import json
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    """Write dicts one per line via a temporary file, so a crash never leaves
    half a catalogue."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    tmp.replace(path)
