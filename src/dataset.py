"""Read fixed IT ticket partitions. Never resplit or include metadata in X."""
import csv
import hashlib
from pathlib import Path
import re

LABELS = ("account", "hardware", "network", "software")


def text_hash(text):
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_partition(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["ticket_id", "text", "label"]:
            raise ValueError("Expected exactly ticket_id,text,label columns")
        rows = list(reader)
    if not rows:
        raise ValueError("Partition must not be empty")
    ids, hashes = set(), set()
    for row in rows:
        if set(row) != {"ticket_id", "text", "label"} or any(not isinstance(v, str) or not v.strip() for v in row.values()):
            raise ValueError("Missing or malformed ticket field")
        if row["label"] not in LABELS:
            raise ValueError("Unknown ticket label")
        digest = text_hash(row["text"])
        if row["ticket_id"] in ids or digest in hashes:
            raise ValueError("Duplicate ticket ID or normalized text")
        ids.add(row["ticket_id"])
        hashes.add(digest)
    if {row["label"] for row in rows} != set(LABELS):
        raise ValueError("Every partition must contain all four labels")
    return rows


def assert_disjoint(*partitions):
    ids, hashes = set(), set()
    for rows in partitions:
        current_ids = {r["ticket_id"] for r in rows}
        current_hashes = {text_hash(r["text"]) for r in rows}
        if ids & current_ids or hashes & current_hashes:
            raise ValueError("Partitions overlap by ID or normalized text")
        ids.update(current_ids)
        hashes.update(current_hashes)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
