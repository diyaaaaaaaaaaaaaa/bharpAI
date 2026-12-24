"""
Checks the labelling file you filled in. It checks three things only:
  1. every row has a label,
  2. every label is one of the six allowed labels,
  3. no id, split or message was changed (and no row was added or removed).
It does NOT judge whether a label is right, and it prints no counts per label.

Run from backend/:  python check_labels.py [path to the csv]
Exit code: 0 all good, 1 problems found, 2 a file is missing or unreadable.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

ALLOWED_LABELS = (
    "network_timeout", "bank_server_error", "insufficient_funds", "card_declined", "other", "unclear",
)
COLUMNS = ["id", "gateway_message", "split", "label"]
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CSV = DATA_DIR / "diagnosis_messages_to_label.csv"
FINGERPRINT = DATA_DIR / "diagnosis_messages_fingerprint.json"


def row_hash(row_id: str, split: str, message: str) -> str:
    return hashlib.sha256("\x1f".join([row_id, split, message]).encode("utf-8")).hexdigest()


def check(csv_path: Path = DEFAULT_CSV, fingerprint_path: Path = FINGERPRINT) -> list[str]:
    """The list of problems found (empty when the file is fine). Raises OSError if a file cannot be read."""
    expected = json.loads(fingerprint_path.read_text(encoding="utf-8"))["rows"]
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if row]          # a blank line (an editor may add one) is not a row
    problems: list[str] = []
    if not rows or rows[0] != COLUMNS:
        return [f"the first line must be exactly: {','.join(COLUMNS)}"]

    seen: set[str] = set()
    unlabelled: list[str] = []
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(COLUMNS):
            problems.append(f"line {number}: expected {len(COLUMNS)} columns, found {len(row)}")
            continue
        row_id, message, split, label = row
        if row_id in seen:
            problems.append(f"{row_id}: appears more than once")
            continue
        seen.add(row_id)
        if row_id not in expected:
            problems.append(f"{row_id}: this id is not in the original file (row added or id changed)")
            continue
        if row_hash(row_id, split, message) != expected[row_id]:
            problems.append(f"{row_id}: the split or the message was changed. Restore it")
        if label == "":
            unlabelled.append(row_id)
        elif label not in ALLOWED_LABELS:
            problems.append(f"{row_id}: {label!r} is not one of the allowed labels")
    for missing in sorted(set(expected) - seen):
        problems.append(f"{missing}: this row is missing")
    if unlabelled:
        shown = ", ".join(unlabelled[:10]) + (" ..." if len(unlabelled) > 10 else "")
        problems.append(f"{len(unlabelled)} row(s) have no label yet: {shown}")
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else DEFAULT_CSV
    try:
        problems = check(path)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Cannot read the files: {error}")
        return 2
    if problems:
        print("Problems found:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("OK: every row has an allowed label and no id, split or message was changed.")
    print("(This does not say whether any label is right.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
