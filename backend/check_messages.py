"""
Offline check of the two files of new failed-payment messages, one written by Claude and one by ChatGPT.

Run from backend/:  python check_messages.py <claude file> <chatgpt file>
Exit code: 0 no problems, 1 problems found, 2 a file is missing or unreadable, or the command is wrong.

It prints row numbers and problem types only: never a message, an id or a cause. Row 1 is the header line, as in a
spreadsheet. It checks the form of the files, not whether a cause is right, and it does not judge how easy a message is
to understand: it loads no keyword rules and no model. It changes nothing.
"""
import csv
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

from generate_dataset import AMBIGUOUS_STRINGS
from limits import MAX_UNTRUSTED_TEXT_LENGTH, RETRY_LIMIT_BY_CAUSE

COLUMNS = ["id", "message", "true_cause", "readable_or_vague"]
CAUSES = tuple(RETRY_LIMIT_BY_CAUSE)
READABLE_PER_CAUSE, VAGUE_PER_CAUSE = 12, 3
ROWS_PER_FILE = len(CAUSES) * (READABLE_PER_CAUSE + VAGUE_PER_CAUSE)
SOURCES = (("Claude file", "C"), ("ChatGPT file", "G"))          # name in the report, first letter of its ids
OLD_CSV = Path(__file__).resolve().parent / "data" / "diagnosis_messages_to_label.csv"
NEAR = 0.87      # how alike two messages must be (0 to 1) to be reported as near duplicates

# Words that only introduce a code. A message with nothing else beside its codes is a bare code.
_CODE_WORDS = {
    "code", "codes", "error", "err", "errno", "response", "resp", "reason", "status", "result", "return", "ref", "txn",
    "http", "upi", "iso", "npci", "rc", "no", "number", "hex", "त्रुटि", "एरर", "कोड",
}
_PERSONAL = re.compile(r"\d{8,}|\d{5}[ -]\d{5}|(?:\d{4}[ -]){2,}\d{2,}|\S@\S")


class Message(NamedTuple):
    where: str
    text: str


def _words(text: str) -> list[str]:
    """Lower-case words: letters, their marks and digits. Everything else separates words."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split()


def _is_bare_code(words: list[str]) -> bool:
    return not any(
        len(w) >= 3 and w not in _CODE_WORDS and not any(c.isdigit() for c in w) for w in words
    )


def _message_problems(text: str) -> list[str]:
    words = _words(text)
    problems = []
    if "_".join(words) in CAUSES:
        problems.append("only the name of a cause")      # (it would count as a clear code, not as a messy message)
    elif _is_bare_code(words):
        problems.append("only a code")
    if len(text.strip()) > MAX_UNTRUSTED_TEXT_LENGTH:
        problems.append("too long")                      # (the end would be cut off before anything reads it)
    if len(text.strip().splitlines()) > 1:
        problems.append("more than one line")
    if _PERSONAL.search(unicodedata.normalize("NFKC", text)):
        problems.append("possible personal number or address")
    return problems


def _is_empty(value: str) -> bool:
    return not any(unicodedata.category(c)[0] not in "CZ" for c in value)


def check_file(name: str, prefix: str, rows: list[list[str]]) -> tuple[list[str], list[Message]]:
    """The problems of one file, and its messages for the duplicate check."""
    if not rows:
        return [f"{name}: the file is empty"], []
    problems: list[str] = []
    messages: list[Message] = []
    if rows[0] != COLUMNS:
        problems.append(f"{name}, row 1: the first line must be exactly {','.join(COLUMNS)}")
    allowed_ids = {f"{prefix}{n:03}" for n in range(1, ROWS_PER_FILE + 1)}
    seen: set[str] = set()
    found = 0
    kinds: Counter[tuple[str, str]] = Counter()
    for number, row in enumerate(rows[1:], start=2):
        where = f"{name}, row {number}"
        if all(_is_empty(value) for value in row):
            problems.append(f"{where}: empty row")
            continue
        found += 1
        if len(row) != len(COLUMNS):
            problems.append(f"{where}: wrong number of columns")
            continue
        row_id, text, cause, kind = row
        if any(_is_empty(value) for value in row):
            problems.append(f"{where}: empty value")
        if row_id in seen:
            problems.append(f"{where}: repeated id")
        elif not _is_empty(row_id) and row_id not in allowed_ids:
            problems.append(f"{where}: wrong id")
        seen.add(row_id)
        if not _is_empty(cause) and cause not in CAUSES:
            problems.append(f"{where}: cause name not allowed")
        if not _is_empty(kind) and kind not in ("readable", "vague"):
            problems.append(f"{where}: must be readable or vague")
        kinds[cause, kind] += 1
        if not _is_empty(text):
            problems += [f"{where}: {problem}" for problem in _message_problems(text)]
            messages.append(Message(where, text))
    if found != ROWS_PER_FILE:
        problems.append(f"{name}: {found} messages, expected {ROWS_PER_FILE}")
    missing = len(allowed_ids - seen)
    if missing:
        problems.append(f"{name}: {missing} id{'s' if missing > 1 else ''} missing")
    expected = {(c, k): n for c in CAUSES for k, n in (("readable", READABLE_PER_CAUSE), ("vague", VAGUE_PER_CAUSE))}
    if dict(kinds) != expected:
        problems.append(
            f"{name}: the readable and vague numbers are not {READABLE_PER_CAUSE} and {VAGUE_PER_CAUSE} for every cause"
        )
    return problems, messages


def old_messages() -> list[str]:
    """The 60 older messages and the older messy strings. Only their text is read."""
    with OLD_CSV.open(newline="", encoding="utf-8-sig") as handle:
        return [*(row["gateway_message"] for row in csv.DictReader(handle)), *AMBIGUOUS_STRINGS]


class _Compared:
    """One message, ready to be compared with the others."""

    def __init__(self, where: str, text: str) -> None:
        self.where = where
        self.words = _words(text)
        letters = [w for w in self.words if not w.isdigit()]          # numbers are ignored for "near"
        self.forms = (" ".join(letters), " ".join(sorted(letters)))   # as written, and in any word order
        self.letters = Counter(self.forms[0])


def _likeness(a: _Compared, b: _Compared) -> str | None:
    """ "exact" (the same words), "near" (almost the same letters, in any word order, numbers ignored) or None."""
    if a.words == b.words:
        return "exact"
    total = len(a.forms[0]) + len(b.forms[0])
    # Most pairs share too few letters to be alike, whatever their order. This skips the slow comparison for them.
    if not (a.forms[0] and b.forms[0]) or 2 * sum((a.letters & b.letters).values()) < NEAR * total:
        return None
    pairs = zip(a.forms, b.forms, strict=True)
    return "near" if any(SequenceMatcher(None, x, y, autojunk=False).ratio() >= NEAR for x, y in pairs) else None


def duplicate_problems(messages: list[Message], old: list[str]) -> list[str]:
    problems = []
    known = [_Compared("an old message", text) for text in old]
    for message in messages:
        new = _Compared(message.where, message.text)
        alike: dict[str, str] = {}
        for other in known:
            kind = _likeness(new, other)
            if kind and alike.get(other.where) != "exact":
                alike[other.where] = kind
        problems += [f"{message.where}: {kind} duplicate of {where}" for where, kind in alike.items()]
        known.append(new)
    return problems


def _read(name: str, path: str) -> tuple[list[list[str]], str | None]:
    """The rows, or why the file cannot be read. The reason never repeats the path or anything in the file."""
    try:
        with Path(path).open(newline="", encoding="utf-8-sig") as handle:
            return list(csv.reader(handle)), None
    except UnicodeError:
        return [], f"{name}: is not saved as UTF-8"
    except csv.Error:
        return [], f"{name}: is not a readable CSV file"
    except OSError:
        return [], f"{name}: cannot be opened (check the path)"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != len(SOURCES):
        print("Usage: python check_messages.py <claude file> <chatgpt file>")
        return 2
    read = [(name, prefix, *_read(name, path)) for (name, prefix), path in zip(SOURCES, args, strict=True)]
    unreadable = [problem for *_, problem in read if problem]
    if unreadable:
        print("Cannot check the files:")
        for problem in unreadable:
            print(f"  - {problem}")
        return 2
    problems: list[str] = []
    messages: list[Message] = []
    for name, prefix, rows, _ in read:
        file_problems, file_messages = check_file(name, prefix, rows)
        problems += file_problems
        messages += file_messages
    problems += duplicate_problems(messages, old_messages())
    if problems:
        print(f"{len(problems)} problem(s) found:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("OK: no problems found in either file.")
    print("(This does not say whether any cause is right.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
