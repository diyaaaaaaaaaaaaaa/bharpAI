"""
Phase 2, step A4: the labelling file and the script that checks it.

The tests never decide what a label should be. Where a test needs a filled-in file it uses an arbitrary
rotation of the allowed labels, which only has to be well-formed.
"""
import csv
import re
from pathlib import Path

import pytest

import check_labels
from generate_dataset import AMBIGUOUS_STRINGS

DATA = Path(__file__).resolve().parent / "data"
CSV_PATH = DATA / "diagnosis_messages_to_label.csv"
GUIDE = DATA / "diagnosis_labelling_guide.txt"


def _read(path: Path = CSV_PATH) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [row for row in csv.reader(handle) if row]       # an editor may add a blank line at the end


def _write(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    return path


def _filled(tmp_path: Path) -> list[list[str]]:
    rows = _read()
    for i, row in enumerate(rows[1:]):
        row[3] = check_labels.ALLOWED_LABELS[i % 6]       # arbitrary, only has to be an allowed label
    return rows


# ---- the committed file ----------------------------------------------------------------------------

def test_the_committed_file_has_60_unique_messages_split_30_30_with_every_label_empty():
    rows = _read()
    assert rows[0] == ["id", "gateway_message", "split", "label"]
    body = rows[1:]
    assert len(body) == 60
    assert len({r[0] for r in body}) == 60
    assert len({r[1] for r in body}) == 60
    assert sum(r[2] == "dev" for r in body) == 30 and sum(r[2] == "test" for r in body) == 30
    assert all(r[3] == "" for r in body)
    assert all(r[1].strip() == r[1] and r[1] for r in body)


def test_no_message_reuses_the_existing_ambiguous_strings_or_the_guides_examples():
    messages = [r[1] for r in _read()[1:]]
    assert not set(messages) & set(AMBIGUOUS_STRINGS)
    # the guide's examples are the quoted phrases; none of them may be one of the 60 messages
    quoted = {q.lower().strip(" .;") for q in re.findall(r'"([^"]+)"', GUIDE.read_text(encoding="utf-8"))}
    assert quoted, "the guide should have examples"
    for message in messages:
        assert message.lower().strip(" .;") not in quoted, message


def test_the_ids_and_file_names_carry_no_hint():
    ids = [r[0] for r in _read()[1:]]
    assert all(re.fullmatch(r"M\d{3}", i) for i in ids)
    assert ids == [f"M{n:03d}" for n in range(1, 61)]
    words = ("timeout", "network", "bank", "funds", "card", "decline", "other", "unclear", "server", "label")
    for name in (CSV_PATH.name, check_labels.FINGERPRINT.name):
        assert not any(w in name for w in ("timeout", "network", "funds", "decline", "unclear", "server"))
    assert not any(w in i.lower() for i in ids for w in words)


def test_the_guide_names_exactly_the_six_labels():
    text = GUIDE.read_text(encoding="utf-8")
    for label in check_labels.ALLOWED_LABELS:
        assert re.search(rf"^{label}$", text, flags=re.M), label
    assert len(check_labels.ALLOWED_LABELS) == 6


def test_the_fingerprint_matches_the_committed_file():
    # untouched, the only problem is that nothing is labelled yet: no row counts as changed or missing
    problems = check_labels.check()
    assert len(problems) == 1 and problems[0].startswith("60 row(s) have no label yet")


# ---- what the checker accepts and refuses -----------------------------------------------------------------

def test_a_complete_file_passes_and_the_script_exits_zero(tmp_path, capsys):
    path = _write(tmp_path / "ok.csv", _filled(tmp_path))
    assert check_labels.check(path) == []
    assert check_labels.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("OK")


def test_an_empty_label_is_reported(tmp_path):
    rows = _filled(tmp_path)
    rows[5][3] = ""
    rows[9][3] = ""
    problems = check_labels.check(_write(tmp_path / "x.csv", rows))
    assert problems == [f"2 row(s) have no label yet: {rows[5][0]}, {rows[9][0]}"]


def test_a_label_that_is_not_allowed_is_reported(tmp_path):
    rows = _filled(tmp_path)
    for bad in ("Network_Timeout", "card declined", "timeout", "network_timeout ", "yes", "bank_error"):
        rows[3][3] = bad
        problems = check_labels.check(_write(tmp_path / "x.csv", rows))
        assert problems == [f"{rows[3][0]}: {bad!r} is not one of the allowed labels"], bad


def test_every_allowed_label_is_accepted_on_any_row(tmp_path):
    rows = _filled(tmp_path)
    for label in check_labels.ALLOWED_LABELS:
        for row in rows[1:]:
            row[3] = label
        assert check_labels.check(_write(tmp_path / "x.csv", rows)) == []


@pytest.mark.parametrize(
    "column, new", [(1, "changed message"), (1, "Transaction failed "), (2, "dev"), (2, "test"), (0, "M999")]
)
def test_a_changed_message_split_or_id_is_reported(tmp_path, column, new):
    rows = _filled(tmp_path)
    if rows[7][column] == new:
        new = new + "x"
    rows[7][column] = new
    problems = check_labels.check(_write(tmp_path / "x.csv", rows))
    assert problems, "a change must be caught"
    assert any("changed" in p or "not in the original" in p or "missing" in p for p in problems)


def test_a_changed_message_in_hindi_or_with_a_lookalike_character_is_caught(tmp_path):
    rows = _filled(tmp_path)
    target = next(r for r in rows[1:] if any(ord(c) > 127 for c in r[1]))
    target[1] = target[1] + "\u200b"                    # an invisible character, as a spreadsheet might add
    problems = check_labels.check(_write(tmp_path / "x.csv", rows))
    assert any(target[0] in p and "changed" in p for p in problems)


def test_a_removed_added_or_repeated_row_is_reported(tmp_path):
    rows = _filled(tmp_path)
    removed = rows[:10] + rows[11:]
    assert any("is missing" in p for p in check_labels.check(_write(tmp_path / "a.csv", removed)))
    added = rows + [["M061", "a new message", "dev", "other"]]
    assert any("not in the original" in p for p in check_labels.check(_write(tmp_path / "b.csv", added)))
    repeated = rows + [rows[4]]
    assert any("more than once" in p for p in check_labels.check(_write(tmp_path / "c.csv", repeated)))


def test_a_changed_header_or_a_short_row_is_reported(tmp_path):
    rows = _filled(tmp_path)
    rows[0] = ["id", "message", "split", "label"]
    assert check_labels.check(_write(tmp_path / "a.csv", rows)) == [
        "the first line must be exactly: id,gateway_message,split,label"]
    rows = _filled(tmp_path)
    rows[2] = rows[2][:3]
    assert any("columns" in p for p in check_labels.check(_write(tmp_path / "b.csv", rows)))


def test_a_file_saved_without_the_byte_order_mark_still_reads_the_same(tmp_path):
    rows = _filled(tmp_path)
    path = tmp_path / "plain.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\r\n").writerows(rows)
    assert check_labels.check(path) == []


def test_the_checker_never_says_whether_a_label_is_right_and_prints_no_counts_per_label(tmp_path, capsys):
    rows = _filled(tmp_path)
    check_labels.main([str(_write(tmp_path / "ok.csv", rows))])
    rows[2][3] = "nonsense"
    check_labels.main([str(_write(tmp_path / "bad.csv", rows))])
    text = capsys.readouterr().out.lower()
    for word in ("correct", "wrong", "looks right", "looks wrong", "mislabel", "suspicious", "likely", "should be"):
        assert word not in text, word
    for label in check_labels.ALLOWED_LABELS:
        assert f"{label}:" not in text and f"{label} =" not in text      # no per-label counts


def test_a_missing_file_gives_exit_code_two(tmp_path, capsys):
    assert check_labels.main([str(tmp_path / "nope.csv")]) == 2
    assert "Cannot read" in capsys.readouterr().out


def test_the_script_run_on_the_committed_empty_file_exits_with_one(capsys):
    assert check_labels.main([]) == 1
    assert "no label yet" in capsys.readouterr().out


def test_blank_lines_in_the_file_are_ignored(tmp_path):
    """An editor often leaves an empty line at the end (or in the middle). It is not a row."""
    path = _write(tmp_path / "x.csv", _filled(tmp_path))
    with path.open("a", newline="", encoding="utf-8") as handle:
        handle.write("\r\n\r\n")
    assert check_labels.check(path) == []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    lines.insert(5, "")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert check_labels.check(path) == []
