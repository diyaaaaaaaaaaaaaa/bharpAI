"""
The offline checker for the new message files. Every message here is made up for this file: the tests never open a real
message file, except to check that the old messages in data/ are compared with.
"""
import csv
import random
import subprocess
import sys
from pathlib import Path

import pytest

import check_messages
from check_messages import CAUSES, COLUMNS, OLD_CSV, main
from generate_dataset import AMBIGUOUS_STRINGS


def _message(number: int) -> str:
    """Six invented words, different for every number. It means nothing, so nobody can score it."""
    pick = random.Random(number)
    return " ".join("".join(pick.choices("abcdefghijklmnopqrstuvwxyz", k=6)) for _ in range(6))


def _rows(prefix: str, start: int) -> list[list[str]]:
    rows: list[list[str]] = []
    for cause in CAUSES:
        for kind in ["readable"] * 12 + ["vague"] * 3:
            rows.append([f"{prefix}{len(rows) + 1:03}", _message(start + len(rows)), cause, kind])
    return rows


def _save(path: Path, rows: list[list[str]], header: list[str] = COLUMNS, encoding: str = "utf-8") -> Path:
    with path.open("w", newline="", encoding=encoding) as handle:
        csv.writer(handle).writerows([header, *rows])
    return path


class Files:
    def __init__(self, folder: Path):
        self.folder, self.claude, self.chatgpt = folder, _rows("C", 0), _rows("G", 60)

    def run(self, capsys, **options) -> tuple[int, str]:
        paths = [_save(self.folder / "a.csv", self.claude, **options), _save(self.folder / "b.csv", self.chatgpt)]
        code = main([str(p) for p in paths])
        out = capsys.readouterr()
        assert out.err == ""
        return code, out.out


@pytest.fixture
def files(tmp_path):
    return Files(tmp_path)


def _problems(out: str) -> list[str]:
    return [line.strip(" -") for line in out.splitlines() if line.startswith("  - ")]


def test_two_good_files_pass(files, capsys):
    code, out = files.run(capsys)
    assert code == 0 and _problems(out) == [], out


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_hindi_commas_and_quotes_are_fine(files, capsys, encoding):
    files.claude[0][1] = 'नमस्ते, "दुनिया" और आम, केला'
    assert files.run(capsys, encoding=encoding)[0] == 0


# Each change breaks one thing in the Claude file. Row 2 is the first message (row 1 is the header).
@pytest.mark.parametrize("column, value, problem", [
    (0, "C002", "row 3: repeated id"), (0, "G001", "row 2: wrong id"), (0, "C061", "row 2: wrong id"),
    (1, "", "row 2: empty value"), (1, "  \u200b ", "row 2: empty value"), (2, "", "row 2: empty value"),
    (2, "other", "row 2: cause name not allowed"), (2, "Network_Timeout", "row 2: cause name not allowed"),
    (3, "Readable", "row 2: must be readable or vague"),
    (1, "RC 51", "row 2: only a code"), (1, "U30", "row 2: only a code"), (1, "Error code: 0x9F", "row 2: only a code"),
    (1, "51", "row 2: only a code"), (1, "[ERR-07]", "row 2: only a code"), (1, "HTTP 504 / ZM", "row 2: only a code"),
    (1, "...", "row 2: only a code"), (1, "त्रुटि 51", "row 2: only a code"),
    (1, "card_declined", "row 2: only the name of a cause"), (1, " CARD DECLINED ", "row 2: only the name of a cause"),
    (1, "Network-Timeout.", "row 2: only the name of a cause"),
    (1, "lamp " * 41, "row 2: too long"), (1, "blue lamp\ngreen lamp", "row 2: more than one line"),
    (1, "lamp shop 9876543210", "row 2: possible personal number or address"),
    (1, "lamp 98765 43210", "row 2: possible personal number or address"),
    (1, "lamp 4111 1111 1111 1111", "row 2: possible personal number or address"),
    (1, "lamp someone@example", "row 2: possible personal number or address"),
])
def test_each_problem_is_found_with_its_row(files, capsys, column, value, problem):
    files.claude[0][column] = value
    code, out = files.run(capsys)
    assert code == 1 and f"Claude file, {problem}" in _problems(out), out


@pytest.mark.parametrize("text", [
    "lamp XX12 at 10:45 on 2026-12-30", "RC 51 lamp is broken", "U30: घंटी टूट गई", "lampbroken",
])
def test_a_code_or_a_date_next_to_words_is_fine(files, capsys, text):
    files.claude[0][1] = text
    code, out = files.run(capsys)
    assert code == 0, out


def test_missing_extra_and_empty_rows(files, capsys):
    files.claude[4:4] = [[]]
    files.claude.pop()
    files.chatgpt.append(["G061", "green lamp over blue hill", CAUSES[0], "vague"])
    _, out = files.run(capsys)
    problems = _problems(out)
    assert "Claude file, row 6: empty row" in problems
    assert "Claude file: 59 messages, expected 60" in problems
    assert "Claude file: 1 id missing" in problems
    assert "ChatGPT file: 61 messages, expected 60" in problems
    assert "ChatGPT file, row 62: wrong id" in problems


def test_wrong_numbers_per_cause_are_reported_without_naming_the_cause(files, capsys):
    files.claude[0][3] = "vague"
    files.chatgpt[0][2] = CAUSES[1]
    _, out = files.run(capsys)
    assert _problems(out) == [
        "Claude file: the readable and vague numbers are not 12 and 3 for every cause",
        "ChatGPT file: the readable and vague numbers are not 12 and 3 for every cause",
    ]


def test_wrong_columns(files, capsys):
    files.claude[1] = files.claude[1][:3]
    files.claude[2].append("note")
    _, out = files.run(capsys, header=["id", "message", "cause", "kind"])
    problems = _problems(out)
    assert any(p.startswith("Claude file, row 1: the first line must be exactly") for p in problems)
    assert "Claude file, row 3: wrong number of columns" in problems
    assert "Claude file, row 4: wrong number of columns" in problems


# ---- duplicates --------------------------------------------------------------------------------------

@pytest.mark.parametrize("copy, kind", [
    ("Silver lamp fell behind the wooden door", "exact"), ("  silver LAMP fell, behind the wooden door!", "exact"),
    ("Silver lamp fell behind the wooden doors", "near"), ("Silver lamp fell behind the wooden door 77", "near"),
    ("behind the wooden door silver lamp fell", "near"),
])
def test_duplicates_in_one_file_and_across_files(files, capsys, copy, kind):
    files.claude[0][1] = "Silver lamp fell behind the wooden door"
    files.claude[7][1] = copy
    _, out = files.run(capsys)
    assert _problems(out) == [f"Claude file, row 9: {kind} duplicate of Claude file, row 2"]
    files.claude[7][1] = _message(7)
    files.chatgpt[3][1] = copy
    _, out = files.run(capsys)
    assert _problems(out) == [f"ChatGPT file, row 5: {kind} duplicate of Claude file, row 2"]


def test_an_old_message_is_found_and_its_row_is_not_told(files, capsys):
    with OLD_CSV.open(newline="", encoding="utf-8-sig") as handle:
        old = [row["gateway_message"] for row in csv.DictReader(handle)]
    assert len(old) == 60
    assert set(check_messages.old_messages()) == {*old, *AMBIGUOUS_STRINGS}
    files.claude[0][1], files.chatgpt[0][1] = AMBIGUOUS_STRINGS[0].upper(), old[-1] + " x"
    _, out = files.run(capsys)
    assert "Claude file, row 2: exact duplicate of an old message" in _problems(out)
    assert "ChatGPT file, row 2: near duplicate of an old message" in _problems(out)


# ---- what it may never print or run ----------------------------------------------------------------------

def test_no_message_text_id_or_cause_is_ever_printed(files, capsys):
    files.claude[0] = ["SECRETID", "SECRETTEXT 9876543210", "SECRETCAUSE", "SECRETKIND"]
    files.claude[1] = ["C002", "SECRETTEXT 9876543210", "card_declined", "vague", "SECRETNOTE"]
    files.chatgpt[0][1] = "SECRETTEXT 9876543211\nSECRETLINE"
    code, out = files.run(capsys)
    assert code == 1 and "SECRET" not in out and "9876" not in out
    assert not any(cause in out for cause in CAUSES)


@pytest.mark.parametrize("data", [
    b"\xff\xfeS\x00E\x00", b'id,message,true_cause,readable_or_vague\nC001,"\x93SECRET\x94"', b"",
])
def test_a_file_that_cannot_be_read_as_utf8_csv(files, tmp_path, capsys, data):
    bad = tmp_path / "bad.csv"
    bad.write_bytes(data)
    code = main([str(bad), str(_save(tmp_path / "b.csv", files.chatgpt))])
    out = capsys.readouterr()
    assert code in (1, 2) and "SECRET" not in out.out + out.err and "Traceback" not in out.out + out.err
    assert "Claude file" in out.out


def test_a_missing_file_or_a_wrong_command_is_a_clear_message(tmp_path, capsys):
    assert main([str(tmp_path / "SECRET.csv"), str(tmp_path / "no.csv")]) == 2
    out = capsys.readouterr().out
    assert "Claude file: cannot be opened" in out and "SECRET" not in out
    assert main([]) == 2 and main(["one.csv"]) == 2


def test_the_files_are_never_changed(files, capsys):
    files.run(capsys)
    before = [(files.folder / name).read_bytes() for name in ("a.csv", "b.csv")]
    files.run(capsys)
    assert before == [(files.folder / name).read_bytes() for name in ("a.csv", "b.csv")]


def test_it_never_loads_the_keyword_rules_or_a_model():
    banned = ("keyword_rules", "rules_first", "llm_client", "google.genai", "engine")
    code = f"import sys, check_messages; print([m for m in {banned} if m in sys.modules])"
    folder = Path(check_messages.__file__).parent
    done = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)
    assert done.stdout.strip() == "[]", done.stderr
