"""
Looks for real secrets in files before they reach GitHub: Razorpay keys, Gemini keys, the admin key, and passwords of
databases.

    python secret_check.py              the files that are about to be committed (the git hook runs this)
    python secret_check.py --all        every version of every file, up to the last commit (GitHub Actions runs this)

Turn the hook on, once per copy of the project:    git config core.hooksPath .githooks

It prints only the file and the line, never the value. It uses nothing but Python itself and git, so it also works
before anything is installed. If it cannot look, it says so and stops the commit.

A made-up example passes if the value itself says so: it has one of the words in MADE_UP in it, such as "made-up".
It finds what looks like a secret. A secret in an unusual form can still get through, so read what you commit.
"""
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from typing import NamedTuple

# The words after "made-up" are the ones that older examples and tests in this project use.
MADE_UP = ("made-up", "made_up", "madeup", "your-key", "throwaway", "hidden-word", "not-a-real", "from-env",
           "fake-key", "differentkey")
LONGEST_LINE = 200_000

_VALUE = r"[A-Za-z0-9_./+=~!@#$%^&*?-]"
_NAME = (r"(?:razorpay|rzp|gemini|google|genai|webhook|database|postgres|pg|db|admin)[a-z0-9_]*?"
         r"(?:secret|key|password|passwd|pwd|pass|token)|api_?key|key_?secret|webhook_?secret|client_?secret|password|passwd")


# Only lines with one of these words are looked at closely (in small letters: that makes it fast).
_NEAR = re.compile("razorpay|rzp_|secret")
_WORTH_A_LOOK = re.compile(r"rzp_|admin_|aiza|aq\.|postgres|key|pass|pwd|token|secret")


class Kind(NamedTuple):
    what: str
    pattern: re.Pattern[str]            # the group "value" is the secret


KINDS = (
    Kind("a Razorpay key", re.compile(r"(?P<value>rzp_(?:test|live)_[A-Za-z0-9]{10,})")),
    Kind("a Gemini key", re.compile(r"(?<![A-Za-z0-9_-])(?P<value>AIza[A-Za-z0-9_-]{30,}|AQ\.[A-Za-z0-9_-]{20,})")),
    Kind("the admin key of BharpAI", re.compile(r"(?P<value>bharpai_admin_[A-Za-z0-9_-]{20,})")),
    Kind("a database address with a password", re.compile(
        r"postgres(?:ql)?(?:\+[a-z0-9]+)?://[^\s:/@\"']*:(?P<value>[^\s/\"']+)@", re.IGNORECASE)),
    # NAME=value, as in .env, a shell or YAML
    Kind("a value for a secret setting", re.compile(
        rf"^\s*(?:[#>-]+\s*)?(?:export\s+|set\s+|\$env:)?[\"']?[a-z0-9_]*?(?:{_NAME})(?:_id)?[\"']?"
        rf"\s?[=:]\s*(?P<value>{_VALUE}{{8,}})\s*(?:#.*)?$", re.IGNORECASE)),
    # name = "value", "name": "value" and name="value", as in code and JSON
    Kind("a value for a secret setting", re.compile(
        rf"(?:{_NAME})(?:_id)?[\"']?\]?\s*[=:]\s*[\"'](?P<value>{_VALUE}{{8,}})[\"']", re.IGNORECASE)),
    # Razorpay's key secret has no mark of its own: 24 letters and digits. So it only counts near a word in _NEAR.
    # It must stay the last one: look() leaves it out
    Kind("what may be a Razorpay secret", re.compile(
        r"(?<![A-Za-z0-9_+/=-])(?P<value>(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{24})"
        r"(?![A-Za-z0-9_+/=-])")),
)
# A name in capitals, such as "RAZORPAY_TEST_KEY_SECRET", or code, such as os.environ, is no secret. ("p" is in a test.)
_NOT_A_VALUE = re.compile(r"[A-Z][A-Z_]*|rzp_test_|p|(?:os|settings|self|chosen|secrets|config|process)\.[A-Za-z_.]+")


class Found(NamedTuple):
    path: str
    line: int
    what: str


class CannotLook(Exception):
    """Git did not work as expected."""


def _is_made_up(value: str) -> bool:
    return any(word in value.lower() for word in MADE_UP) or _NOT_A_VALUE.fullmatch(value) is not None


def _lines_with(words: re.Pattern[str], text: str) -> set[int]:
    lines, at, start = set(), 0, 0
    while (match := words.search(text, start)) is not None:
        at += text.count("\n", start, match.start())
        lines.add(at)
        start = text.find("\n", match.end())          # one match per line is enough
        if start < 0:
            break
    return lines


def look(path: str, content: bytes) -> list[Found]:
    """Every line of this file that seems to hold a real secret. A UTF-16 file (PowerShell writes them) is read too."""
    program = b"\x00" in content and not content.startswith((b"\xff\xfe", b"\xfe\xff"))
    content = content.replace(b"\x00", b"")
    lines, small = content.split(b"\n"), content.lower().decode("latin-1")         # both have the same length and lines
    near = {other for at in _lines_with(_NEAR, small) for other in (at - 1, at, at + 1) if 0 <= other < len(lines)}
    found = []
    for at in sorted(near | _lines_with(_WORTH_A_LOOK, small)):
        line = lines[at].decode("utf-8", "replace")
        kinds = KINDS if at in near and not program else KINDS[:-1]
        parts = [line[start:start + LONGEST_LINE] for start in range(0, len(line), LONGEST_LINE)]
        what = next((kind.what for part in parts for kind in kinds for match in kind.pattern.finditer(part)
                     if not _is_made_up(match["value"])), None)
        if what is not None:
            found.append(Found(path, at + 1, what))
    return found


# ---- git ----------------------------------------------------------------------------------------------------------

def _git(*args: str, given: bytes = b"") -> bytes:
    try:
        done = subprocess.run(["git", *args], input=given, capture_output=True)
    except OSError:
        raise CannotLook("git did not start") from None
    if done.returncode != 0:
        raise CannotLook(f"git {args[0]} did not work")
    return done.stdout


def _contents(ids: Iterable[tuple[str, str]]) -> Iterator[tuple[str, bytes]]:
    """(path, content) for each (object id, path). Folders and commits are left out."""
    wanted = list(ids)
    answer = _git("cat-file", "--batch", given="".join(f"{one}\n" for one, _ in wanted).encode())
    at = 0
    for one, path in wanted:
        end = answer.index(b"\n", at)
        head = answer[at:end].split()
        if len(head) != 3 or head[0].decode() != one:
            raise CannotLook("git did not give a file")
        size = int(head[2])
        if head[1] == b"blob":
            yield path, answer[end + 1:end + 1 + size]
        at = end + 1 + size + 1


def staged() -> Iterator[tuple[str, bytes]]:
    """The files as they are about to be committed, which may differ from the files on the disk."""
    # Each entry is ":old-mode new-mode old-id new-id status", then the path. --no-renames: one path per entry.
    parts = _git("diff", "--cached", "--raw", "--no-abbrev", "--no-renames", "--diff-filter=d", "-z").split(b"\x00")
    entries = [(head.split(), path) for head, path in zip(parts[::2], parts[1::2], strict=False)]
    return _contents((head[3].decode(), path.decode("utf-8", "replace")) for head, path in entries
                     if head[1] != b"160000")               # (another repository inside this one has no content here)


def every_version() -> Iterator[tuple[str, bytes]]:
    """Every version of every file that a push would show, also one that a later commit removed."""
    lines = _git("-c", "core.quotePath=false", "rev-list", "--objects", "HEAD").decode("utf-8", "replace").split("\n")
    pairs = (line.split(" ", 1) for line in lines if " " in line)
    return _contents((one, path) for one, path in pairs)


def main(args: list[str]) -> int:
    if args not in ([], ["--all"]):
        print("Use it without anything, or with --all.")
        return 2
    try:
        if args and _git("rev-parse", "--is-shallow-repository").strip() != b"false":
            raise CannotLook("this copy does not have the whole history")
        files = 0
        found: set[Found] = set()
        for path, content in every_version() if args else staged():
            files += 1
            found.update(look(path, content))
    except CannotLook as problem:
        print(f"SECRET CHECK: could not look, so this counts as not passed: {problem}.")
        return 2
    if not found:
        print(f"SECRET CHECK: no secrets found ({files} file{'' if files == 1 else 's'}).")
        return 0
    print("SECRET CHECK: this looks like a real secret. The value is not shown.")
    for one in sorted(found):
        print(f"  {one.path}, line {one.line}: {one.what}")
    if args:
        print("It is in the history, so it may be on GitHub already. First replace the key at Razorpay, Google or the "
              "database, or make a new admin key. Then clean the history.")
    else:
        print("Nothing was committed. Take the value out and put it in backend/.env, which git ignores.")
    print('If it is only an example, write "made-up" in the value itself.')
    return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # type: ignore[union-attr]
    sys.exit(main(sys.argv[1:]))
