"""
The secret check (secret_check.py) and its git hook. Every secret here is made up, and is put together while the test
runs, so that this file itself passes the check. The git tests work in a new, empty project in a temporary folder.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import secret_check
from secret_check import look

HERE = Path(__file__).resolve().parent
A24 = "aB3dE5gH7jK9mN2pQ4sT" + "6vX8"                   # the shape of a Razorpay key secret
KEY = "rzp_" + "test_" + A24[:14]
GEMINI, NEW_GEMINI = "AI" + "za" + "Sy" + "q7W_e-R9" * 4 + "t", "A" + "Q." + "Ab8" + "q7W_e-R9" * 5
DATABASE = "postgres" + "ql://bharpai:" + "S0me-Pass" + "@localhost:5432/bharpai"
WEBHOOK = "kJ8-" + "sdf7_2hjKq"
ADMIN = "bharpai_" + "admin_" + "q7W_e-R9" * 5 + "tuv"        # the shape of a key from admin.py new-key

BAD = [
    f"RAZORPAY_TEST_KEY_ID={KEY}", f'"key": "{KEY}",', f"the key is {KEY}.", KEY.replace("test", "live"),
    f"RAZORPAY_TEST_KEY_SECRET={A24}", f"RAZORPAY_TEST_KEY_SECRET = '{A24}'", f"# RAZORPAY_TEST_KEY_SECRET={A24}",
    f"key_id,key_secret\n{A24},x", f"RAZORPAY_TEST_WEBHOOK_SECRET={WEBHOOK}",
    f"$env:RAZORPAY_TEST_WEBHOOK_SECRET={WEBHOOK}",
    f'$env:RAZORPAY_TEST_WEBHOOK_SECRET = "{WEBHOOK}"', f"set RAZORPAY_TEST_WEBHOOK_SECRET={WEBHOOK}",
    f"export GEMINI_API_KEY={WEBHOOK}", f'{{"webhook_secret": "{WEBHOOK}"}}', f'client(api_key="{WEBHOOK}")',
    f'os.environ["GEMINI_API_KEY"] = "{WEBHOOK}"', f"GEMINI_API_KEY={GEMINI}", GEMINI, f"x = '{NEW_GEMINI}'",
    f"DATABASE_URL={DATABASE}", DATABASE.replace("ql:", ":"), DATABASE.replace("ql:", "ql+psycopg:"),
    f"POSTGRES_PASSWORD: {WEBHOOK}", f"PGPASSWORD={WEBHOOK}  # mine", f"      - RAZORPAY_KEY_SECRET={A24}",
    f"BHARPAI_ADMIN_KEY={ADMIN}", f"curl -H 'X-Admin-Key: {ADMIN}'", ADMIN, f"BHARPAI_ADMIN_KEY={WEBHOOK}"]


@pytest.mark.parametrize("text", BAD)
@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_a_real_looking_secret_is_found_with_its_line(text, end):
    lines = ["first line", *text.split("\n"), "last line"]
    found = look("some.file", end.join(lines).encode())
    assert [one.line for one in found] == [len(lines) - 1] and found[0].path == "some.file"


def test_it_is_also_found_in_a_utf16_file_a_very_long_line_and_after_broken_text():
    for content in (f"a\nRAZORPAY_TEST_KEY_SECRET={A24}\n".encode("utf-16"),
                    b"\xff\xfe\x00broken\n" + KEY.encode(), b"a\n" + b"x" * 500_000 + b" " + KEY.encode()):
        assert [one.line for one in look("f", content)] == [2]


@pytest.mark.parametrize("text", [
    "RAZORPAY_TEST_KEY_ID=rzp_test_made-up-example", "RAZORPAY_TEST_KEY_SECRET=made-up-test-key-secret",
    'KEY, KEY_SECRET = "rzp_test_MadeUp123456", "MadeUpSecretForTests99"', "GEMINI_API_KEY=your-key-here",
    "DATABASE_URL=postgresql://bharpai:made-up-password@localhost:5432/bharpai", "GEMINI_API_KEY=", "a rzp_test_ key",
    'KEY_SECRET_NAME = "RAZORPAY_TEST_KEY_SECRET"', 'key = os.getenv("GEMINI_API_KEY")', "api_key=settings.api_key",
    "BHARPAI_ADMIN_KEY=bharpai_admin_made-up-example", 'ADMIN_KEY_NAME = "BHARPAI_ADMIN_KEY"',
    "postgresql://tester@127.0.0.1:55432/bharpai_test", "postgresql://user@host/db and me@example.com",
    "secret = 2cd7d27cc6aeaabac2e6f1f8bf93f31f84fd2fa69b39c3e17fffa1c76c78ad55", "a secret order_PxMadeUpOrder12"])
def test_examples_and_code_pass(text):
    assert look("f", text.encode()) == []


def test_a_24_letter_name_far_from_any_secret_passes():
    assert look("f", f"var {A24} = 1".encode()) == []


def test_every_file_of_this_project_passes():
    """The files on the disk that git knows or would add. It never opens .env, which git ignores."""
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=HERE.parent, check=True,
                           capture_output=True).stdout.decode().split("\x00")
    paths = [HERE.parent / name for name in names if name]
    assert len(paths) > 150 and not any(path.name == ".env" for path in paths)
    assert [one for path in paths if path.is_file() for one in look(path.name, path.read_bytes())] == []


# ---- with git -----------------------------------------------------------------------------------------------------

class Project:
    def __init__(self, folder: Path, hook: bool) -> None:
        self.folder = folder
        shutil.copytree(HERE.parent / ".githooks", folder / ".githooks")
        (folder / "backend").mkdir()
        shutil.copy(HERE / "secret_check.py", folder / "backend")
        (folder / ".githooks" / "pre-commit").chmod(0o755)
        self.git("init", "-q", "-b", "main")
        for name, value in (("user.name", "Test"), ("user.email", "test@example.com"), ("core.autocrlf", "false"),
                            ("commit.gpgsign", "false")):
            self.git("config", name, value)
        if hook:
            self.git("config", "core.hooksPath", ".githooks")

    def git(self, *args: str) -> subprocess.CompletedProcess[str]:
        # Without the settings of this computer, and without those of a git command that runs these tests.
        environ = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        environ |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PYTHONUTF8": "1",
                    "PATH": os.pathsep.join([str(Path(sys.executable).parent), environ["PATH"]])}
        return subprocess.run(["git", *args], cwd=self.folder, env=environ, capture_output=True, text=True,
                              encoding="utf-8")

    def add(self, name: str, text: str) -> None:
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        assert self.git("add", "--", name).returncode == 0

    def check(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(self.folder / "backend" / "secret_check.py"), *args],
                              cwd=self.folder, capture_output=True, text=True, encoding="utf-8")

    def commits(self) -> int:
        return len(self.git("log", "--format=%h").stdout.split())


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path, hook=True)


def _said(done: subprocess.CompletedProcess[str]) -> str:
    return done.stdout + done.stderr


def test_the_hook_stops_the_commit_and_names_only_the_file_and_the_line(project):
    project.add("backend/.env.example", f"# keys\nPAYMENT_ACTIONS=simulated\nRAZORPAY_TEST_KEY_SECRET={A24}\n")
    project.add("a b/नोट.txt", f"see {KEY}\n")
    done = project.git("commit", "-m", "x")
    assert done.returncode != 0 and project.commits() == 0
    said = _said(done)
    assert "backend/.env.example, line 3:" in said and "a b/नोट.txt, line 1: a Razorpay key" in said
    for secret in (A24, KEY, A24[:8], A24[-8:]):
        assert secret not in said


def test_the_hook_lets_made_up_examples_pass(project):
    project.add("backend/.env.example", (HERE / ".env.example").read_text(encoding="utf-8"))
    done = project.git("commit", "-m", "x")
    assert done.returncode == 0, _said(done)
    assert project.commits() == 1 and "no secrets found (1 file)" in _said(done)


def test_it_looks_at_what_is_committed_and_not_at_the_disk(project):
    project.add("a.txt", f"{KEY}\n")
    (project.folder / "a.txt").write_text("clean\n", encoding="utf-8")
    assert project.git("commit", "-m", "x").returncode != 0                 # the secret is still in the staged file
    project.add("a.txt", "clean\n")
    (project.folder / "a.txt").write_text(f"{KEY}\n", encoding="utf-8")
    assert project.git("commit", "-m", "x").returncode == 0
    assert project.git("commit", "-a", "-m", "y").returncode != 0           # -a adds the file from the disk
    assert project.git("commit", "a.txt", "-m", "y").returncode != 0
    assert project.commits() == 1


def test_a_renamed_file_is_looked_at_and_a_deleted_one_is_not_in_the_way(tmp_path):
    project = Project(tmp_path, hook=False)
    project.add("old.txt", f"{KEY}\n" + "line\n" * 50)
    assert project.git("commit", "-m", "x").returncode == 0                 # the hook is not on
    project.git("mv", "old.txt", "new.txt")
    assert "new.txt, line 1" in _said(project.check())
    project.git("rm", "-q", "-f", "--cached", "new.txt")
    done = project.check()
    assert done.returncode == 0 and "0 files" in done.stdout


def test_github_also_finds_a_secret_that_a_later_commit_removed(tmp_path):
    project = Project(tmp_path, hook=False)
    project.add("a.txt", "clean\n")
    project.git("commit", "-m", "1")
    assert project.check("--all").returncode == 0
    project.add("a.txt", f"clean\n{DATABASE}\n")
    project.git("commit", "-m", "2")
    project.add("a.txt", "clean again\n")
    project.git("commit", "-m", "3")
    done = project.check("--all")
    assert done.returncode == 1 and "a.txt, line 2: a database address with a password" in done.stdout
    assert "Pass@" not in done.stdout


def test_if_it_cannot_look_it_does_not_pass(tmp_path, project):
    broken = subprocess.run([sys.executable, str(HERE / "secret_check.py")], cwd=tmp_path, capture_output=True,
                            env=os.environ | {"GIT_DIR": str(tmp_path / "nothing")}, text=True)
    assert broken.returncode == 2 and "could not look" in broken.stdout
    project.add("a.txt", "x\n")
    assert project.git("commit", "-m", "x").returncode == 0
    short = tmp_path / "short"
    project.git("clone", "-q", "--depth", "1", project.folder.as_uri(), str(short))
    done = subprocess.run([sys.executable, str(HERE / "secret_check.py"), "--all"], cwd=short, capture_output=True,
                          text=True)
    assert done.returncode == 2 and "whole history" in done.stdout
    assert project.check("--al").returncode == 2


def test_without_python_the_hook_stops_the_commit():
    hook = (HERE.parent / ".githooks" / "pre-commit").read_bytes()
    assert b"\r" not in hook and hook.startswith(b"#!/bin/sh\n") and hook.rstrip().endswith(b"exit 1")


def test_github_actions_runs_it_on_the_whole_history():
    text = (HERE.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = re.split(r"\n  (?=\w+:\n)", text.split("\njobs:\n")[1])
    [secrets] = [one for one in job if "secret_check.py" in one]
    assert "secret_check.py --all" in secrets and "fetch-depth: 0" in secrets and "continue-on-error" not in secrets


def test_the_made_up_words_are_still_in_the_example_file():
    text = (HERE / ".env.example").read_text(encoding="utf-8")
    assert sum(word in text for word in secret_check.MADE_UP) >= 2
