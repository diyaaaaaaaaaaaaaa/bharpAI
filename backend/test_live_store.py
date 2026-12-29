"""
Saved replies, replay, and the API key (it must never appear anywhere).
"""
import json

import pytest

import live_store as ls
from live_fakes import FAKE_KEY, reply

KEY_SHAPED = "AIza" + "-not-a-real-key" * 3      # the scrubber looks for this shape: AIza and 20 or more characters


# ---- keeping the key out --------------------------------------------------------------------------------------

def test_the_scrubber_removes_the_exact_key_and_anything_shaped_like_a_google_key():
    scrub = ls.Scrubber(FAKE_KEY)
    text = f"url?key={KEY_SHAPED}&x=1 header {FAKE_KEY} and {KEY_SHAPED}"
    clean = scrub.text(text)
    assert FAKE_KEY not in clean and KEY_SHAPED not in clean and "key=" in clean


def test_the_scrubber_cleans_nested_data_and_leaves_other_values_alone():
    scrub = ls.Scrubber(FAKE_KEY)
    data = {"a": [f"x {FAKE_KEY}", 3, None, {"b": FAKE_KEY}], "n": 1.5}
    assert scrub.obj(data) == {"a": ["x [REDACTED]", 3, None, {"b": "[REDACTED]"}], "n": 1.5}


def test_the_scrubber_without_a_key_still_catches_key_shaped_text():
    assert KEY_SHAPED not in ls.Scrubber(None).text(f"oops {KEY_SHAPED}")


def test_the_key_is_read_from_the_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f'GEMINI_API_KEY="{FAKE_KEY}"\nOTHER=1\n', encoding="utf-8")
    assert ls.load_api_key(env, environ={}) == FAKE_KEY


def test_the_env_file_wins_over_the_environment_and_the_environment_is_the_fallback(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"GEMINI_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    assert ls.load_api_key(env, environ={"GEMINI_API_KEY": "other"}) == FAKE_KEY
    assert ls.load_api_key(tmp_path / "missing.env", environ={"GEMINI_API_KEY": "from-env"}) == "from-env"


@pytest.mark.parametrize("content", ["", "GEMINI_API_KEY=\n", "OTHER=1\n", "GEMINI_API_KEY=   \n"])
def test_a_missing_or_empty_key_is_an_error_that_does_not_echo_anything(tmp_path, content):
    env = tmp_path / ".env"
    env.write_text(content, encoding="utf-8")
    with pytest.raises(ls.MissingKey) as error:
        ls.load_api_key(env, environ={})
    assert "GEMINI_API_KEY" in str(error.value) and FAKE_KEY not in str(error.value)


# ---- saved replies ----------------------------------------------------------------------------------------------

def test_a_reply_round_trips_through_the_file_including_a_function_call_and_bytes(tmp_path):
    store = ls.ReplyStore(tmp_path / "replies.jsonl", ls.Scrubber(FAKE_KEY))
    original = reply("Looks like a timeout.", call=("retry_payment", {"delay_minutes": 5}))
    original.candidates[0].content.parts[0].thought_signature = b"\x00\x01abc"  # type: ignore[index,union-attr]
    store.save("k1", original, {"model": "m", "prompt": "old", "seconds": 1.5})
    again = ls.ReplyStore(tmp_path / "replies.jsonl", ls.Scrubber(FAKE_KEY)).load("k1")
    assert again is not None
    assert again.text == "Looks like a timeout."
    assert again.function_calls[0].name == "retry_payment" and again.function_calls[0].args == {"delay_minutes": 5}
    assert again.usage_metadata.total_token_count == 120
    assert again.candidates[0].content.parts[0].thought_signature == b"\x00\x01abc"


def test_an_unknown_key_loads_nothing(tmp_path):
    assert ls.ReplyStore(tmp_path / "r.jsonl", ls.Scrubber(None)).load("nope") is None


def test_each_saved_line_records_the_key_model_prompt_tokens_and_time(tmp_path):
    store = ls.ReplyStore(tmp_path / "r.jsonl", ls.Scrubber(None))
    store.save("k", reply("x"), {"model": "gemini-3.5-flash-lite", "prompt": "old", "seconds": 2.0,
                                 "request_sha256": "abc"})
    line = json.loads((tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["key"] == "k" and line["model"] == "gemini-3.5-flash-lite" and line["prompt"] == "old"
    assert line["usage"] == {"prompt": 100, "output": 20, "total": 120}
    assert line["seconds"] == 2.0 and line["request_sha256"] == "abc" and "at" in line


def test_a_reply_that_echoes_the_key_is_saved_scrubbed(tmp_path):
    store = ls.ReplyStore(tmp_path / "r.jsonl", ls.Scrubber(FAKE_KEY))
    store.save("k", reply(f"my key is {FAKE_KEY}"), {"model": "m", "prompt": "old", "seconds": 1})
    saved = (tmp_path / "r.jsonl").read_text(encoding="utf-8")
    assert FAKE_KEY not in saved and "[REDACTED]" in saved


def test_a_half_written_last_line_is_ignored_on_load(tmp_path):
    store = ls.ReplyStore(tmp_path / "r.jsonl", ls.Scrubber(None))
    store.save("good", reply("x"), {"model": "m", "prompt": "old", "seconds": 1})
    with open(tmp_path / "r.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"key": "half", "response": {"cand')
    again = ls.ReplyStore(tmp_path / "r.jsonl", ls.Scrubber(None))
    assert again.load("good") is not None and again.load("half") is None


def test_the_run_log_appends_scrubbed_summaries(tmp_path):
    log = ls.RunLog(tmp_path / "runs.jsonl", ls.Scrubber(FAKE_KEY))
    log.append({"run": "a", "note": f"x {FAKE_KEY}"})
    log.append({"run": "b"})
    rows = log.read()
    assert [r["run"] for r in rows] == ["a", "b"] and FAKE_KEY not in json.dumps(rows)
