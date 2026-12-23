"""
Phase 2, step A1: a seed makes the whole simulation repeatable.

The seed covers the generated dataset AND every simulated outcome (retry, message, alternate
method, reminder, discount, ad), for both agents. Three promises are tested:

1. With a seed, everything repeats exactly, and a case gets the same dice whichever order the
   cases run in (each draw depends only on seed + case + action + how many times it was drawn).
2. With NO seed, behaviour is exactly what it was before (checked against digests taken from the
   code before this change).
3. Discount codes never use the seed. They stay on the secure random generator, so a seed
   can never make a code guessable.
"""
import hashlib
import json
import random
from typing import Any

import pytest

import checkout_trigger
import generate_dataset
import messages
import sim
import tools
from checkout_trigger import CheckoutCase, CheckoutSession
from fake_llm import Call, FakeLLM, Turn, run_checkout, run_payment
from limits import DISCOUNT_CODE_LENGTH
from models import RecoveryCase, Transaction

CAUSES = ["insufficient_funds", "card_declined", "network_timeout", "bank_server_error", "weird"]
STAGES = ["browsing_cart", "shipping_details", "payment_details", "otp_verification"]


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _all_outcomes(n: int = 200) -> list[str]:
    """Every simulated action of both agents, n cases each, in a fixed order."""
    out = []
    for i in range(n):
        c = RecoveryCase(Transaction(f"T{i}", "C", 1000.0, CAUSES[i % 5]))
        out.append(tools.execute_tool("retry_payment", {"delay_minutes": 5}, c)["status"])
        message = {"channel": "sms", "template_id": "PAY_TRY_AGAIN", "message": "m"}
        out.append(tools.execute_tool("send_recovery_message", message, c)["status"])
        out.append(tools.execute_tool("offer_alt_method", {"methods": ["upi"]}, c)["status"])
        s = CheckoutCase(CheckoutSession(f"S{i}", "C", 1000.0, STAGES[i % 4], "mobile", 10))
        reminder = {"channel": "sms", "template_id": "CART_REMINDER", "message": "m"}
        out.append(checkout_trigger.execute_checkout_action("send_cart_reminder", reminder, s)["status"])
        discount = {"percent_off": 5, "code": "BH-X"}
        out.append(checkout_trigger.execute_checkout_action("offer_discount_code", discount, s)["status"])
        out.append(checkout_trigger.execute_checkout_action("send_retarget_ad", {"platform": "meta"}, s)["status"])
    return out


def _payment_cases(seed: int, count: int = 70) -> list[RecoveryCase]:
    return [RecoveryCase(Transaction(**r)) for r in generate_dataset.generate_batch(count, seed=seed)]


def _checkout_cases(seed: int, count: int = 40) -> list[CheckoutCase]:
    return [CheckoutCase(CheckoutSession(**r)) for r in checkout_trigger.generate_checkout_batch(count, seed=seed)]


PAYMENT_SCRIPT = [
    Turn(calls=[Call("send_recovery_message", {"channel": "sms", "template_id": "PAY_TRY_AGAIN"})]),
    Turn(calls=[Call("retry_payment", {"delay_minutes": 5})]),
    Turn(calls=[Call("offer_alt_method", {"methods": ["upi"]})]),
    Turn(calls=[Call("mark_unresolved", {"reason": "done"})]),
]
CHECKOUT_SCRIPT = [
    Turn(calls=[Call("send_cart_reminder", {"channel": "sms", "template_id": "CART_REMINDER"})]),
    Turn(calls=[Call("send_retarget_ad", {"platform": "meta"})]),
    Turn(calls=[Call("offer_discount_code", {"percent_off": 5})]),
    Turn(calls=[Call("mark_unresolved", {"reason": "done"})]),
]


def _run_payment_case(case: RecoveryCase) -> dict:
    run_payment(FakeLLM(list(PAYMENT_SCRIPT)), case)
    return {"id": case.transaction.transaction_id, "status": case.status, "history": case.history}


def _without_codes(history: list) -> list:
    # The last two characters of a masked discount code are random on purpose (never seeded).
    return [{**h, "result": {k: v for k, v in h["result"].items() if k != "code"}} for h in history]


def _run_checkout_case(case: CheckoutCase) -> dict:
    run_checkout(FakeLLM(list(CHECKOUT_SCRIPT)), case)
    return {"id": case.session.session_id, "status": case.status, "history": _without_codes(case.history)}


# ---- 2. no seed: exactly as before ---------------------------------------------------------

def test_there_is_no_seed_by_default():
    assert sim.current_seed() is None


def test_the_unseeded_payment_dataset_is_exactly_what_it_was_before():
    random.seed(2024)
    batch = [{k: v for k, v in r.items() if k != "created_at"} for r in generate_dataset.generate_batch(70)]
    assert _digest(batch) == "9bb348464ff55600"


def test_the_unseeded_checkout_dataset_is_exactly_what_it_was_before():
    random.seed(2024)
    assert _digest(checkout_trigger.generate_checkout_batch(40)) == "db08e375b7e0e5a0"


def test_the_unseeded_outcomes_of_every_action_are_exactly_what_they_were_before():
    random.seed(2024)
    assert _digest(_all_outcomes()) == "8f47ad272c7b71d7"


def test_an_unseeded_draw_is_the_global_random_number(monkeypatch):
    monkeypatch.setattr(random, "random", lambda: 0.123)
    assert sim.draw("payment", "T1", "retry_payment") == 0.123
    assert sim.draw("checkout", "S1", "send_retarget_ad") == 0.123


def test_leaving_a_seeded_block_goes_back_to_no_seed():
    with sim.seeded(5):
        assert sim.current_seed() == 5
        with sim.seeded(6):
            assert sim.current_seed() == 6
        assert sim.current_seed() == 5
    assert sim.current_seed() is None


def test_the_seed_is_put_back_even_if_the_block_fails():
    with pytest.raises(RuntimeError), sim.seeded(5):
        raise RuntimeError("boom")
    assert sim.current_seed() is None


@pytest.mark.parametrize("bad", [True, False, None, 1.5, "7", [1]])
def test_a_seed_must_be_a_whole_number(bad):
    with pytest.raises(ValueError, match="seed"), sim.seeded(bad):
        pass


# ---- 1. with a seed: everything repeats ------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 12345, 2**40])
def test_the_same_seed_gives_the_same_datasets(seed):
    assert generate_dataset.generate_batch(70, seed=seed) == generate_dataset.generate_batch(70, seed=seed)
    assert checkout_trigger.generate_checkout_batch(40, seed=seed) == checkout_trigger.generate_checkout_batch(
        40, seed=seed
    )


def test_different_seeds_give_different_datasets():
    assert generate_dataset.generate_batch(70, seed=1) != generate_dataset.generate_batch(70, seed=2)
    assert checkout_trigger.generate_checkout_batch(40, seed=1) != checkout_trigger.generate_checkout_batch(40, seed=2)


def test_a_seeded_dataset_has_no_clock_in_it():
    # created_at used the current time; with a seed it is fixed, or the batch could not repeat.
    first = generate_dataset.generate_batch(5, seed=9)
    assert [r["created_at"] for r in first] == [r["created_at"] for r in generate_dataset.generate_batch(5, seed=9)]


def test_a_seeded_dataset_does_not_touch_the_global_random_numbers():
    random.seed(77)
    expected = [random.random() for _ in range(5)]
    random.seed(77)
    generate_dataset.generate_batch(70, seed=3)
    checkout_trigger.generate_checkout_batch(40, seed=3)
    with sim.seeded(3):
        for i in range(50):
            sim.draw("payment", f"T{i}", "retry_payment")
    assert [random.random() for _ in range(5)] == expected


def test_seeded_draws_are_numbers_from_zero_up_to_but_not_including_one():
    with sim.seeded(4):
        values = [sim.draw("payment", f"T{i}", "retry_payment") for i in range(2000)]
    assert all(0.0 <= v < 1.0 for v in values)
    assert 0.46 < sum(values) / len(values) < 0.54
    assert 0.26 < sum(v < 0.3 for v in values) / len(values) < 0.34


def test_the_same_seed_gives_the_same_draws_and_another_seed_does_not():
    def draws(seed):
        with sim.seeded(seed):
            return [sim.draw("payment", "T1", "retry_payment") for _ in range(10)]

    assert draws(1) == draws(1)
    assert draws(1) != draws(2)


def test_repeated_draws_for_one_case_and_action_differ_but_a_new_run_starts_over():
    with sim.seeded(8):
        first = [sim.draw("payment", "T1", "retry_payment") for _ in range(5)]
    assert len(set(first)) == 5
    with sim.seeded(8):
        assert [sim.draw("payment", "T1", "retry_payment") for _ in range(5)] == first


def test_each_action_each_case_and_each_agent_has_its_own_dice():
    with sim.seeded(8):
        values = {
            sim.draw("payment", "X1", "retry_payment"),
            sim.draw("payment", "X1", "offer_alt_method"),
            sim.draw("payment", "X2", "retry_payment"),
            sim.draw("checkout", "X1", "retry_payment"),
        }
    assert len(values) == 4


def test_a_draw_for_one_case_never_changes_the_dice_of_another():
    with sim.seeded(8):
        alone = [sim.draw("payment", "T1", "retry_payment") for _ in range(3)]
    with sim.seeded(8):
        sim.draw("payment", "T2", "retry_payment")
        sim.draw("payment", "T3", "offer_alt_method")
        mixed = [sim.draw("payment", "T1", "retry_payment") for _ in range(3)]
    assert alone == mixed


def test_every_simulated_outcome_of_both_agents_repeats_with_the_same_seed():
    def run(seed):
        with sim.seeded(seed):
            return _all_outcomes()

    assert run(11) == run(11)
    assert run(11) != run(12)
    kinds = {"succeeded", "failed", "payment_completed", "sent_no_response", "offered_no_response",
             "checkout_completed", "queued_no_response"}
    assert set(run(11)) == kinds      # every kind of outcome of both agents actually showed up


def test_the_whole_pipeline_repeats_for_both_agents():
    def pipeline(seed):
        with sim.seeded(seed):
            return (
                [_run_payment_case(c) for c in _payment_cases(seed)],
                [_run_checkout_case(c) for c in _checkout_cases(seed)],
            )

    assert pipeline(21) == pipeline(21)
    assert pipeline(21) != pipeline(22)


def test_running_the_cases_in_a_different_order_gives_the_same_result_for_each_case():
    def results(cases, run, seed, order):
        with sim.seeded(seed):
            done = {}
            for index in order:
                r = run(cases[index])
                done[r["id"]] = r
            return done

    for make, run in ((_payment_cases, _run_payment_case), (_checkout_cases, _run_checkout_case)):
        n = 60
        forward = results(make(5, n), run, 5, list(range(n)))
        backward = results(make(5, n), run, 5, list(reversed(range(n))))
        shuffled_order = list(range(n))
        random.Random(1).shuffle(shuffled_order)
        shuffled = results(make(5, n), run, 5, shuffled_order)
        assert forward == backward == shuffled
        assert len({r["status"] for r in forward.values()}) >= 2      # not all the same by accident


def test_the_same_case_gets_the_same_luck_in_two_separate_runs():
    # this is what lets two strategies be compared case by case
    with sim.seeded(30):
        a = _run_payment_case(_payment_cases(30, 10)[3])
    with sim.seeded(30):
        _run_payment_case(_payment_cases(30, 10)[0])           # a different case first changes nothing
        b = _run_payment_case(_payment_cases(30, 10)[3])
    assert a == b


# ---- 3. discount codes never use the seed -------------------------------------------------------

def test_discount_code_generation_does_not_use_the_seed_or_the_simulation_random_numbers(monkeypatch):
    assert not hasattr(messages, "random") and not hasattr(messages, "sim")

    def forbidden(*a, **k):
        raise AssertionError("a discount code must not use the simulation random numbers")

    monkeypatch.setattr(random, "random", forbidden)
    monkeypatch.setattr(random, "choice", forbidden)
    monkeypatch.setattr(sim, "draw", forbidden)
    with sim.seeded(99):
        assert messages.new_discount_code().startswith("BH-")


def test_discount_codes_come_from_the_secure_generator(monkeypatch):
    calls = []
    real = messages.secrets.choice
    def counting(alphabet: Any) -> str:
        calls.append(1)
        return real(alphabet)

    monkeypatch.setattr(messages.secrets, "choice", counting)
    with sim.seeded(99):
        messages.new_discount_code()
    assert len(calls) == DISCOUNT_CODE_LENGTH


def test_the_same_seed_never_gives_the_same_discount_code_twice():
    def codes():
        with sim.seeded(99):
            return [messages.new_discount_code() for _ in range(20)]

    first, second = codes(), codes()
    assert len(set(first)) == 20 and len(set(second)) == 20
    assert not set(first) & set(second)


def test_discount_codes_made_inside_a_seeded_run_differ_between_runs():
    seen = []
    real = messages.new_discount_code

    def spy():
        code = real()
        seen.append(code)
        return code

    def run():
        case = CheckoutCase(CheckoutSession("S1", "C", 1000.0, "payment_details", "mobile", 10))
        script = [
            Turn(calls=[Call("offer_discount_code", {"percent_off": 5})]),
            Turn(calls=[Call("mark_unresolved", {"reason": "done"})]),
        ]
        with sim.seeded(5):
            run_checkout(FakeLLM(script), case)

    messages_module: Any = messages
    original = messages_module.new_discount_code
    messages_module.new_discount_code = spy
    try:
        run()
        run()
    finally:
        messages_module.new_discount_code = original
    assert len(seen) == 2 and seen[0] != seen[1]
