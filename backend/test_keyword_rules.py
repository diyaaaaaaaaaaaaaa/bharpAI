"""
The two comparisons that use no model: keyword rules that name the cause, and a fixed order that ignores it.
Their results are saved and proven by test_rebuild_rules_first.py. Here: the rules are still the frozen ones.
"""
import keyword_rules

FROZEN_FINGERPRINT = "b09c843c16d547e0881e6946928353baf95cf0e978f821279369c640866782b0"


# ---- frozen ------------------------------------------------------------------------------------------------------

def test_the_keyword_rules_and_the_fixed_order_have_not_changed():
    assert keyword_rules.rules_fingerprint() == FROZEN_FINGERPRINT, (
        "keyword_rules.py changed. It was frozen before the test messages were written, so it must not be edited."
    )
