"""A person approves or rejects a held action, or closes a case. The database lets only one decision per action win.

An action that is held already can be approved until 72 hours after it was held, as every other.
"""
import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)
OUTCOMES = ("'planned', 'started', 'executed', 'blocked', 'pending_approval', 'invalid', 'skipped', 'message_not_sent',"
            " 'asked_again'")
DECISIONS = "'approved', 'rejected', 'found_paid', 'found_not_paid', 'handled_outside'"
FIELDS = (
    "(kind = 'action' AND num_nulls(decided_by, action, outcome, reason) = 0"
    " AND num_nonnulls(reasoning, reasoning_cut, error_type) = 0)"
    " OR (kind = 'reasoning' AND num_nulls(decided_by, reasoning, reasoning_cut) = 0"
    " AND num_nonnulls(action, input, outcome, reason, result, cause, cause_from, held_paise, started_at,"
    " error_type) = 0)"
    " OR (kind = 'error' AND error_type IS NOT NULL"
    " AND num_nonnulls(decided_by, reasoning, reasoning_cut, action, input, outcome, reason, result, cause,"
    " cause_from, held_paise, started_at) = 0)")
DECISION = (
    " OR (kind = 'decision' AND num_nulls(decided_by, outcome, reason) = 0"
    " AND num_nonnulls(reasoning, reasoning_cut, error_type, action, input, result, cause, cause_from, held_paise,"
    " started_at, due_at, action_key, valid_until, approved_by) = 0)")


def _check(name: str, rule: str) -> None:
    op.drop_constraint(name, "case_steps", type_="check")
    op.create_check_constraint(name, "case_steps", rule)


def upgrade() -> None:
    op.add_column("case_steps", sa.Column("decides", sa.Integer))
    op.add_column("case_steps", sa.Column("approved_by", sa.Integer))
    op.add_column("case_steps", sa.Column("valid_until", TIME))
    op.execute("UPDATE case_steps SET valid_until = happened_at + interval '72 hours'"
               " WHERE outcome = 'pending_approval'")
    _check("fields_fit_the_kind", FIELDS + DECISION)
    _check("known_decider", "decided_by IN ('rule', 'model', 'system', 'person')")
    _check("known_outcome", f"outcome IN ({OUTCOMES}, {DECISIONS})")
    op.create_check_constraint("only_a_person_decides", "case_steps",
                               "(kind = 'decision') = (COALESCE(decided_by, '') = 'person')"
                               f" AND (kind = 'decision') = (COALESCE(outcome, '') IN ({DECISIONS}))")
    op.create_check_constraint("a_decision_names_the_held_action", "case_steps",
                               "(COALESCE(outcome, '') IN ('approved', 'rejected')) = (decides IS NOT NULL)")
    op.create_check_constraint("only_an_action_is_approved", "case_steps", "approved_by IS NULL OR kind = 'action'")
    # Approve twice, or approve and reject at the same moment: the second one is refused here.
    op.create_unique_constraint("one_decision_per_held_action", "case_steps", ["case_id", "decides"])
    op.create_unique_constraint("one_action_per_approval", "case_steps", ["case_id", "approved_by"])
    for column in ("decides", "approved_by"):
        op.create_foreign_key(f"{column}_a_step_of_the_same_case", "case_steps", "case_steps", ["case_id", column],
                              ["case_id", "position"])


def downgrade() -> None:
    # The older code cannot read a decision. An open case with one goes to a person, so nothing approved runs there.
    op.execute("""
        UPDATE cases SET status = 'needs_check', close_reason = 'a_person_had_decided_before_a_downgrade',
                         next_run_at = NULL, claimed_by = NULL, claim_ends_at = NULL
        WHERE status = 'open' AND id IN (SELECT case_id FROM case_steps WHERE kind = 'decision')""")
    for column in ("decides", "approved_by"):
        op.drop_constraint(f"{column}_a_step_of_the_same_case", "case_steps", type_="foreignkey")
    op.drop_constraint("one_action_per_approval", "case_steps", type_="unique")
    op.drop_constraint("one_decision_per_held_action", "case_steps", type_="unique")
    for name in ("only_an_action_is_approved", "a_decision_names_the_held_action", "only_a_person_decides"):
        op.drop_constraint(name, "case_steps", type_="check")
    op.execute("DELETE FROM case_steps WHERE kind = 'decision'")
    _check("known_outcome", f"outcome IN ({OUTCOMES})")
    _check("known_decider", "decided_by IN ('rule', 'model', 'system')")
    _check("fields_fit_the_kind", FIELDS)
    for name in ("valid_until", "approved_by", "decides"):
        op.drop_column("case_steps", name)
