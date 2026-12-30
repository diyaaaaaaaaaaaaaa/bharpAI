"""Background jobs: a next job for every open case, planned waits, unusable amounts, and a Gemini call count.

Open cases that were saved before this migration, and that no program holds, get a job right away.
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)
OUTCOMES = ("'started', 'executed', 'blocked', 'pending_approval', 'invalid', 'skipped', 'message_not_sent',"
            " 'asked_again'")


def _outcomes(allowed: str, complete: str, unfinished: str) -> None:
    op.drop_constraint("known_outcome", "case_steps", type_="check")
    op.create_check_constraint("known_outcome", "case_steps", f"outcome IN ({allowed})")
    op.drop_constraint("judged_action_is_complete", "case_steps", type_="check")
    op.create_check_constraint("judged_action_is_complete", "case_steps",
                               f"outcome NOT IN ({complete}) OR (input IS NOT NULL AND action <> '')")
    op.drop_index("one_unfinished_action_per_case", "case_steps")
    op.create_index("one_unfinished_action_per_case", "case_steps", ["case_id"], unique=True,
                    postgresql_where=sa.text(f"outcome IN ({unfinished})"))


def upgrade() -> None:
    # 1. the next job of a case
    op.add_column("cases", sa.Column("next_run_at", TIME))
    op.add_column("cases", sa.Column("tries", sa.Integer, nullable=False, server_default="0"))
    op.execute("UPDATE cases SET next_run_at = now() WHERE status = 'open' AND claimed_by IS NULL")
    op.create_check_constraint("tries_are_counted", "cases", "tries >= 0")
    op.create_check_constraint("an_open_case_has_a_job_or_a_worker", "cases",
                               "status <> 'open' OR num_nonnulls(claimed_by, next_run_at) = 1")
    op.create_index("cases_to_work_on", "cases", [sa.text("COALESCE(claim_ends_at, next_run_at)")],
                    postgresql_where=sa.text("status = 'open'"))

    # 2. an action that waits for its time
    op.add_column("case_steps", sa.Column("due_at", TIME))
    _outcomes("'planned', " + OUTCOMES, "'planned', 'started', 'executed', 'blocked', 'pending_approval'",
              "'planned', 'started'")
    op.create_check_constraint("a_planned_action_has_a_time", "case_steps",
                               "outcome <> 'planned' OR due_at IS NOT NULL")

    # 3. a case with an amount that cannot be used. It is saved for a person, and it can never be open
    op.alter_column("cases", "amount_paise", nullable=True)
    op.add_column("cases", sa.Column("amount_problem", sa.Text))
    op.create_check_constraint("amount_or_problem", "cases", "num_nonnulls(amount_paise, amount_problem) = 1")
    op.create_check_constraint("known_amount_problem", "cases",
                               "amount_problem IN ('missing', 'zero', 'negative', 'not_a_number', 'too_many_decimals',"
                               " 'too_large')")
    op.create_check_constraint("no_work_without_an_amount", "cases",
                               "amount_problem IS NULL OR status NOT IN ('open', 'pending_approval')")

    # 4. every request to Gemini, counted before it is sent, for all workers together
    op.create_table("gemini_calls", sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
                    sa.Column("send_at", TIME, nullable=False))
    op.create_index("gemini_calls_by_time", "gemini_calls", ["send_at"])


def downgrade() -> None:
    op.drop_table("gemini_calls")
    # The older tables have no place for these two: a planned action (it never ran), a case without an amount.
    op.execute("DELETE FROM case_steps WHERE outcome = 'planned'")
    op.execute("DELETE FROM cases WHERE amount_paise IS NULL")
    op.drop_constraint("no_work_without_an_amount", "cases", type_="check")
    op.drop_constraint("known_amount_problem", "cases", type_="check")
    op.drop_constraint("amount_or_problem", "cases", type_="check")
    op.drop_column("cases", "amount_problem")
    op.alter_column("cases", "amount_paise", nullable=False)
    op.drop_constraint("a_planned_action_has_a_time", "case_steps", type_="check")
    _outcomes(OUTCOMES, "'started', 'executed', 'blocked', 'pending_approval'", "'started'")
    op.drop_column("case_steps", "due_at")
    op.drop_index("cases_to_work_on", "cases")
    op.drop_constraint("an_open_case_has_a_job_or_a_worker", "cases", type_="check")
    op.drop_constraint("tries_are_counted", "cases", type_="check")
    op.drop_column("cases", "tries")
    op.drop_column("cases", "next_run_at")
