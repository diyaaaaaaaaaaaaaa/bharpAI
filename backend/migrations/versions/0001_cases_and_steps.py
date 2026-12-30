"""The cases and case_steps tables, with the rules that make the database refuse bad data.

A migration is never edited after it was used: a change is a new migration.
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "cases",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("reference", sa.Text, nullable=False),
        sa.Column("customer_id", sa.Text, nullable=False),
        sa.Column("amount_paise", sa.BigInteger, nullable=False),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("close_reason", sa.Text, nullable=False),
        sa.Column("created_at", TIME, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TIME, nullable=False, server_default=sa.func.now()),
        sa.Column("gateway_response", sa.Text),
        sa.Column("customer_name", sa.Text),
        sa.Column("payment_method", sa.Text),
        sa.Column("failed_at", TIME),
        sa.Column("drop_off_stage", sa.Text),
        sa.Column("device_type", sa.Text),
        sa.Column("minutes_since_dropoff", sa.Integer),
        sa.Column("session_signal", sa.Text),
        sa.CheckConstraint("amount_paise > 0", "amount_is_positive"),
        sa.CheckConstraint("reference <> '' AND length(reference) <= 2000", "reference_is_given"),
        sa.CheckConstraint(
            "status IN ('open', 'resolved', 'escalated', 'unresolved', 'pending_approval', 'error')", "known_status"),
        sa.CheckConstraint("length(gateway_response) <= 2000 AND length(session_signal) <= 2000"
                           " AND length(drop_off_stage) <= 2000", "outside_text_is_short"),
        sa.CheckConstraint(
            "(kind = 'payment' AND num_nulls(gateway_response, customer_name, payment_method) = 0"
            " AND num_nonnulls(drop_off_stage, device_type, minutes_since_dropoff, session_signal) = 0)"
            " OR (kind = 'checkout' AND num_nonnulls(gateway_response, customer_name, payment_method, failed_at) = 0"
            " AND num_nulls(drop_off_stage, device_type, minutes_since_dropoff, session_signal) = 0)",
            "payment_or_checkout"),
    )
    op.create_index("cases_waiting_for_a_person", "cases", ["created_at"],
                    postgresql_where=sa.text("status IN ('pending_approval', 'escalated')"))
    op.create_table(
        "case_steps",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column("case_id", sa.BigInteger, sa.ForeignKey("cases.id"), nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("turn", sa.Integer, nullable=False),
        sa.Column("happened_at", TIME, nullable=False),
        sa.Column("decided_by", sa.Text),
        sa.Column("reasoning", sa.Text),
        sa.Column("reasoning_cut", sa.Boolean),
        sa.Column("action", sa.Text),
        sa.Column("input", JSONB),
        sa.Column("outcome", sa.Text),
        sa.Column("reason", sa.Text),
        sa.Column("result", JSONB),
        sa.Column("cause", sa.Text),
        sa.Column("cause_from", sa.Text),
        sa.Column("held_paise", sa.BigInteger),
        sa.Column("started_at", TIME),
        sa.Column("error_type", sa.Text),
        sa.UniqueConstraint("case_id", "position", name="one_step_per_position"),
        sa.CheckConstraint("position >= 1 AND turn >= 0", "counted_from_the_start"),
        # Each kind of step has its own fields, and no others.
        sa.CheckConstraint(
            "(kind = 'action' AND num_nulls(decided_by, action, outcome, reason) = 0"
            " AND num_nonnulls(reasoning, reasoning_cut, error_type) = 0)"
            " OR (kind = 'reasoning' AND num_nulls(decided_by, reasoning, reasoning_cut) = 0"
            " AND num_nonnulls(action, input, outcome, reason, result, cause, cause_from, held_paise, started_at,"
            " error_type) = 0)"
            " OR (kind = 'error' AND error_type IS NOT NULL"
            " AND num_nonnulls(decided_by, reasoning, reasoning_cut, action, input, outcome, reason, result, cause,"
            " cause_from, held_paise, started_at) = 0)",
            "fields_fit_the_kind"),
        sa.CheckConstraint("decided_by IN ('rule', 'model', 'system')", "known_decider"),
        sa.CheckConstraint(
            "outcome IN ('started', 'executed', 'blocked', 'pending_approval', 'invalid', 'skipped',"
            " 'message_not_sent', 'asked_again')", "known_outcome"),
        # An action has a result only if it ran, and it can only have run if it was saved as started first.
        sa.CheckConstraint("(outcome = 'executed') = (result IS NOT NULL)", "result_only_if_it_ran"),
        sa.CheckConstraint("(outcome IN ('started', 'executed')) = (started_at IS NOT NULL)", "started_before_it_ran"),
        sa.CheckConstraint("outcome NOT IN ('started', 'executed', 'blocked', 'pending_approval')"
                           " OR (input IS NOT NULL AND action <> '')", "judged_action_is_complete"),
        sa.CheckConstraint("(outcome = 'pending_approval') = (held_paise IS NOT NULL)", "held_amount_only_if_held"),
        sa.CheckConstraint("held_paise > 0", "held_amount_is_positive"),
        sa.CheckConstraint("(cause IS NULL) = (cause_from IS NULL)"
                           " AND cause_from IN ('code', 'keywords', 'model')", "cause_has_a_source"),
    )
    op.create_index("one_unfinished_action_per_case", "case_steps", ["case_id"], unique=True,
                    postgresql_where=sa.text("outcome = 'started'"))


def downgrade() -> None:
    op.drop_table("case_steps")
    op.drop_table("cases")
