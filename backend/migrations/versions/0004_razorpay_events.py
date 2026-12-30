"""Razorpay events: saved before they are answered. A case can be paid outside BharpAI, or in another currency."""
import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)
STATUSES = "'open', 'resolved', 'escalated', 'unresolved', 'pending_approval', 'error', 'needs_check'"
PROBLEMS = "'missing', 'zero', 'negative', 'not_a_number', 'too_many_decimals', 'too_large'"


def _allow(statuses: str, problems: str) -> None:
    op.drop_constraint("known_status", "cases", type_="check")
    op.create_check_constraint("known_status", "cases", f"status IN ({statuses})")
    op.drop_constraint("known_amount_problem", "cases", type_="check")
    op.create_check_constraint("known_amount_problem", "cases", f"amount_problem IN ({problems})")


def upgrade() -> None:
    _allow(STATUSES + ", 'paid_outside'", PROBLEMS + ", 'not_in_rupees'")
    op.create_table(
        "razorpay_events",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column("event_id", sa.Text, nullable=False),
        sa.Column("event_type", sa.Text, nullable=False),
        sa.Column("payment_id", sa.Text),
        sa.Column("order_id", sa.Text),
        sa.Column("happened_at", TIME),
        sa.Column("received_at", TIME, nullable=False, server_default=sa.func.now()),
        sa.Column("amount_paise", sa.BigInteger),
        sa.Column("currency", sa.Text),
        sa.Column("payment_method", sa.Text),
        sa.Column("reason", sa.Text),
        sa.Column("description", sa.Text),
        sa.Column("failed_at", TIME),
        sa.Column("handled_at", TIME),
        sa.Column("outcome", sa.Text),
        sa.UniqueConstraint("event_id", name="one_row_per_event_id"),
        sa.UniqueConstraint("payment_id", "event_type", name="one_event_of_a_type_per_payment"),
        sa.CheckConstraint(
            "event_type IN ('payment.failed', 'payment.authorized', 'payment.captured', 'order.paid')", "known_event"),
        sa.CheckConstraint("event_type <> 'payment.failed' OR payment_id IS NOT NULL", "a_failure_has_a_payment"),
        sa.CheckConstraint("num_nonnulls(payment_id, order_id) > 0", "about_a_payment_or_an_order"),
        sa.CheckConstraint(
            "event_type = 'payment.failed' OR"
            " num_nonnulls(amount_paise, currency, payment_method, reason, description, failed_at) = 0",
            "only_a_failure_has_details"),
        sa.CheckConstraint("(handled_at IS NULL) = (outcome IS NULL)", "handled_with_an_outcome"),
        sa.CheckConstraint(
            "length(event_id) <= 100 AND length(payment_id) <= 100 AND length(order_id) <= 100"
            " AND length(reason) <= 100 AND length(description) <= 1000", "short_text"),
    )
    op.create_index("razorpay_events_by_order", "razorpay_events", ["order_id"])
    op.create_index("razorpay_events_to_handle", "razorpay_events", ["id"],
                    postgresql_where=sa.text("handled_at IS NULL"))


def downgrade() -> None:
    op.drop_table("razorpay_events")
    op.execute("UPDATE cases SET status = 'unresolved' WHERE status = 'paid_outside'")       # closed, and stays closed
    op.execute("UPDATE cases SET amount_problem = 'not_a_number' WHERE amount_problem = 'not_in_rupees'")
    _allow(STATUSES, PROBLEMS)
