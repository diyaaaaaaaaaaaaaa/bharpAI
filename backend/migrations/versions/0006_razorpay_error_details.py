"""Three more fields of a failed payment: where Razorpay says that it failed. Older events have none."""
import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

NEW = ("error_code", "error_source", "error_step")
DETAILS = "amount_paise, currency, payment_method, reason, description, failed_at"


def _only_a_failure_has(details: str) -> None:
    op.drop_constraint("only_a_failure_has_details", "razorpay_events", type_="check")
    op.create_check_constraint("only_a_failure_has_details", "razorpay_events",
                               f"event_type = 'payment.failed' OR num_nonnulls({details}) = 0")


def upgrade() -> None:
    for name in NEW:
        op.add_column("razorpay_events", sa.Column(name, sa.Text))
    _only_a_failure_has(f"{DETAILS}, {', '.join(NEW)}")
    op.create_check_constraint("short_error_details", "razorpay_events",
                               " AND ".join(f"length({name}) <= 100" for name in NEW))


def downgrade() -> None:
    op.drop_constraint("short_error_details", "razorpay_events", type_="check")
    _only_a_failure_has(DETAILS)
    for name in NEW:
        op.drop_column("razorpay_events", name)
