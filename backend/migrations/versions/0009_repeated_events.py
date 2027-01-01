"""How often Razorpay sent the same news again, and when it last did. Repeats from before are not known."""
import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("razorpay_events", sa.Column("repeats", sa.Integer, nullable=False, server_default="0"))
    op.add_column("razorpay_events", sa.Column("last_repeat_at", sa.DateTime(timezone=True)))
    op.create_check_constraint("repeats_with_a_time", "razorpay_events",
                               "repeats >= 0 AND (repeats = 0) = (last_repeat_at IS NULL)")


def downgrade() -> None:
    op.drop_constraint("repeats_with_a_time", "razorpay_events", type_="check")
    op.drop_column("razorpay_events", "last_repeat_at")
    op.drop_column("razorpay_events", "repeats")
