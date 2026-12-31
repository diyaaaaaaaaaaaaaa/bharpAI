"""Razorpay test mode: a fixed mode per case, one case per order, our payment links, and the outbox.

Cases that are already saved stay simulated. If an order has several of them, the first keeps the order, and the others
are closed.
"""
import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)
EVENTS = "'payment.failed', 'payment.authorized', 'payment.captured', 'order.paid'"


def _allow_events(kinds: str) -> None:
    op.drop_constraint("known_event", "razorpay_events", type_="check")
    op.create_check_constraint("known_event", "razorpay_events", f"event_type IN ({kinds})")


def upgrade() -> None:
    # 1. the mode of a case. It can never change
    op.add_column("cases", sa.Column("mode", sa.Text, nullable=False, server_default="simulated"))
    op.create_check_constraint("known_mode", "cases", "mode = 'simulated' OR"
                               " (mode = 'razorpay_test' AND source = 'razorpay' AND kind = 'payment')")
    op.execute("""
        CREATE FUNCTION refuse_a_new_mode() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'the mode of a case never changes' USING ERRCODE = 'check_violation';
        END $$""")
    op.execute("""
        CREATE TRIGGER the_mode_never_changes BEFORE UPDATE ON cases FOR EACH ROW
        WHEN (OLD.mode IS DISTINCT FROM NEW.mode) EXECUTE FUNCTION refuse_a_new_mode()""")

    # 2. one case per order. Until now the reference was the payment id
    op.add_column("razorpay_events", sa.Column("case_id", sa.BigInteger, sa.ForeignKey("cases.id")))
    op.execute("""
        UPDATE razorpay_events e SET case_id = first.case_id FROM (
            SELECT f.id, min(c.id) OVER (PARTITION BY COALESCE(f.order_id, f.payment_id)) AS case_id
            FROM razorpay_events f LEFT JOIN cases c ON c.source = 'razorpay' AND c.reference = f.payment_id
            WHERE f.event_type = 'payment.failed'
        ) AS first WHERE first.id = e.id""")
    op.execute("""
        UPDATE cases c SET status = 'unresolved', close_reason = 'another_case_has_the_same_order', next_run_at = NULL,
                           claimed_by = NULL, claim_ends_at = NULL
        FROM razorpay_events f WHERE c.source = 'razorpay' AND c.status = 'open' AND f.event_type = 'payment.failed'
            AND f.payment_id = c.reference AND f.case_id <> c.id""")
    op.execute("""
        UPDATE cases c SET reference = f.order_id FROM razorpay_events f WHERE c.source = 'razorpay'
            AND f.event_type = 'payment.failed' AND f.payment_id = c.reference AND f.case_id = c.id
            AND f.order_id IS NOT NULL""")

    # 3. news about our own links
    op.add_column("razorpay_events", sa.Column("link_id", sa.Text))
    op.add_column("razorpay_events", sa.Column("link_reference", sa.Text))
    op.create_check_constraint("short_link", "razorpay_events",
                               "length(link_id) <= 100 AND length(link_reference) <= 40")
    op.create_index("razorpay_events_by_case", "razorpay_events", ["case_id"])
    _allow_events(EVENTS + ", 'payment_link.paid'")

    # 4. the links we make
    op.create_table(
        "payment_links",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column("case_id", sa.BigInteger, sa.ForeignKey("cases.id")),
        sa.Column("reference", sa.Text, nullable=False),
        sa.Column("amount_paise", sa.BigInteger, nullable=False),
        sa.Column("state", sa.Text, nullable=False, server_default="creating"),
        sa.Column("link_id", sa.Text),
        sa.Column("url", sa.Text),
        sa.Column("order_id", sa.Text),
        sa.Column("created_at", TIME, nullable=False, server_default=sa.func.now()),
        sa.Column("look_at", TIME, nullable=False),
        sa.Column("looks", sa.Integer, nullable=False, server_default="0"),
        sa.UniqueConstraint("case_id", name="one_link_per_case"),
        sa.UniqueConstraint("reference", name="one_link_per_reference"),
        sa.UniqueConstraint("link_id", name="one_row_per_link"),
        sa.CheckConstraint("state IN ('creating', 'created', 'paid', 'cancelled', 'expired', 'refused', 'not_found')",
                           "known_state"),
        sa.CheckConstraint("state <> 'created' OR num_nonnulls(link_id, url) = 2", "a_link_has_an_address"),
        sa.CheckConstraint("amount_paise > 0 AND looks >= 0", "link_numbers"),
        sa.CheckConstraint("length(reference) BETWEEN 1 AND 40", "razorpay_allows_40_characters"),
    )
    op.create_index("payment_links_by_order", "payment_links", ["order_id"])

    # 5. the messages we would send. Nothing sends them
    op.create_table(
        "outbox",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column("case_id", sa.BigInteger, sa.ForeignKey("cases.id"), nullable=False),
        sa.Column("action_key", sa.Text, nullable=False),
        sa.Column("action", sa.Text, nullable=False),
        sa.Column("channel", sa.Text, nullable=False),
        sa.Column("message", sa.Text, nullable=False),
        sa.Column("saved_at", TIME, nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("action_key", name="one_message_per_action"),
        sa.UniqueConstraint("case_id", "action", name="one_message_of_a_kind_per_case"),
        sa.CheckConstraint("channel IN ('sms', 'whatsapp', 'email')", "known_channel"),
        sa.CheckConstraint("length(message) BETWEEN 1 AND 1000", "message_is_short"),
    )


def downgrade() -> None:
    op.drop_table("outbox")
    op.drop_table("payment_links")
    op.execute("DELETE FROM razorpay_events WHERE event_type = 'payment_link.paid'")
    _allow_events(EVENTS)
    # The older code would only pretend to act on a Razorpay case, so a person gets it.
    op.execute("""
        UPDATE cases SET status = 'needs_check', close_reason = 'it_was_in_razorpay_mode_before_a_downgrade',
                         next_run_at = NULL, claimed_by = NULL, claim_ends_at = NULL
        WHERE mode = 'razorpay_test' AND status = 'open'""")
    op.execute("""
        UPDATE cases c SET reference = f.payment_id FROM razorpay_events f WHERE c.source = 'razorpay'
            AND f.id = (SELECT min(id) FROM razorpay_events WHERE case_id = c.id AND event_type = 'payment.failed')""")
    op.drop_index("razorpay_events_by_case", "razorpay_events")
    op.drop_constraint("short_link", "razorpay_events", type_="check")
    for column in ("link_reference", "link_id", "case_id"):
        op.drop_column("razorpay_events", column)
    op.execute("DROP TRIGGER the_mode_never_changes ON cases")
    op.execute("DROP FUNCTION refuse_a_new_mode()")
    op.drop_constraint("known_mode", "cases", type_="check")
    op.drop_column("cases", "mode")
