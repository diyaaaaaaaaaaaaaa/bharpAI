"""A person chooses the approval limit. Every change is a new row that can never be edited or deleted.

Every held action also keeps the limit that held it, or that the limit could not be read. An action that is held already
was held by the fixed limits of before: Rs 5,000 for a payment, Rs 300 for a discount.
"""
import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

WARNING = """
WARNING: going down from migration 0008 deletes the approval limit ({now}) and its whole history.
The limit becomes Rs 5,000 again. Retries and payment-method offers up to Rs 5,000 then run without asking you,
also those that are planned already. Going up again does not bring the history back. Only a backup does.
"""


def upgrade() -> None:
    op.create_table(
        "approval_limits",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column("old_rupees", sa.Integer),
        sa.Column("new_rupees", sa.Integer, nullable=False),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.clock_timestamp()),
        sa.CheckConstraint("new_rupees BETWEEN 0 AND 100000 AND old_rupees BETWEEN 0 AND 100000", "known_limits"),
        sa.CheckConstraint("old_rupees <> new_rupees", "a_change_changes_it"),
        sa.CheckConstraint("(id = 1) = (old_rupees IS NULL)", "only_the_first_has_no_old_limit"),
    )
    op.execute("""
        CREATE FUNCTION approval_limits_are_kept() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'the history of the approval limit can not be changed or deleted (%)', TG_OP
                USING ERRCODE = 'integrity_constraint_violation';
        END $$""")
    op.execute("""
        CREATE TRIGGER approval_limits_are_kept BEFORE UPDATE OR DELETE OR TRUNCATE ON approval_limits
        FOR EACH STATEMENT EXECUTE FUNCTION approval_limits_are_kept()""")
    op.execute("INSERT INTO approval_limits (new_rupees) VALUES (5000)")

    op.add_column("case_steps", sa.Column("held_because", sa.Text))
    op.add_column("case_steps", sa.Column("held_limit_paise", sa.BigInteger))
    op.execute("""
        UPDATE case_steps SET held_because = 'above_the_limit',
                              held_limit_paise = CASE cases.kind WHEN 'payment' THEN 500000 ELSE 30000 END
        FROM cases WHERE cases.id = case_steps.case_id AND case_steps.outcome = 'pending_approval'""")
    op.create_check_constraint("known_reason_to_hold", "case_steps",
                               "held_because IN ('above_the_limit', 'limit_not_read')")
    op.create_check_constraint("a_held_action_says_why", "case_steps",
                               "(COALESCE(outcome, '') = 'pending_approval') = (held_because IS NOT NULL)")
    # A limit that could not be read is never shown as a number.
    op.create_check_constraint("held_limit_only_if_it_was_read", "case_steps",
                               "(COALESCE(held_because, '') = 'above_the_limit') = (held_limit_paise IS NOT NULL)")
    op.create_check_constraint("held_limit_is_not_negative", "case_steps", "held_limit_paise >= 0")


def downgrade() -> None:
    now = op.get_bind().scalar(sa.text("SELECT new_rupees FROM approval_limits ORDER BY id DESC LIMIT 1"))
    print(WARNING.format(now="it can not be read" if now is None else f"now Rs {now:,}"), flush=True)
    for name in ("held_limit_is_not_negative", "held_limit_only_if_it_was_read", "a_held_action_says_why",
                 "known_reason_to_hold"):
        op.drop_constraint(name, "case_steps", type_="check")
    op.drop_column("case_steps", "held_limit_paise")
    op.drop_column("case_steps", "held_because")
    op.drop_table("approval_limits")
    op.execute("DROP FUNCTION approval_limits_are_kept()")
