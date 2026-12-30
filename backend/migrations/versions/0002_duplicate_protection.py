"""Duplicate protection: one case per outside event, one key per action, one program per case.

Rows that were saved before this migration keep their data. They get a source of their own ("before_sources_<id>"),
because nobody recorded where they came from.
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

OLD = "'open', 'resolved', 'escalated', 'unresolved', 'pending_approval', 'error'"


def _statuses(allowed: str, waiting: str) -> None:
    op.drop_constraint("known_status", "cases", type_="check")
    op.create_check_constraint("known_status", "cases", f"status IN ({allowed})")
    op.drop_index("cases_waiting_for_a_person", "cases")
    op.create_index("cases_waiting_for_a_person", "cases", ["created_at"],
                    postgresql_where=sa.text(f"status IN ({waiting})"))


def upgrade() -> None:
    # 1. the same event twice
    op.add_column("cases", sa.Column("source", sa.Text))
    op.execute("UPDATE cases SET source = 'before_sources_' || id")
    op.alter_column("cases", "source", nullable=False)
    op.create_check_constraint("source_is_a_short_name", "cases", "source ~ '^[a-z0-9_]{1,50}$'")
    op.create_unique_constraint("one_case_per_event", "cases", ["source", "kind", "reference"])

    # 2. the same action twice
    op.add_column("cases", sa.Column("key_base", sa.Uuid, nullable=False, server_default=sa.func.gen_random_uuid()))
    op.add_column("case_steps", sa.Column("action_key", sa.Text))
    op.execute("""
        UPDATE case_steps SET action_key = numbered.key FROM (
            SELECT s.id, replace(c.key_base::text, '-', '') || '-'
                         || row_number() OVER (PARTITION BY s.case_id ORDER BY s.position) AS key
            FROM case_steps s JOIN cases c ON c.id = s.case_id WHERE s.started_at IS NOT NULL
        ) AS numbered WHERE numbered.id = case_steps.id""")
    op.create_unique_constraint("one_step_per_action_key", "case_steps", ["action_key"])
    op.create_check_constraint("key_before_it_ran", "case_steps",
                               "(started_at IS NULL) = (action_key IS NULL) AND action_key <> ''")
    _statuses(OLD + ", 'needs_check'", "'pending_approval', 'escalated', 'needs_check'")

    # 3. two programs at once
    op.add_column("cases", sa.Column("claimed_by", sa.Uuid))
    op.add_column("cases", sa.Column("claim_ends_at", sa.DateTime(timezone=True)))
    op.create_check_constraint("a_claim_always_ends", "cases", "(claimed_by IS NULL) = (claim_ends_at IS NULL)")


def downgrade() -> None:
    op.drop_constraint("a_claim_always_ends", "cases", type_="check")
    op.drop_column("cases", "claim_ends_at")
    op.drop_column("cases", "claimed_by")
    op.execute("UPDATE cases SET status = 'escalated' WHERE status = 'needs_check'")     # still waits for a person
    _statuses(OLD, "'pending_approval', 'escalated'")
    op.drop_constraint("key_before_it_ran", "case_steps", type_="check")
    op.drop_constraint("one_step_per_action_key", "case_steps", type_="unique")
    op.drop_column("case_steps", "action_key")
    op.drop_column("cases", "key_base")
    op.drop_constraint("one_case_per_event", "cases", type_="unique")
    op.drop_constraint("source_is_a_short_name", "cases", type_="check")
    op.drop_column("cases", "source")
