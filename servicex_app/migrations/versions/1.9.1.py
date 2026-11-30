"""Index the per-file progress log lines read by the Monitor page

Revision ID: v1_9_1
Revises: v1_9_0
Create Date: 2026-11-30 00:00:00.000000

"""

from alembic import op
from sqlalchemy import text

# revision identifiers, used by Alembic.
revision = "v1_9_1"
down_revision = "v1_9_0"
branch_labels = None
depends_on = None

STATS = "st_log_messages_file_id"


def _supports_expression_stats() -> bool:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return False
    return int(bind.execute(text("SHOW server_version_num")).scalar()) >= 140000


def upgrade():
    op.create_index(
        "ix_log_messages_file_progress",
        "log_messages",
        ["request_id", "timestamp"],
        unique=False,
        postgresql_where=text("(extra ->> 'file_id') IS NOT NULL"),
    )
    # Without statistics on the expression the planner ignores the partial index
    if _supports_expression_stats():
        op.execute(
            f"CREATE STATISTICS IF NOT EXISTS {STATS} "
            "ON ((extra ->> 'file_id')) FROM log_messages"
        )
        op.execute("ANALYZE log_messages")


def downgrade():
    if _supports_expression_stats():
        op.execute(f"DROP STATISTICS IF EXISTS {STATS}")
    op.drop_index("ix_log_messages_file_progress", table_name="log_messages")
