"""query_log.tool_trace: the planner's tool calls for each query

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-30
"""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # IF NOT EXISTS: a database created from db/init.sql after this change already has the column.
    op.execute("ALTER TABLE query_log ADD COLUMN IF NOT EXISTS tool_trace JSONB")


def downgrade() -> None:
    op.execute("ALTER TABLE query_log DROP COLUMN IF EXISTS tool_trace")
