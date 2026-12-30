"""Persist dispatch requests and serialize deletion with processing."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "6b1f47a942ce"
down_revision: str | Sequence[str] | None = "23b16c6ac5a3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "lectures", sa.Column("deleting", sa.Boolean(), server_default=sa.false(), nullable=False)
    )
    op.add_column("pipeline_runs", sa.Column("dispatch_input", JSONB()))
    op.add_column("pipeline_runs", sa.Column("dispatched_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    op.drop_column("pipeline_runs", "dispatched_at")
    op.drop_column("pipeline_runs", "dispatch_input")
    op.drop_column("lectures", "deleting")
