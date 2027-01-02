"""Track each model operation independently of publication."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0ba2e89ce42a"
down_revision: str | Sequence[str] | None = "6b1f47a942ce"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("usage_events", sa.Column("scope_id", sa.Uuid()))
    op.add_column("usage_events", sa.Column("purpose", sa.String(64)))
    op.add_column("usage_events", sa.Column("model", sa.String(100)))
    op.add_column("usage_events", sa.Column("attempt", sa.Integer()))
    op.add_column("usage_events", sa.Column("usage", JSONB()))
    op.add_column("usage_events", sa.Column("cost_known", sa.Boolean()))
    op.create_index("ix_usage_events_scope_id", "usage_events", ["scope_id"])


def downgrade() -> None:
    op.drop_index("ix_usage_events_scope_id", table_name="usage_events")
    for column in ("cost_known", "usage", "attempt", "model", "purpose", "scope_id"):
        op.drop_column("usage_events", column)
