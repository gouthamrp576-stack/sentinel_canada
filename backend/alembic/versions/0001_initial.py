"""Initial schema: all Sentinel tables + pgvector extension.

Revision ID: 0001
"""
from alembic import op

from backend.app import models  # noqa: F401
from backend.app.db import Base

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    Base.metadata.create_all(bind=bind)
    if bind.dialect.name == "postgresql":
        # HNSW index for fast cosine search over guide chunks
        op.execute("CREATE INDEX IF NOT EXISTS ix_guide_chunks_embedding ON guide_chunks "
                   "USING hnsw (embedding vector_cosine_ops)")


def downgrade() -> None:
    Base.metadata.drop_all(bind=op.get_bind())
