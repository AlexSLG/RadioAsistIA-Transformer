"""sprint 3: urgencia de estudios, modo de inferencia y notificaciones internas

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11 04:30:00
"""
from alembic import op
import sqlalchemy as sa


revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('studies', sa.Column('urgente', sa.Boolean(), server_default=sa.false(), nullable=False))
    op.add_column('studies', sa.Column('hallazgos_urgentes', sa.JSON(), nullable=True))
    op.add_column('studies', sa.Column('triaje', sa.JSON(), nullable=True))
    op.create_index(op.f('ix_studies_urgente'), 'studies', ['urgente'], unique=False)
    op.add_column('ai_analyses', sa.Column('inference_mode', sa.String(length=20), nullable=True))
    op.create_table('notifications',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('user_id', sa.Integer(), nullable=False),
    sa.Column('tipo', sa.String(length=40), nullable=False),
    sa.Column('titulo', sa.String(length=160), nullable=False),
    sa.Column('mensaje', sa.Text(), nullable=True),
    sa.Column('enlace', sa.String(length=200), nullable=True),
    sa.Column('leida', sa.Boolean(), server_default=sa.false(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], name=op.f('fk_notifications_user_id_users'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_notifications'))
    )
    op.create_index(op.f('ix_notifications_user_id'), 'notifications', ['user_id'], unique=False)
    op.create_index(op.f('ix_notifications_leida'), 'notifications', ['leida'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_notifications_leida'), table_name='notifications')
    op.drop_index(op.f('ix_notifications_user_id'), table_name='notifications')
    op.drop_table('notifications')
    op.drop_column('ai_analyses', 'inference_mode')
    op.drop_index(op.f('ix_studies_urgente'), table_name='studies')
    op.drop_column('studies', 'triaje')
    op.drop_column('studies', 'hallazgos_urgentes')
    op.drop_column('studies', 'urgente')
