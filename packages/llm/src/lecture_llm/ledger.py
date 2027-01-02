"""Record one model operation independently of the transaction publishing its output."""

import uuid
from dataclasses import dataclass

from sqlalchemy import insert, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from lecture_core.models import UsageEvent, UsageKind
from lecture_llm.agents import Usage
from lecture_llm.pricing import text_cost_usd


@dataclass(frozen=True)
class UsageLedger:
    maker: async_sessionmaker[AsyncSession]
    scope_id: uuid.UUID
    user_id: uuid.UUID | None
    model: str
    attempt: int = 1

    async def start(self, purpose: str) -> uuid.UUID:
        """Leave an explicit unknown entry if the worker or stream stops during the call."""
        operation_id = uuid.uuid4()
        async with self.maker() as session, session.begin():
            await session.execute(
                insert(UsageEvent).values(
                    id=operation_id,
                    scope_id=self.scope_id,
                    user_id=self.user_id,
                    kind=UsageKind.LLM,
                    purpose=purpose,
                    model=self.model,
                    attempt=self.attempt,
                    cost_known=False,
                )
            )
        return operation_id

    async def settle(self, operation_id: uuid.UUID, usage: Usage) -> None:
        """Repeated delivery of a result can only settle the original row once."""
        cost = text_cost_usd(self.model, usage.input_tokens, usage.output_tokens)
        async with self.maker() as session, session.begin():
            await session.execute(
                update(UsageEvent)
                .where(
                    UsageEvent.id == operation_id,
                    UsageEvent.scope_id == self.scope_id,
                    UsageEvent.usage.is_(None),
                )
                .values(usage=usage.model_dump(), cost_known=cost is not None, cost_usd=cost or 0.0)
            )
