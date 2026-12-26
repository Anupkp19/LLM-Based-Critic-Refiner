"""Build one client per model role from settings."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from ..config import Settings
from .base import LLMClient

ROLES = ("refiner", "critic", "judge")


@dataclass(frozen=True)
class ModelRouter:
    """Which client each agent family uses.

    - refiner: the architect and the refiner (the authors)
    - critic: critics, red team and moderator (the reviewers)
    - judge: the blind evaluator, kept separate so it can be a different model
    """

    refiner: LLMClient
    critic: LLMClient
    judge: LLMClient

    def models(self) -> dict[str, str]:
        return {role: getattr(self, role).model for role in ROLES}


def build_router(settings: Settings) -> ModelRouter:
    if settings.provider == "mock":
        from .mock import MockClient

        return ModelRouter(
            refiner=MockClient("mock-refiner", seed=settings.seed),
            critic=MockClient("mock-critic", seed=settings.seed),
            judge=MockClient("mock-judge", seed=settings.seed),
        )

    from .openai_chat import LangChainOpenAIClient

    semaphore = asyncio.Semaphore(settings.max_concurrency)  # shared across roles: one rate budget
    cache: dict[str, LLMClient] = {}

    def client(model: str) -> LLMClient:
        if model not in cache:
            cache[model] = LangChainOpenAIClient(
                api_key=settings.api_key,
                model=model,
                semaphore=semaphore,
                timeout_s=settings.request_timeout_s,
                max_retries=settings.max_retries,
                base_url=settings.base_url,
                reasoning_effort=settings.reasoning_effort,
                use_temperature=settings.use_temperature,
                use_responses_api=settings.use_responses_api,
            )
        return cache[model]

    return ModelRouter(
        refiner=client(settings.refiner_model),
        critic=client(settings.critic_model),
        judge=client(settings.judge_model),
    )
