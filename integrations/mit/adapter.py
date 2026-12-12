"""Adapter boundary for alternative tutoring engines (guide section 14).

A future MIT open-learning-ai-tutor adapter implements TutoringBackend so
it can be benchmarked against the independent baseline without touching
the user interface.
"""
from typing import Protocol

from core.tutor import BusinessStatisticsTutor


class TutoringBackend(Protocol):
    name: str

    def answer(self, question: str, passages: list[dict], mode: str,
               history: list[dict] | None) -> str: ...


class LocalTutorBackend:
    """The independent baseline tutor exposed through the common interface."""
    name = "local-baseline"

    def __init__(self, tutor: BusinessStatisticsTutor | None = None):
        self.tutor = tutor or BusinessStatisticsTutor()

    def answer(self, question, passages, mode="Explain", history=None):
        return self.tutor.answer(question, passages, mode, history)
