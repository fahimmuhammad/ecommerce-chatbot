import pytest


class FakeLLM:
    """Scripted stand-in for the LLM: returns queued replies and records every prompt."""

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def complete(self, system, user, temperature=0.0):
        self.calls.append({"system": system, "user": user})
        return self.replies.pop(0) if self.replies else "ok"


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture(scope="session")
def router():
    from shopbot.router import build_router

    return build_router()


@pytest.fixture(scope="session")
def faq_store():
    from shopbot.faq import FAQStore

    return FAQStore()
