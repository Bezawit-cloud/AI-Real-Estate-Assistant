import pytest

from app.agent.runtime import run_agent
from app.llm.fake import FakeLLMClient


def test_blank_conversation_id_is_rejected():
    with pytest.raises(ValueError, match="conversation_id"):
        run_agent(
            "  ",
            "Hello",
            client=FakeLLMClient([]),
            session_factory=lambda: None,
        )


def test_blank_user_message_is_rejected():
    with pytest.raises(ValueError, match="user_message"):
        run_agent(
            "conv",
            "   ",
            client=FakeLLMClient([]),
            session_factory=lambda: None,
        )


@pytest.mark.parametrize("max_iterations", [0, -1])
def test_invalid_max_iterations_is_rejected(max_iterations):
    with pytest.raises(ValueError, match="max_iterations"):
        run_agent(
            "conv",
            "Hello",
            client=FakeLLMClient([]),
            session_factory=lambda: None,
            max_iterations=max_iterations,
        )
