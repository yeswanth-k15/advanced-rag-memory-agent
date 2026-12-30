
from unittest.mock import Mock

import pytest

from app.services import llm_service


@pytest.mark.parametrize(
    "context",
    ["", "   ", "\n\t"],
)
def test_empty_context_returns_fallback_without_calling_groq(
    monkeypatch,
    context,
):
    mock_create = Mock()

    monkeypatch.setattr(
        llm_service.client.chat.completions,
        "create",
        mock_create,
    )

    result = llm_service.generate_answer(
        query="How does Kubernetes work?",
        user_memories=[],
        document_context=context,
    )

    assert result == llm_service.NO_CONTEXT_ANSWER
    mock_create.assert_not_called()


def test_non_empty_context_calls_groq(monkeypatch):
    mock_response = Mock()
    mock_response.choices = [
        Mock(
            message=Mock(
                content="RAG combines information retrieval and language generation."
            )
        )
    ]

    mock_create = Mock(return_value=mock_response)

    monkeypatch.setattr(
        llm_service.client.chat.completions,
        "create",
        mock_create,
    )

    result = llm_service.generate_answer(
        query="What does RAG combine?",
        user_memories=[],
        document_context=(
            "RAG combines information retrieval with language generation."
        ),
    )

    assert "information retrieval" in result
    mock_create.assert_called_once()
