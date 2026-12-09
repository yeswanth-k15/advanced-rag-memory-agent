
from fastapi.testclient import TestClient
from unittest.mock import patch

from main import app


client = TestClient(app)


def test_chat_endpoint_success():
    mock_result = {
        "answer": "```python\nprint('Hello')\n```",
        "retrieval_latency_ms": 120.5,
        "rerank_latency_ms": 45.2,
        "generation_latency_ms": 230.8,
        "total_latency_ms": 400.0,
    }

    with patch(
        "app.api.routes.process_chat",
        return_value=mock_result,
    ) as mock_process, patch(
        "app.api.routes.save_memory",
    ) as mock_save:

        response = client.post(
            "/api/chat",
            json={
                "query": "Write Python code",
                "user_id": "usr_test",
                "session_id": "session_test",
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == mock_result["answer"]
    assert data["user_id"] == "usr_test"
    assert data["session_id"] == "session_test"

    assert data["retrieval_latency_ms"] > 0
    assert data["rerank_latency_ms"] > 0
    assert data["generation_latency_ms"] > 0
    assert data["total_latency_ms"] > 0

    mock_process.assert_called_once()
    mock_save.assert_called_once_with(
        user_id="usr_test",
        message="Write Python code",
    )


def test_get_user_memories_success():
    mock_memories = {
        "results": [
            {
                "memory": "I prefer Python.",
                "user_id": "usr_test",
            }
        ]
    }

    with patch(
        "app.api.routes.get_user_memories",
        return_value=mock_memories,
    ) as mock_get:

        response = client.get(
            "/api/users/usr_test/memories"
        )

    assert response.status_code == 200
    assert response.json() == mock_memories

    mock_get.assert_called_once_with("usr_test")


def test_chat_endpoint_validation_error():
    response = client.post(
        "/api/chat",
        json={
            "query": "",
            "user_id": "usr_test",
            "session_id": "session_test",
        },
    )

    assert response.status_code == 422
