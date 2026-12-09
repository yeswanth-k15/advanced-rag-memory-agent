
import json
from pathlib import Path

from groq import Groq
from mem0 import Memory

from app.core.config import settings
from app.services.embedding_service import embeddings


MEMORY_DB_PATH = Path("data/mem0_qdrant")
MEMORY_DB_PATH.mkdir(parents=True, exist_ok=True)

groq_client = Groq(api_key=settings.GROQ_API_KEY)


def create_memory_service() -> Memory:
    config = {
        "llm": {
            "provider": "groq",
            "config": {
                "model": settings.GROQ_MODEL,
                "api_key": settings.GROQ_API_KEY,
                "temperature": 0.1,
                "max_tokens": 500,
            },
        },
        "embedder": {
            "provider": "langchain",
            "config": {
                "model": embeddings,
                "embedding_dims": 1024,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "user_memories",
                "embedding_model_dims": 1024,
                "path": str(MEMORY_DB_PATH),
            },
        },
    }

    return Memory.from_config(config)


memory = create_memory_service()


def extract_user_facts(message: str) -> list[str]:
    """Extract durable user preferences and facts from a message."""

    prompt = f"""
Extract useful, long-term facts about the user.

Rules:
- Preserve the exact meaning of the user's statements.
- Write complete, clear facts.
- Separate independent preferences into separate facts.
- Do not invent or assume information.
- Ignore one-time questions and coding tasks.

Examples:
Input: I work in Python and prefer brief, code-only responses.
Output:
[
    "Works with Python",
    "Prefers brief responses",
    "Prefers code-only responses"
]

Return only a valid JSON array of strings.
If no useful facts exist, return [].

User message:
{message}
"""

    response = groq_client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You extract accurate user facts. Never invent information.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=200,
    )

    content = response.choices[0].message.content or "[]"

    try:
        facts = json.loads(content)
    except json.JSONDecodeError:
        return []

    if not isinstance(facts, list):
        return []

    return [
        fact.strip()
        for fact in facts
        if isinstance(fact, str) and fact.strip()
    ]


def save_memory(user_id: str, message: str):
    """Extract and save unique long-term facts for a user."""

    facts = extract_user_facts(message)

    existing = get_user_memories(user_id)
    existing_facts = {
        item["memory"].strip().lower()
        for item in existing.get("results", [])
        if isinstance(item.get("memory"), str)
    }

    saved_results = []

    for fact in facts:
        if fact.lower() in existing_facts:
            continue

        result = memory.add(
            messages=[{"role": "user", "content": fact}],
            user_id=user_id,
            infer=False,
        )

        saved_results.append(result)
        existing_facts.add(fact.lower())

    return {"facts_extracted": facts, "saved": saved_results}


def get_user_memories(user_id: str):
    return memory.get_all(filters={"user_id": user_id})


def search_user_memories(user_id: str, query: str):
    return memory.search(
        query=query,
        filters={"user_id": user_id},
        top_k=5,
    )
