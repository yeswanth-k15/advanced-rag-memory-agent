
from groq import Groq

from app.core.config import settings


client = Groq(
    api_key=settings.GROQ_API_KEY,
)


def generate_answer(
    query: str,
    user_memories: list[str] | None = None,
    document_context: str = "",
) -> str:
    """Generate an answer using retrieved documents and user memory."""

    memory_context = "\n".join(
        f"- {item}" for item in (user_memories or [])
    )

    system_prompt = f"""
You are a helpful AI assistant.

Answer the user's question using the retrieved document context.
Use the user's saved preferences to personalize your response.

Retrieved document context:
{document_context or "No relevant documents were found."}

User memories:
{memory_context or "No saved preferences available."}

Rules:
- Do not invent facts from the documents.
- Follow the user's saved response preferences.
- If the documents do not contain the answer, say so.
"""

    response = client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": query,
            },
        ],
        temperature=0.2,
        max_tokens=1000,
    )

    return response.choices[0].message.content or ""
