
from groq import Groq

from app.core.config import settings


client = Groq(
    api_key=settings.GROQ_API_KEY,
)


NO_CONTEXT_ANSWER = (
    "I couldn't find relevant information in the provided "
    "document to answer this question."
)


def generate_answer(
    query: str,
    user_memories: list[str] | None = None,
    document_context: str = "",
) -> str:
    """Generate a document-grounded answer using Groq."""

    # Enforce document grounding before calling the LLM.
    if not document_context or not document_context.strip():
        return NO_CONTEXT_ANSWER

    memory_context = "\n".join(
        f"- {item}" for item in (user_memories or [])
    )

    system_prompt = f"""
You are a document-grounded AI assistant.

Answer the user's question using ONLY the retrieved document context.

Retrieved document context:
{document_context}

User memories:
{memory_context or "No saved preferences available."}

Rules:
- Use only information supported by the retrieved document context.
- Do not use general knowledge to fill gaps in the document.
- If the document does not contain enough information, say so.
- Never invent facts or claim that the document says something it does not.
- User memories may personalize response style, but must not be
  treated as factual evidence for document-related answers.
- Follow the user's saved response preferences when appropriate.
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
