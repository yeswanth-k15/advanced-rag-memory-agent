from app.ingestion.chunker import create_parent_child_chunks


def test_chunker_creates_parent_and_child_documents():
    text = (
        "Introduction to RAG. "
        "RAG combines information retrieval with language generation. "
        "Practice Questions. "
        "What does RAG combine?"
    )

    parents, children = create_parent_child_chunks(
        text=text,
        source="test.pdf",
    )

    assert len(parents) >= 1
    assert len(children) >= 1

    for doc in parents + children:
        assert "parent_id" in doc.metadata
        assert doc.metadata["source"] == "test.pdf"


def test_child_documents_have_valid_parent_ids():
    text = (
        "Introduction to RAG. "
        "RAG combines retrieval and generation. "
        "Practice Questions. "
        "What does RAG combine?"
    )

    parents, children = create_parent_child_chunks(
        text=text,
        source="test.pdf",
    )

    valid_parent_ids = {
        doc.metadata["parent_id"]
        for doc in parents
    }

    for child in children:
        assert child.metadata["parent_id"] in valid_parent_ids

def test_practice_question_chunks_are_classified():
    text = (
        "Practice Questions\n"
        "1. What two capabilities does RAG combine?\n"
        "2. What is the difference between dense retrieval and BM25?"
    )

    parents, children = create_parent_child_chunks(
        text=text,
        source="test.pdf",
    )

    practice_chunks = [
        doc for doc in children
        if "Practice Questions" in doc.page_content
    ]

    assert practice_chunks
    assert all(
        doc.metadata["section_type"] == "practice_questions"
        for doc in practice_chunks
    )


def test_normal_content_chunks_are_classified():
    text = (
        "Introduction to RAG\n"
        "RAG combines information retrieval with language generation."
    )

    parents, children = create_parent_child_chunks(
        text=text,
        source="test.pdf",
    )

    assert children
    assert all(
        doc.metadata["section_type"] == "content"
        for doc in children
    )