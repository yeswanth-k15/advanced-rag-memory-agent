
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_parent_child_chunks(
    text: str,
    source: str,
    parent_chunk_size: int = 1000,
    child_chunk_size: int = 200,
    chunk_overlap: int = 20,
) -> tuple[list[Document], list[Document]]:

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=20,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    parent_texts = parent_splitter.split_text(text)

    parent_documents = []
    child_documents = []

    for parent_id, parent_text in enumerate(parent_texts):
        parent_doc = Document(
            page_content=parent_text,
            metadata={
                "parent_id": str(parent_id),
                "source": source,
            },
        )

        parent_documents.append(parent_doc)

        child_texts = child_splitter.split_text(parent_text)

        for child_text in child_texts:
            child_doc = Document(
                page_content=child_text,
                metadata={
                    "parent_id": str(parent_id),
                    "source": source,
                },
            )

            child_documents.append(child_doc)

    return parent_documents, child_documents
