
from pathlib import Path

from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import LocalFileStore, create_kv_docstore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.retrieval.vector_store import create_vector_store


PARENT_STORE_PATH = Path("data/parent_documents_clean")
PARENT_STORE_PATH.mkdir(parents=True, exist_ok=True)

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def create_parent_document_retriever(
    parent_chunk_size: int = 1000,
    child_chunk_size: int = 200,
    chunk_overlap: int = 20,
) -> ParentDocumentRetriever:

    vector_store = create_vector_store()

    byte_store = LocalFileStore(str(PARENT_STORE_PATH))
    document_store = create_kv_docstore(byte_store)

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )

    return ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=document_store,
        parent_splitter=parent_splitter,
        child_splitter=child_splitter,
        child_metadata_fields=["source"],
    )
