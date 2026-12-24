from app.ai.embedding import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks


from langchain_text_splitters import RecursiveCharacterTextSplitter


def main() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    path_texts = [path.read_text(encoding="utf-8") for path in paths]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap = 100
    )

    chunks = []

    for text in path_texts:
        chunks.extend(splitter.split_text(text))

    vectors = embed(texts=chunks, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT) 

    with SessionLocal.begin() as db:
        add_chunks(db, chunks, vectors)

    print(f"Проиндексировано {len(chunks)} документов")

if __name__ == "__main__":
    main()