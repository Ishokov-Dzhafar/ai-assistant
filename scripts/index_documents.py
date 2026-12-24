from app.ai.embedding import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks


def main() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    path_texts = [path.read_text(encoding="utf-8") for path in paths]
    vectors = embed(texts=path_texts, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT) 

    with SessionLocal.begin() as db:
        add_chunks(db, path_texts, vectors)

    print(f"Проиндексировано {len(paths)} документов")

if __name__ == "__main__":
    main()