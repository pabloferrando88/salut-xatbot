import json
import os
import time

import chromadb
from openai import OpenAI

from config import (
    OPENAI_BASE_URL,
    OPENROUTER_API_KEY,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DATA_DIR,
    CHROMA_DIR,
    PAGES_FILE,
)


def get_openai_client() -> OpenAI:
    return OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENROUTER_API_KEY)


def chunk_text(text: str, title: str, url: str, date: str = "") -> list[dict]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    buf = ""
    buf_start = 0

    for i, para in enumerate(paragraphs):
        if len(buf) + len(para) < CHUNK_SIZE:
            buf = (buf + "\n\n" + para).strip()
        else:
            if buf:
                chunks.append({"text": buf, "title": title, "url": url, "date": date})
            buf = para
            # overlap: walk back paragraphs until we fill OVERLAP chars
            overlap_chars = 0
            j = i - 1
            while j >= 0 and overlap_chars < CHUNK_OVERLAP:
                overlap_chars += len(paragraphs[j]) + 2
                j -= 1
            if j + 1 < i:
                buf = "\n\n".join(paragraphs[j + 1 : i + 1])
            buf_start = i

    if buf:
        chunks.append({"text": buf, "title": title, "url": url, "date": date})

    return chunks


def embed_batch(client: OpenAI, texts: list[str], model: str) -> list[list[float]] | None:
    try:
        resp = client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in resp.data]
    except Exception as e:
        print(f"  Error embedding: {e}")
        return None


def _remove_index_pages(pages: list[dict]) -> list[dict]:
    urls = [p["url"] for p in pages]
    stripped: list[dict] = []
    removed = 0
    for p in pages:
        u = p["url"]
        if any(other.startswith(u + "/") for other in urls):
            print(f"  ╰ Descartada (pàgina índex): {u}")
            removed += 1
        else:
            stripped.append(p)
    if removed:
        print(f"  {removed} pàgines índex descartades")
    return stripped


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(PAGES_FILE):
        print(f"Executa primer el crawler: python crawler.py")
        return

    with open(PAGES_FILE, "r", encoding="utf-8") as f:
        pages = json.load(f)
    print(f"Carregades {len(pages)} pàgines")

    pages = _remove_index_pages(pages)
    print(f"Després de filtrar índex: {len(pages)} pàgines")

    all_chunks = []
    for p in pages:
        chunks = chunk_text(p["text"], p["title"], p["url"], p.get("date", ""))
        all_chunks.extend(chunks)
    print(f"Total chunks: {len(all_chunks)}")

    client = get_openai_client()

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_or_create_collection(
        name="canalsalut",
        metadata={"hnsw:space": "cosine"},
    )

    BATCH_SIZE = 16
    total = len(all_chunks)
    inserted = 0

    for start in range(0, total, BATCH_SIZE):
        batch = all_chunks[start : start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        ids = [f"chunk_{start + i}" for i in range(len(batch))]
        metadatas = [
            {"title": c["title"], "url": c["url"], "date": c.get("date", "")}
            for c in batch
        ]

        print(f"  Embedding batch {start // BATCH_SIZE + 1}/{(total + BATCH_SIZE - 1) // BATCH_SIZE}...")
        embeddings = embed_batch(client, texts, EMBEDDING_MODEL)
        if embeddings is None:
            print("  Retrying once after 5s...")
            time.sleep(5)
            embeddings = embed_batch(client, texts, EMBEDDING_MODEL)
            if embeddings is None:
                print("  Skipping batch")
                continue

        collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )
        inserted += len(batch)
        print(f"  → {inserted}/{total} chunks indexats")

    print(f"\nIndexació completada! {inserted} chunks a ChromaDB ({CHROMA_DIR})")


if __name__ == "__main__":
    main()
