import sys
import argparse
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
CHROMADB_PATH = "./chroma_db"
COLLECTION_NAME = "obsidian_vault"


def query(text: str, n_results: int = 5) -> None:
    print(f"Loading model...")
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    client = chromadb.PersistentClient(path=CHROMADB_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    vec = model.encode([text])[0].tolist()
    results = collection.query(query_embeddings=[vec], n_results=n_results)

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    print(f"\nTop {len(docs)} results for: \"{text}\"\n")
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
        print(f"{'─' * 60}")
        print(f"#{i}  [{dist:.4f}]  {meta['title']}")
        print(f"    {meta['path']}")
        if meta.get("tags"):
            print(f"    tags: {meta['tags']}")
        print()
        print(doc[:400])
        print()


def main():
    parser = argparse.ArgumentParser(description="Query the Obsidian vault embeddings")
    parser.add_argument("query", nargs="?", help="Search query")
    parser.add_argument("-n", "--results", type=int, default=5, help="Number of results (default: 5)")
    args = parser.parse_args()

    text = args.query
    if not text:
        text = input("Query: ").strip()
        if not text:
            sys.exit(1)

    query(text, n_results=args.results)


if __name__ == "__main__":
    main()
