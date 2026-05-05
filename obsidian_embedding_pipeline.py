from pathlib import Path
import sys
import gc
import time
import frontmatter
import re
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib

class ObsidianEmbeddingPipeline:

    def __init__(self, vault_path: Path, model=None, excluded=None, chromadb_path: str = "./chroma_db"):
        self.vault_path = Path(vault_path)
        self.model = model or MODEL
        self.EXCLUDED = excluded or EXCLUDED
        self.chroma_client = chromadb.PersistentClient(path=chromadb_path)
        self.chroma_collection = self.chroma_client.get_or_create_collection(
            name="obsidian_vault",
            metadata={"hnsw:space": "cosine"}  # cosine similarity for text
        )

    def run(self):
        # Placeholder for the actual embedding pipeline logic
        print(f"Running embedding pipeline for vault at: {self.vault_path}")
        # Here you would add the logic to read notes, generate embeddings, and store them as needed.

    def iter_notes(self):
        for md_file in self.vault_path.rglob("*.md"):
            if not any(part in self.EXCLUDED for part in md_file.parts):
                yield md_file

    def parse_note(self, path: Path) -> dict:
        try:
            post = frontmatter.load(str(path))
            body = post.content
            metadata = dict(post.metadata)
        except Exception:
            raw = self._parse_note_lenient(path)
            body = raw["body"]
            metadata = raw["metadata"]
        return {
            "metadata": metadata,
            "body": self._strip_data_uris(body),
            "title": path.stem,
            "rel_path": str(path.relative_to(self.vault_path)),
        }

    @staticmethod
    def _strip_data_uris(text: str) -> str:
        return re.sub(r'\(data:[^)]{20,}\)', '(embedded-image)', text)

    def _parse_note_lenient(self, path: Path) -> dict:
        text = path.read_text(encoding="utf-8")
        metadata = {}
        body = text
        if text.startswith("---"):
            end = text.find("\n---", 3)
            if end != -1:
                fm_text = text[3:end].strip()
                body = text[end + 4:].strip()
                for line in fm_text.splitlines():
                    if ":" in line:
                        key, _, value = line.partition(":")
                        metadata[key.strip()] = value.strip()
        return {
            "metadata": metadata,
            "body": body,
            "title": path.stem,
            "rel_path": str(path.relative_to(self.vault_path)),
        }

    def chunk_note(self, note: dict, max_tokens: int = 400) -> list[dict]:
        body = note["body"]
        title = note["title"]
        
        # Rough token estimate (works well enough without a tokenizer)
        word_count = len(body.split())
        
        if word_count < 150:
            # Short atomic note — single chunk
            chunks = [self.make_chunk(note, body, section=None)]
        else:
            # Split on H2/H3 headings
            sections = re.split(r'\n(?=#{2,3} )', body)
            chunks = []
            for section in sections:
                heading = section.splitlines()[0] if section.splitlines() else None
                section_words = len(section.split())
                if section_words < max_tokens:
                    chunks.append(self.make_chunk(note, section, section=heading))
                else:
                    chunks.extend(self.sliding_window(note, section, max_tokens, section_heading=heading))

        for i, chunk in enumerate(chunks):
            chunk["metadata"]["chunk_index"] = i
        return chunks

    def make_chunk(self, note: dict, content: str, section: str | None = None) -> dict:
        # Prepend context so the embedding "knows" where it lives
        context_header = f"Title: {note['title']}\n"
        if tags := note["metadata"].get("tags"):
            context_header += f"Tags: {' '.join(tags)}\n"
        if section:
            context_header += f"Section: {section.splitlines()[0]}\n"
        
        return {
            "text": context_header + "\n" + content.strip(),
            "metadata": {
                "title": note["title"],
                "path": note["rel_path"],
                "tags": ",".join(note["metadata"].get("tags") or []),
                "section": section or "",
            }
        }

    def sliding_window(self, note, text, max_tokens, overlap=50, section_heading=None):
        words = text.split()
        chunks = []
        start = 0
        while start < len(words):
            end = start + max_tokens
            chunk_text = " ".join(words[start:end])
            chunk = self.make_chunk(note, chunk_text, section=section_heading)
            chunk["metadata"]["chunk_index"] = start  # word-offset for stable unique ID
            chunks.append(chunk)
            start += max_tokens - overlap
        return chunks
    
    def embed_chunks(self,chunks: list[dict]) -> list[dict]:
        texts = [c["text"] for c in chunks]
        vectors = self.model.encode(texts, batch_size=32, show_progress_bar=True)
        for chunk, vec in zip(chunks, vectors):
            chunk["embedding"] = vec.tolist()
        return chunks

    def upsert_chunks(self, chunks: list[dict]):
        self.chroma_collection.upsert(
            ids=[self.make_id(c) for c in chunks],
            embeddings=[c["embedding"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )

    def make_id(self, chunk: dict) -> str:
        # Stable ID based on path + section + chunk_index so re-runs are idempotent
        key = (
            f"{chunk['metadata']['path']}"
            f"::{chunk['metadata'].get('section', '')}"
            f"::{chunk['metadata'].get('chunk_index', '')}"
        )
        return hashlib.md5(key.encode()).hexdigest()
    
    def build_index(self, watermark_path: Path | None = None):
        for note_path in self.iter_notes():
            print(f"Processing: {note_path.name}")
            note = self.parse_note(note_path)
            print(f"  Parsed. Chunking...")
            chunks = self.chunk_note(note)
            print(f"  {len(chunks)} chunks. Embedding...")
            chunks = self.embed_chunks(chunks)
            print(f"  Upserting...")
            self.upsert_chunks(chunks)
            del chunks
            gc.collect()
        if watermark_path:
            watermark_path.write_text(str(time.time()))
        print("Done.")

    def _delete_removed_notes(self):
        result = self.chroma_collection.get(include=["metadatas"])
        if not result["ids"]:
            return
        indexed_paths = {m["path"] for m in result["metadatas"]}
        current_paths = {str(p.relative_to(self.vault_path)) for p in self.iter_notes()}
        removed = indexed_paths - current_paths
        for path in removed:
            stale = self.chroma_collection.get(where={"path": path}, include=[])
            if stale["ids"]:
                self.chroma_collection.delete(ids=stale["ids"])
                print(f"  Removed {len(stale['ids'])} chunk(s) for deleted note: {path}")

    def incremental_run(self, watermark_path: Path):
        last_run = 0.0
        if watermark_path.exists():
            try:
                last_run = float(watermark_path.read_text().strip())
            except ValueError:
                pass

        run_start = time.time()
        changed = 0
        for note_path in self.iter_notes():
            if note_path.stat().st_mtime > last_run:
                print(f"Updating: {note_path.name}")
                note = self.parse_note(note_path)
                chunks = self.chunk_note(note)
                chunks = self.embed_chunks(chunks)
                self.upsert_chunks(chunks)
                del chunks
                gc.collect()
                changed += 1

        print(f"Updated {changed} note(s).")
        self._delete_removed_notes()
        watermark_path.write_text(str(run_start))
        print(f"Watermark updated to {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(run_start))}.")

EXCLUDED = {".obsidian", ".smart-env", ".trash"}
WATERMARK_PATH = Path("./pipeline_last_run")

def main():
    import argparse
    from agent.config import load_config

    parser = argparse.ArgumentParser(description="Embed Obsidian vault into ChromaDB")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    model = SentenceTransformer(config.embedding.model, trust_remote_code=True)

    pipeline = ObsidianEmbeddingPipeline(
        vault_path=Path(config.vault.path),
        model=model,
        excluded=EXCLUDED,
        chromadb_path=config.chromadb.path,
    )
    if WATERMARK_PATH.exists():
        print("Watermark found — running incremental update.")
        pipeline.incremental_run(WATERMARK_PATH)
    else:
        print("No watermark — running full index build.")
        pipeline.build_index(watermark_path=WATERMARK_PATH)

if __name__ == "__main__":
    main()
    sys.exit(0)
    
