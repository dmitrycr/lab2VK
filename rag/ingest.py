"""Build both indexes from a snapshot of a directory and publish them together."""

import argparse
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from io import BytesIO
from itertools import batched
import json
from pathlib import Path
import sys
from uuid import NAMESPACE_URL, uuid4, uuid5

from docx import Document
from docx.table import Table
from pypdf import PdfReader

from rag.backends import ALIAS, EMBED_MODEL, VECTOR_SIZE, embed, qdrant

CHUNK_WORDS = 110
OVERLAP_WORDS = 20
PIPELINE_VERSION = "v1"
LOCK_PATH = "/tmp/vklab2-rag-index.lock"


@dataclass(frozen=True)
class Source:
    path: Path
    name: str
    revision: str


@dataclass(frozen=True)
class Section:
    locator: str
    heading: str
    text: str


def manifest(root: Path) -> list[Source]:
    if not root.is_dir():
        raise ValueError(f"Каталог документов не найден: {root}")
    return [
        Source(path, path.relative_to(root).as_posix(), sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".pdf", ".docx"}
    ]


def pdf_sections(file: BytesIO, name: str):
    for number, page in enumerate(PdfReader(file).pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            raise ValueError(f"страница {number} без текстового слоя")
        yield Section(f"page:{number}", text.splitlines()[0].strip() or name, text)


def docx_sections(file: BytesIO, name: str):
    heading = name
    number = 0
    paragraphs = []
    for block in Document(file).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                paragraphs.append(" | ".join(cell.text for cell in row.cells))
        elif block.style and block.style.style_id.startswith("Heading") and block.text.strip():
            if paragraphs:
                yield Section(f"section:{number}", heading, "\n".join(paragraphs))
            number += 1
            heading = block.text.strip()
            paragraphs = []
        elif block.text.strip():
            paragraphs.append(block.text)
    if paragraphs:
        yield Section(f"section:{number}", heading, "\n".join(paragraphs))


def chunks(text: str):
    words = text.split()
    for start in range(0, len(words), CHUNK_WORDS - OVERLAP_WORDS):
        end = start + CHUNK_WORDS
        yield " ".join(words[start:end])
        if end >= len(words):
            break


def source_chunks(source: Source):
    try:
        data = source.path.read_bytes()
        if sha256(data).hexdigest() != source.revision:
            raise ValueError("файл изменился во время индексации")
        reader = pdf_sections if source.path.suffix.lower() == ".pdf" else docx_sections
        for section in reader(BytesIO(data), source.path.stem):
            for number, text in enumerate(chunks(section.text), start=1):
                location = f"{source.name}#{section.locator}"
                identity = json.dumps([location, source.revision, number, PIPELINE_VERSION])
                body = {
                    "source": source.name,
                    "revision": source.revision,
                    "locator": section.locator,
                    "location": location,
                    "heading": section.heading,
                    "chunk": number,
                    "text": text,
                    "lexical_text": f"{section.heading}\n{text}",
                }
                yield str(uuid5(NAMESPACE_URL, identity)), body
    except Exception as exc:
        raise ValueError(f"{source.name}: {exc}") from exc


def active_collection() -> str:
    aliases = qdrant("GET", "/aliases")["result"]["aliases"]
    return next((item["collection_name"] for item in aliases if item["alias_name"] == ALIAS), "")


def publish(root: Path) -> dict:
    sources = manifest(root)
    corpus = [(source.name, source.revision) for source in sources]
    snapshot = json.dumps([PIPELINE_VERSION, EMBED_MODEL, corpus], ensure_ascii=False)
    fingerprint = sha256(snapshot.encode()).hexdigest()[:16]
    prefix = f"regulations_{fingerprint}_"
    active = active_collection()
    if active.startswith(prefix):
        count = qdrant("POST", f"/collections/{active}/points/count", {"exact": True})["result"]["count"]
        return {"status": "unchanged", "files": len(sources), "chunks": count, "collection": active}

    collection = prefix + uuid4().hex[:8]
    base = f"/collections/{collection}"
    qdrant("PUT", base, {
        "vectors": {"dense": {"size": VECTOR_SIZE, "distance": "Cosine"}},
        "hnsw_config": {"m": 16, "ef_construct": 100},
    })
    try:
        qdrant("PUT", base + "/index?wait=true", {
            "field_name": "lexical_text",
            "field_schema": {
                "type": "text", "tokenizer": "word", "scoring": True,
                "stemmer": {"type": "snowball", "language": "russian"},
                "stopwords": "russian",
            },
        })
        count = 0
        for source in sources:
            source_count = 0
            for batch in batched(source_chunks(source), 16):
                vectors = embed([payload["lexical_text"] for _, payload in batch])
                points = [
                    {"id": chunk_id, "payload": payload, "vector": {"dense": vector}}
                    for (chunk_id, payload), vector in zip(batch, vectors, strict=True)
                ]
                qdrant("PUT", base + "/points?wait=true", {"points": points})
                source_count += len(points)
            if not source_count:
                raise ValueError(f"{source.name}: нет извлекаемого текста")
            count += source_count
        if qdrant("POST", base + "/points/count", {"exact": True})["result"]["count"] != count:
            raise ValueError("Число записанных фрагментов не совпало с подготовленным")
        if manifest(root) != sources:
            raise ValueError("Корпус изменился во время индексации. Повторите запуск.")
    except Exception:
        try:
            qdrant("DELETE", base)
        except RuntimeError as exc:
            print(f"Не удалось удалить черновую коллекцию {collection}: {exc}", file=sys.stderr)
        raise

    actions = []
    if active:
        actions.append({"delete_alias": {"alias_name": ALIAS}})
    actions.append({"create_alias": {"alias_name": ALIAS, "collection_name": collection}})
    # A network error during publication may occur after the alias was switched.
    qdrant("POST", "/collections/aliases", {"actions": actions})
    return {"status": "published", "files": len(sources), "chunks": count, "collection": collection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("data/documents"))
    args = parser.parse_args()
    with open(LOCK_PATH, "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(publish(args.directory), ensure_ascii=False))


if __name__ == "__main__":
    main()
