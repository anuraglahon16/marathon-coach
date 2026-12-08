"""Index and search the runner's documents (and later, video transcripts).

Build the index once, and again whenever data/ changes:   python rag.py
"""

import glob
import json
import os
import re

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv

load_dotenv()
HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "data", "docs")
DB_DIR = os.path.join(HERE, "data", "chroma")

MAX_CHARS = 1200      # a section longer than this is split into parts
OVERLAP = 200         # characters repeated between parts, so a fact on the cut is never lost
TOP_K = 4             # passages returned per search
MAX_DISTANCE = 0.75   # cosine distance; a passage further away than this is not relevant

_client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))
_embed = OpenAIEmbeddingFunction(model_name="text-embedding-3-small", api_key_env_var="OPENAI_API_KEY")


def _collection(name):
    return _client.get_or_create_collection(name, embedding_function=_embed, metadata={"hnsw:space": "cosine"})


# ---------------------------------------------------------------- documents

def _split(text):
    """Cut text longer than MAX_CHARS into overlapping parts, at word boundaries."""
    if len(text) <= MAX_CHARS:
        return [text]
    parts, start = [], 0
    while start < len(text):
        end = min(start + MAX_CHARS, len(text))
        if end < len(text):
            end = text.rfind(" ", start, end) + 1 or end
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - OVERLAP
    return parts


def chunk_markdown(path):
    """One chunk per '## ' section, labelled with the file, the document title and the section."""
    file = os.path.relpath(path, HERE).replace("\\", "/")
    title, section, lines, chunks = os.path.basename(path), "Introduction", [], []

    def flush():
        body = "\n".join(lines).strip()
        for i, part in enumerate(_split(body) if body else []):
            chunks.append({"file": file, "title": title, "section": section, "part": i, "text": part})

    for line in open(path, encoding="utf-8").read().splitlines():
        if line.startswith("Source:"):
            continue
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            section, lines = line[3:].strip(), []
        else:
            lines.append(line)
    flush()
    return chunks


def index_docs():
    """Rebuild the document index from scratch, so a deleted or edited file never leaves stale chunks."""
    try:
        _client.delete_collection("docs")
    except Exception:
        pass
    collection = _collection("docs")
    chunks = [c for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*.md"))) for c in chunk_markdown(path)]
    collection.add(
        ids=[f"{c['file']}#{n}" for n, c in enumerate(chunks)],
        # The title and section go into the embedded text too: they say what the passage is about.
        documents=[f"{c['title']}: {c['section']}\n{c['text']}" for c in chunks],
        metadatas=[{k: c[k] for k in ("file", "title", "section", "part")} for c in chunks],
    )
    return len(chunks)


def search_docs(query):
    collection = _collection("docs")
    if collection.count() == 0:
        return "Search error: the document index is empty. Run: python rag.py"
    hits = collection.query(query_texts=[query], n_results=TOP_K)
    results = []
    for text, meta, distance in zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0]):
        if distance <= MAX_DISTANCE:
            results.append(f"File: {meta['file']}\nSection: {meta['section']}\n"
                           f"Relevance: {1 - distance:.2f}\n{text.split(chr(10), 1)[-1]}")
    return "\n\n---\n\n".join(results) or "No relevant passage found in the documents."


# ---------------------------------------------------------------- videos

VIDEOS_DIR = os.path.join(HERE, "data", "videos")
WINDOW_SECONDS = 30   # one searchable passage = about 30 seconds of speech
STEP_SECONDS = 15     # a new window starts every 15 s, so windows overlap by half


def _clean(text):
    """Caption text arrives with non-breaking spaces, line breaks, [music] tags and >> speaker marks."""
    text = re.sub(r"\[[^\]]*\]", " ", text.replace(" ", " ").replace("\n", " ").replace(">>", " "))
    return " ".join(text.split())


def _timestamp(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}" if seconds >= 3600 \
        else f"{seconds // 60}:{seconds % 60:02d}"


def chunk_transcript(path):
    """Group caption lines into overlapping ~30-second windows. Each window starts on a caption line,
    so its start time is a real moment where those words begin."""
    video = json.load(open(path, encoding="utf-8"))
    lines = [l for l in video["lines"] if _clean(l["text"])]
    windows, next_start = [], 0.0
    for i, first in enumerate(lines):
        if first["start"] < next_start:
            continue
        group = [l for l in lines[i:] if l["start"] < first["start"] + WINDOW_SECONDS]
        last = group[-1]
        windows.append({"video_id": video["id"], "title": video["title"], "start": first["start"],
                        "end": last["start"] + last["duration"],
                        "text": " ".join(_clean(l["text"]) for l in group)})
        next_start = first["start"] + STEP_SECONDS
    return windows


def index_videos():
    try:
        _client.delete_collection("videos")
    except Exception:
        pass
    collection = _collection("videos")
    windows = [w for path in sorted(glob.glob(os.path.join(VIDEOS_DIR, "*.json"))) for w in chunk_transcript(path)]
    collection.add(
        ids=[f"{w['video_id']}@{w['start']:.2f}" for w in windows],
        documents=[f"{w['title']}\n{w['text']}" for w in windows],
        metadatas=[{k: w[k] for k in ("video_id", "title", "start", "end")} for w in windows],
    )
    return len(windows)


def search_videos(query):
    collection = _collection("videos")
    if collection.count() == 0:
        return "Search error: the video index is empty. Run: python rag.py"
    hits = collection.query(query_texts=[query], n_results=TOP_K * 2)
    results, taken = [], []
    for text, meta, distance in zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0]):
        if distance > MAX_DISTANCE:
            continue
        # Overlapping windows from the same moment are one hit, not two.
        if any(v == meta["video_id"] and abs(s - meta["start"]) < WINDOW_SECONDS for v, s in taken):
            continue
        taken.append((meta["video_id"], meta["start"]))
        start = int(meta["start"])
        results.append(f"Video: {meta['title']}\nStart: {_timestamp(start)} ({start} s)\n"
                       f"Link: https://youtu.be/{meta['video_id']}?t={start}\n"
                       f"Relevance: {1 - distance:.2f}\nWords said: \"{text.split(chr(10), 1)[-1]}\"")
        if len(results) == TOP_K:
            break
    return "\n\n---\n\n".join(results) or "No relevant moment found in the videos."


if __name__ == "__main__":
    print(f"Indexed {index_docs()} document chunks and {index_videos()} video windows into {DB_DIR}")
