"""Carga y fragmentación de los documentos de conocimiento (.md/.txt) para el índice rag_knowledge."""
from __future__ import annotations

import os
import re

import yaml

_FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


def parse_document(text: str, default_title: str) -> tuple[dict, str]:
    meta = {}
    m = _FRONT.match(text)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        text = text[m.end():]
    if "title" not in meta:
        h1 = re.search(r"^#\s+(.+)$", text, re.M)
        meta["title"] = h1.group(1).strip() if h1 else default_title
    return meta, text


def chunk_document(text: str, title: str, max_chars: int = 900) -> list[str]:
    """Fragmenta por secciones "## "; las secciones largas se parten por párrafos."""
    text = re.sub(r"^#\s+.+$", "", text, count=1, flags=re.M).strip()
    sections = re.split(r"(?m)^##\s+", text)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        head, _, body = sec.partition("\n")
        body = body.strip() if body else head
        prefix = f"{title} — {head.strip()}" if body is not head else title
        buf = ""
        for para in re.split(r"\n\s*\n", body):
            para = para.strip()
            if not para:
                continue
            if len(buf) + len(para) > max_chars and buf:
                chunks.append(f"{prefix}\n{buf.strip()}")
                buf = ""
            buf += para + "\n"
        if buf.strip():
            chunks.append(f"{prefix}\n{buf.strip()}")
    return chunks


def load_base_documents(knowledge_dir: str) -> list[dict]:
    docs = []
    for name in sorted(os.listdir(knowledge_dir)):
        if not name.endswith((".md", ".txt")) or name.lower() == "readme.md":
            continue
        with open(os.path.join(knowledge_dir, name), encoding="utf-8") as f:
            raw = f.read()
        meta, body = parse_document(raw, os.path.splitext(name)[0])
        sources = meta.get("sources") or []
        docs.append({
            "doc_id": f"base:{os.path.splitext(name)[0]}",
            "title": meta["title"],
            "finding_key": meta.get("finding_key"),
            "source": "; ".join(sources) if isinstance(sources, list) else str(sources),
            "chunks": chunk_document(body, meta["title"]),
            "origin": "base",
        })
    return docs
