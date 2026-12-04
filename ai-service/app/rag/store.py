"""Acceso a PostgreSQL + pgvector: índices RAG (casos y conocimiento), configuración del modelo y metadatos.

El ai-service es dueño de estas tablas (rag_cases, rag_knowledge, model_config, ai_meta) y las crea
de forma idempotente al iniciar, así funciona aunque el backend todavía no haya migrado.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = logging.getLogger("radioasist.store")

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_cases (
    id            SERIAL PRIMARY KEY,
    source_uid    TEXT UNIQUE NOT NULL,
    source        TEXT NOT NULL,
    license       TEXT,
    origin        TEXT NOT NULL DEFAULT 'dataset',      -- dataset | validado
    image_path    TEXT,
    findings_text TEXT,
    impression    TEXT,
    report_lang   TEXT DEFAULT 'en',
    labels        JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_labels    TEXT,
    embedding     vector(512) NOT NULL,
    active        BOOLEAN NOT NULL DEFAULT TRUE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS rag_cases_embedding_hnsw
    ON rag_cases USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS rag_knowledge (
    id          SERIAL PRIMARY KEY,
    doc_id      TEXT NOT NULL,
    finding_key TEXT,
    title       TEXT,
    chunk_index INT NOT NULL DEFAULT 0,
    content     TEXT NOT NULL,
    source      TEXT,
    origin      TEXT NOT NULL DEFAULT 'base',            -- base | subido
    embedding   vector(384) NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS rag_knowledge_embedding_hnsw
    ON rag_knowledge USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS model_config (
    id         SERIAL PRIMARY KEY,
    version    INT NOT NULL,
    config     JSONB NOT NULL,
    comment    TEXT,
    created_by TEXT,
    active     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ai_meta (
    key        TEXT PRIMARY KEY,
    value      JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


class RagStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    @contextmanager
    def conn(self):
        with psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5) as c:
            register_vector(c)
            yield c

    def ensure_schema(self) -> None:
        # La extensión debe existir antes de registrar el tipo vector.
        with psycopg.connect(self.dsn, connect_timeout=5) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with self.conn() as c:
            c.execute(SCHEMA_SQL)

    # ---------------- casos ----------------
    def search_cases(self, emb: np.ndarray, k: int) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                """SELECT id, source_uid, source, license, origin, image_path, findings_text, impression,
                          report_lang, labels, 1 - (embedding <=> %s) AS similarity
                   FROM rag_cases WHERE active ORDER BY embedding <=> %s LIMIT %s""",
                (emb.astype(np.float32), emb.astype(np.float32), k),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_cases(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        with self.conn() as c:
            with c.cursor() as cur:
                cur.executemany(
                    """INSERT INTO rag_cases (source_uid, source, license, origin, image_path, findings_text,
                                              impression, report_lang, labels, raw_labels, embedding)
                       VALUES (%(source_uid)s, %(source)s, %(license)s, %(origin)s, %(image_path)s,
                               %(findings_text)s, %(impression)s, %(report_lang)s, %(labels)s,
                               %(raw_labels)s, %(embedding)s)
                       ON CONFLICT (source_uid) DO UPDATE SET
                           image_path = EXCLUDED.image_path, findings_text = EXCLUDED.findings_text,
                           impression = EXCLUDED.impression, labels = EXCLUDED.labels,
                           raw_labels = EXCLUDED.raw_labels, embedding = EXCLUDED.embedding,
                           active = TRUE""",
                    [{**r, "labels": Jsonb(r["labels"]), "embedding": np.asarray(r["embedding"], np.float32)}
                     for r in rows],
                )
        return len(rows)

    def existing_case_uids(self, source: str) -> set[str]:
        with self.conn() as c:
            rows = c.execute("SELECT source_uid FROM rag_cases WHERE source = %s", (source,)).fetchall()
        return {r["source_uid"] for r in rows}

    def delete_cases(self, source: str) -> int:
        with self.conn() as c:
            return c.execute("DELETE FROM rag_cases WHERE source = %s", (source,)).rowcount

    def all_case_embeddings(self) -> tuple[np.ndarray, list[list[str]]]:
        with self.conn() as c:
            rows = c.execute("SELECT embedding, labels FROM rag_cases WHERE active").fetchall()
        if not rows:
            return np.zeros((0, 512), np.float32), []
        return np.stack([np.asarray(r["embedding"], np.float32) for r in rows]), [r["labels"] for r in rows]

    # ---------------- conocimiento ----------------
    def search_knowledge(self, emb: np.ndarray, k: int, finding_key: str | None = None) -> list[dict]:
        sql = """SELECT id, doc_id, finding_key, title, chunk_index, content, source, origin,
                        1 - (embedding <=> %s) AS similarity FROM rag_knowledge"""
        params: list = [emb.astype(np.float32)]
        if finding_key:
            sql += " WHERE finding_key = %s"
            params.append(finding_key)
        sql += " ORDER BY embedding <=> %s LIMIT %s"
        params += [emb.astype(np.float32), k]
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def replace_knowledge(self, doc_id: str, chunks: list[dict]) -> int:
        with self.conn() as c:
            c.execute("DELETE FROM rag_knowledge WHERE doc_id = %s", (doc_id,))
            with c.cursor() as cur:
                cur.executemany(
                    """INSERT INTO rag_knowledge (doc_id, finding_key, title, chunk_index, content, source,
                                                  origin, embedding)
                       VALUES (%(doc_id)s, %(finding_key)s, %(title)s, %(chunk_index)s, %(content)s,
                               %(source)s, %(origin)s, %(embedding)s)""",
                    [{**ch, "doc_id": doc_id, "embedding": np.asarray(ch["embedding"], np.float32)}
                     for ch in chunks],
                )
        return len(chunks)

    def knowledge_docs(self) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                """SELECT doc_id, max(title) AS title, max(origin) AS origin, max(finding_key) AS finding_key,
                          count(*) AS chunks, max(created_at) AS created_at
                   FROM rag_knowledge GROUP BY doc_id ORDER BY doc_id""").fetchall()]

    def uploaded_knowledge_texts(self) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                """SELECT doc_id, finding_key, title, chunk_index, content, source, origin
                   FROM rag_knowledge WHERE origin = 'subido' ORDER BY doc_id, chunk_index""").fetchall()]

    # ---------------- estadísticas ----------------
    def counts(self) -> dict:
        try:
            with self.conn() as c:
                r = c.execute(
                    """SELECT (SELECT count(*) FROM rag_cases WHERE active) AS cases,
                              (SELECT count(*) FROM rag_cases WHERE active AND origin = 'validado') AS validated,
                              (SELECT count(*) FROM rag_knowledge) AS knowledge,
                              (SELECT count(DISTINCT doc_id) FROM rag_knowledge) AS knowledge_docs"""
                ).fetchone()
                return dict(r)
        except Exception as e:  # noqa: BLE001
            log.warning("No se pudo leer el tamaño del índice: %s", e)
            return {"cases": 0, "validated": 0, "knowledge": 0, "knowledge_docs": 0, "error": str(e)}

    # ---------------- configuración ----------------
    def active_config(self) -> dict | None:
        with self.conn() as c:
            r = c.execute(
                "SELECT version, config, created_at, created_by, comment FROM model_config "
                "WHERE active ORDER BY version DESC LIMIT 1").fetchone()
        return dict(r) if r else None

    def save_config(self, config: dict, created_by: str | None, comment: str | None) -> int:
        with self.conn() as c:
            r = c.execute("SELECT coalesce(max(version), 0) AS v FROM model_config").fetchone()
            version = int(r["v"]) + 1
            config = {**config, "version": version}
            c.execute("UPDATE model_config SET active = FALSE WHERE active")
            c.execute(
                "INSERT INTO model_config (version, config, created_by, comment, active) VALUES (%s, %s, %s, %s, TRUE)",
                (version, Jsonb(config), created_by, comment),
            )
        return version

    def config_history(self, limit: int = 20) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT version, created_by, comment, active, created_at FROM model_config "
                "ORDER BY version DESC LIMIT %s", (limit,)).fetchall()]

    def get_meta(self, key: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT value FROM ai_meta WHERE key = %s", (key,)).fetchone()
        return r["value"] if r else None

    def set_meta(self, key: str, value: dict) -> None:
        with self.conn() as c:
            c.execute(
                """INSERT INTO ai_meta (key, value, updated_at) VALUES (%s, %s, now())
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()""",
                (key, Jsonb(json.loads(json.dumps(value)))),
            )
