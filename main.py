from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

from docx import Document
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv()

app = FastAPI(title="Personal Knowledge RAG")
templates = Jinja2Templates(directory="templates")

DATABASE_PATH = Path(__file__).resolve().parent / "data" / "rag.db"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}
PLACEHOLDER_API_KEYS = {"", "your_openai_api_key_here"}


class RetrievedChunk(BaseModel):
    id: int
    document_id: int
    filename: str
    title: str
    chunk_index: int
    content: str
    score: float = Field(ge=0)


class AnswerResponse(BaseModel):
    question: str
    answer: str
    answer_mode: str
    citations: list[RetrievedChunk]


def get_db_connection() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    with get_db_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                chunk_count INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
            ON chunks (document_id, chunk_index)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                answer_mode TEXT NOT NULL,
                citations_json TEXT NOT NULL
            )
            """
        )


def has_openai_api_key() -> bool:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    return api_key not in PLACEHOLDER_API_KEYS


def get_client() -> OpenAI:
    if not has_openai_api_key():
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is missing.")
    return OpenAI()


def preview_text(text: str, limit: int = 120) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rstrip() + "..."


def decode_text_file(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise HTTPException(status_code=400, detail="Text file encoding is not supported.")


def extract_pdf_text(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)


def extract_docx_text(content: bytes) -> str:
    document = Document(BytesIO(content))
    parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def extract_upload_text(upload: UploadFile) -> str:
    filename = upload.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Use: {supported}")

    content = upload.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File is too large. Max size is 5 MB.")

    try:
        if extension in {".txt", ".md"}:
            text = decode_text_file(content)
        elif extension == ".pdf":
            text = extract_pdf_text(content)
        else:
            text = extract_docx_text(content)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to extract text: {exc}") from exc

    text = text.strip()
    if not text:
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted. Scanned PDFs need OCR, which is not enabled yet.",
        )
    return text


def tokenize(text: str) -> list[str]:
    normalized = text.lower()
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized)


def split_into_chunks(text: str, max_chars: int = 700, overlap_chars: int = 120) -> list[str]:
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    chunks = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(paragraph):
                end = start + max_chars
                chunks.append(paragraph[start:end].strip())
                start = max(end - overlap_chars, end)
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current.strip())
            current = paragraph

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk]


def document_row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "filename": row["filename"],
        "title": row["title"],
        "chunk_count": row["chunk_count"],
        "preview": preview_text(row["content"]),
    }


def chunk_row_to_dict(row: sqlite3.Row, score: float = 0.0) -> dict:
    return {
        "id": row["id"],
        "document_id": row["document_id"],
        "filename": row["filename"],
        "title": row["title"],
        "chunk_index": row["chunk_index"],
        "content": row["content"],
        "score": round(score, 4),
    }


def create_document(filename: str, title: str, content: str) -> dict:
    init_db()
    clean_content = content.strip()
    if len(clean_content) < 20:
        raise HTTPException(status_code=400, detail="Document content is too short.")

    chunks = split_into_chunks(clean_content)
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    with get_db_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO documents (created_at, filename, title, content, chunk_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (created_at, filename, title, clean_content, len(chunks)),
        )
        document_id = int(cursor.lastrowid)
        connection.executemany(
            """
            INSERT INTO chunks (document_id, chunk_index, content, token_count, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (document_id, index + 1, chunk, len(tokenize(chunk)), created_at)
                for index, chunk in enumerate(chunks)
            ],
        )

    return get_document(document_id)


def list_documents() -> list[dict]:
    init_db()
    with get_db_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, created_at, filename, title, content, chunk_count
            FROM documents
            ORDER BY id DESC
            """
        ).fetchall()
    return [document_row_to_dict(row) for row in rows]


def get_document(document_id: int) -> dict:
    init_db()
    with get_db_connection() as connection:
        row = connection.execute(
            """
            SELECT id, created_at, filename, title, content, chunk_count
            FROM documents
            WHERE id = ?
            """,
            (document_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        chunks = connection.execute(
            """
            SELECT
                chunks.id,
                chunks.document_id,
                documents.filename,
                documents.title,
                chunks.chunk_index,
                chunks.content
            FROM chunks
            JOIN documents ON documents.id = chunks.document_id
            WHERE chunks.document_id = ?
            ORDER BY chunks.chunk_index ASC
            """,
            (document_id,),
        ).fetchall()

    data = document_row_to_dict(row)
    data["content"] = row["content"]
    data["chunks"] = [chunk_row_to_dict(chunk) for chunk in chunks]
    return data


def delete_document(document_id: int) -> dict:
    init_db()
    with get_db_connection() as connection:
        cursor = connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "id": document_id}


def fetch_all_chunks() -> list[sqlite3.Row]:
    init_db()
    with get_db_connection() as connection:
        return connection.execute(
            """
            SELECT
                chunks.id,
                chunks.document_id,
                documents.filename,
                documents.title,
                chunks.chunk_index,
                chunks.content
            FROM chunks
            JOIN documents ON documents.id = chunks.document_id
            ORDER BY documents.id DESC, chunks.chunk_index ASC
            """
        ).fetchall()


def cosine_similarity(query_vector: Counter, chunk_vector: Counter, idf: dict[str, float]) -> float:
    shared = set(query_vector) & set(chunk_vector)
    numerator = sum(query_vector[token] * chunk_vector[token] * idf[token] * idf[token] for token in shared)
    query_norm = math.sqrt(sum(count * count * idf[token] * idf[token] for token, count in query_vector.items()))
    chunk_norm = math.sqrt(sum(count * count * idf[token] * idf[token] for token, count in chunk_vector.items()))
    if query_norm == 0 or chunk_norm == 0:
        return 0.0
    return numerator / (query_norm * chunk_norm)


def search_chunks(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    clean_query = query.strip()
    if len(clean_query) < 2:
        raise HTTPException(status_code=400, detail="Query is too short.")

    rows = fetch_all_chunks()
    if not rows:
        return []

    safe_top_k = max(1, min(top_k, 10))
    query_vector = Counter(tokenize(clean_query))
    chunk_vectors = [Counter(tokenize(row["content"])) for row in rows]
    doc_frequency = Counter()
    for vector in chunk_vectors:
        doc_frequency.update(vector.keys())

    total_chunks = len(rows)
    idf = {
        token: math.log((1 + total_chunks) / (1 + frequency)) + 1
        for token, frequency in doc_frequency.items()
    }
    for token in query_vector:
        idf.setdefault(token, math.log(1 + total_chunks) + 1)

    scored = []
    for row, vector in zip(rows, chunk_vectors):
        score = cosine_similarity(query_vector=query_vector, chunk_vector=vector, idf=idf)
        if score > 0:
            scored.append((row, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return [RetrievedChunk(**chunk_row_to_dict(row, score)) for row, score in scored[:safe_top_k]]


def build_demo_answer(question: str, citations: list[RetrievedChunk]) -> str:
    if not citations:
        return (
            "我没有在知识库中检索到足够相关的片段。你可以先上传包含该问题答案的文档，"
            "或者换一个更具体的问题。"
        )

    bullets = []
    for index, chunk in enumerate(citations[:3], start=1):
        bullets.append(f"{index}. 根据《{chunk.title}》片段 {chunk.chunk_index}：{preview_text(chunk.content, 180)}")

    return (
        "当前是本地演示模式，答案由检索片段直接整理生成，未调用 OpenAI API。\n\n"
        f"你的问题是：{question}\n\n"
        "可参考的信息：\n"
        + "\n".join(bullets)
        + "\n\n建议：如果你配置 OPENAI_API_KEY，系统可以基于这些检索片段生成更自然的综合回答。"
    )


def build_openai_prompt(question: str, citations: list[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[来源 {index}: {chunk.title} / 片段 {chunk.chunk_index}]\n{chunk.content}"
        for index, chunk in enumerate(citations, start=1)
    )
    return f"""
请只基于给定知识库片段回答问题。如果片段无法支持答案，请明确说不知道。

问题：
{question}

知识库片段：
{context}
""".strip()


def generate_openai_answer(question: str, citations: list[RetrievedChunk]) -> str:
    if not citations:
        return "知识库中没有检索到相关片段，无法回答。"

    client = get_client()
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

    try:
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": "你是严谨的个人知识库问答助手，必须基于检索片段回答，并指出来源。",
                },
                {"role": "user", "content": build_openai_prompt(question, citations)},
            ],
        )
    except OpenAIError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI API error: {exc}") from exc

    answer = getattr(response, "output_text", "") or ""
    if not answer.strip():
        raise HTTPException(status_code=502, detail="OpenAI did not return answer text.")
    return answer.strip()


def save_question(question: str, answer: str, answer_mode: str, citations: list[RetrievedChunk]) -> int:
    init_db()
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with get_db_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO questions (created_at, question, answer, answer_mode, citations_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                created_at,
                question,
                answer,
                answer_mode,
                json.dumps([citation.model_dump() for citation in citations], ensure_ascii=False),
            ),
        )
    return int(cursor.lastrowid)


def answer_question(question: str, top_k: int = 5) -> AnswerResponse:
    citations = search_chunks(question, top_k=top_k)
    if has_openai_api_key():
        answer = generate_openai_answer(question, citations)
        answer_mode = "openai"
    else:
        answer = build_demo_answer(question, citations)
        answer_mode = "demo"

    save_question(question=question, answer=answer, answer_mode=answer_mode, citations=citations)
    return AnswerResponse(question=question, answer=answer, answer_mode=answer_mode, citations=citations)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/documents")
def upload_document(file: UploadFile = File(...), title: Optional[str] = Form(None)):
    text = extract_upload_text(file)
    filename = file.filename or "uploaded-document"
    document_title = (title or Path(filename).stem or filename).strip()
    return create_document(filename=filename, title=document_title, content=text)


@app.post("/api/documents/text")
def create_text_document(
    title: str = Form(..., min_length=2),
    content: str = Form(..., min_length=20),
):
    return create_document(filename=f"{title}.txt", title=title, content=content)


@app.get("/api/documents")
def documents():
    return {"items": list_documents()}


@app.get("/api/documents/{document_id}")
def document_detail(document_id: int):
    return get_document(document_id)


@app.delete("/api/documents/{document_id}")
def remove_document(document_id: int):
    return delete_document(document_id)


@app.post("/api/search")
def search(query: str = Form(..., min_length=2), top_k: int = Form(5)):
    return {"items": [item.model_dump() for item in search_chunks(query=query, top_k=top_k)]}


@app.post("/api/ask")
def ask(question: str = Form(..., min_length=2), top_k: int = Form(5)):
    return answer_question(question=question, top_k=top_k)
