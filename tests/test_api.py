import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main  # noqa: E402

SAMPLE_TEXT = (
    "AI Native 应用开发工程师需要掌握 Python、FastAPI、基础前端、数据库、Docker 和大模型 API。\n\n"
    "RAG 系统的核心流程包括：文档上传、文本解析、文档切分、关键词检索、把相关片段放入 Prompt、"
    "生成带引用的回答。\n\n"
    "对于本科生求职，建议完成简历 JD 匹配助手、个人知识库 RAG 问答系统、轻量 Agent 工具调用系统。"
)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "rag.db")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    main.init_db()
    return TestClient(main.app)


def create_document(client: TestClient) -> dict:
    response = client.post(
        "/api/documents/text",
        data={
            "title": "AI Native 学习笔记",
            "content": SAMPLE_TEXT,
        },
    )
    assert response.status_code == 200
    return response.json()


def test_health(client: TestClient):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_document_and_list(client: TestClient):
    created = create_document(client)

    assert created["id"] > 0
    assert created["chunk_count"] >= 1
    assert created["chunks"]

    documents = client.get("/api/documents").json()["items"]
    assert documents[0]["id"] == created["id"]
    assert documents[0]["title"] == "AI Native 学习笔记"


def test_search_returns_relevant_chunks(client: TestClient):
    create_document(client)

    response = client.post(
        "/api/search",
        data={"query": "RAG 核心流程", "top_k": 3},
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["items"]
    assert "RAG" in payload["items"][0]["content"]


def test_ask_returns_demo_answer_with_citations(client: TestClient):
    create_document(client)

    response = client.post(
        "/api/ask",
        data={"question": "RAG 系统的核心流程是什么？", "top_k": 3},
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["answer_mode"] == "demo"
    assert payload["citations"]
    assert "演示模式" in payload["answer"]


def test_upload_text_file(client: TestClient):
    response = client.post(
        "/api/documents",
        files={
            "file": (
                "notes.txt",
                SAMPLE_TEXT.encode("utf-8"),
                "text/plain",
            )
        },
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["filename"] == "notes.txt"
    assert payload["chunk_count"] >= 1


def test_delete_document_removes_it_from_list(client: TestClient):
    created = create_document(client)

    response = client.delete(f"/api/documents/{created['id']}")
    documents = client.get("/api/documents").json()["items"]

    assert response.status_code == 200
    assert response.json()["deleted"] is True
    assert documents == []
