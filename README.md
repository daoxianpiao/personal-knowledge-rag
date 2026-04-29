# Personal Knowledge RAG

个人知识库 RAG 问答系统。用户可以上传 `.txt`、`.md`、`.pdf`、`.docx` 文档，系统会解析文本、切分片段、建立本地检索索引，并根据检索结果回答问题。

项目默认支持无 API Key 的本地演示模式：使用关键词/TF-IDF 风格检索，答案由相关片段整理生成。有 `OPENAI_API_KEY` 时，可以切换为 OpenAI 模型基于检索片段生成回答。

## 界面预览

![个人知识库 RAG 问答界面](docs/screenshot.png)

## 项目价值

这是 AI 应用开发岗位最常见的 RAG 作品集方向，覆盖：

- 文档上传与解析
- 文本切分 chunking
- 本地检索排序
- 基于引用片段回答问题
- SQLite 数据持久化
- FastAPI REST API
- 前端 fetch 联调
- Docker Compose 容器化
- pytest + Ruff 工程检查

## 功能

- 上传 `.txt`、`.md`、`.pdf`、`.docx`
- 粘贴文本保存为知识库文档
- 自动切分文档片段
- 对知识库执行关键词检索
- 基于检索片段生成回答
- 展示引用片段和相关性分数
- 删除文档
- Swagger API 文档
- Docker 运行
- 自动化接口测试

## 技术栈

- 后端：FastAPI、Pydantic、OpenAI Python SDK
- 数据库：SQLite
- 检索：本地 TF-IDF 风格词法检索
- 前端：HTML、CSS、JavaScript、Fetch API
- 文件解析：pypdf、python-docx
- 测试：pytest、FastAPI TestClient、Ruff
- 部署：Dockerfile、Docker Compose

## 快速开始

### 本地运行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --reload
```

打开：

```text
http://127.0.0.1:8000
```

### Docker 运行

```powershell
docker compose up --build
```

打开：

```text
http://127.0.0.1:8002
```

停止服务：

```powershell
docker compose down
```

## 示例文档

仓库提供一份示例文档：

```text
samples/ai_native_notes.txt
```

可以上传后提问：

```text
RAG 系统的核心流程是什么？
```

## API 文档

启动项目后打开：

```text
http://127.0.0.1:8002/docs
```

核心接口：

- `POST /api/documents`：上传文件并写入知识库
- `POST /api/documents/text`：保存粘贴文本
- `GET /api/documents`：读取文档列表
- `GET /api/documents/{document_id}`：读取文档详情和 chunks
- `DELETE /api/documents/{document_id}`：删除文档
- `POST /api/search`：检索相关片段
- `POST /api/ask`：检索并回答问题
- `GET /health`：健康检查

## 运行测试

```powershell
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

## 简历描述参考

基于 FastAPI + SQLite 开发个人知识库 RAG 问答系统，支持多格式文档上传、文本解析、chunk 切分、本地检索排序、基于引用片段的问答生成和文档管理。项目提供无 API Key 的本地演示模式，并预留 OpenAI API 生成回答能力；使用 Docker Compose 实现容器化运行，使用 pytest 和 Ruff 覆盖核心接口和代码质量检查。
