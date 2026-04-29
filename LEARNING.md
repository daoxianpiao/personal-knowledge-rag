# 项目学习笔记

## RAG 是什么

RAG 是 Retrieval-Augmented Generation，检索增强生成。核心思路是：

```text
用户问题 -> 检索知识库相关片段 -> 把片段交给模型 -> 生成带依据的回答
```

相比直接让模型回答，RAG 更适合企业知识库、个人笔记、内部文档问答。

## 本项目流程

```text
上传文档
  -> 解析文本
  -> 切分 chunks
  -> 保存 documents 和 chunks
  -> 用户提问
  -> 检索相关 chunks
  -> demo 模式整理片段 / OpenAI 模式生成回答
  -> 返回答案和引用来源
```

## 数据库表

```text
documents
  id
  filename
  title
  content
  chunk_count

chunks
  id
  document_id
  chunk_index
  content
  token_count

questions
  id
  question
  answer
  answer_mode
  citations_json
```

关系：

```text
一篇文档 documents.id
  -> 多个片段 chunks.document_id
```

## 检索逻辑

当前版本使用本地词法检索：

1. 把问题和 chunks 分词
2. 统计词频
3. 计算类似 TF-IDF 的权重
4. 用余弦相似度排序
5. 返回 top_k 个片段

这不是生产级向量检索，但非常适合理解 RAG 主流程。

## 面试表达

可以这样讲：

> 我做了一个个人知识库 RAG 问答系统，支持文档上传、文本解析、chunk 切分、检索排序和带引用回答。为了不依赖外部 API，我先实现了本地 TF-IDF 风格检索和 demo 回答；同时预留 OpenAI API 接入，用于基于检索片段生成更自然的答案。

## 下一步

- 把本地词法检索升级为 Embedding 向量检索
- 增加引用高亮
- 增加问答历史页面
- 增加在线部署
