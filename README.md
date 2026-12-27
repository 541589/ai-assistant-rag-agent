# 企业知识库 AI 助手（RAG & Agent）

基于 Python、FastAPI、RAG、Agent Tool Calling 和长期记忆机制构建的企业知识库智能问答后端系统。

项目采用模块化架构，不依赖 LangChain、LangGraph 或 LlamaIndex 等高级编排框架，通过原生 Python 实现 Agent 工具调用循环、知识库检索、上下文构建、长期记忆管理及数据持久化。

支持 HTTP REST API 和 WebSocket 通信，具备参数校验、异常处理、工具调用限制、用户数据逻辑隔离及自动化测试能力。

## 一、技术栈

| 技术 | 用途 |
|---|---|
| Python 3.11 | 核心业务开发 |
| FastAPI | 后端接口服务 |
| WebSocket | 双向实时通信 |
| Pydantic | 请求参数校验 |
| LLM API | 自然语言理解与回答生成 |
| Agent / Tool Calling | 工具选择、执行与结果处理 |
| SentenceTransformer | 文本向量化 |
| BAAI/bge-m3 | Embedding 模型 |
| ChromaDB | 向量存储与相似度检索 |
| SQLite | 历史会话与长期记忆持久化 |
| unittest / Mock | 自动化测试与依赖模拟 |
| Git | 版本管理 |

## 二、系统架构

```text
客户端
  │
  ├── HTTP POST /chat
  └── WebSocket /ws
          │
          ▼
     FastAPI 接口层
          │
     请求参数校验
          │
          ▼
     Agent 核心调度层
          │
          ├── 历史上下文读取
          ├── 用户长期记忆读取
          ├── RAG 知识库检索
          └── Prompt 上下文构建
          │
          ▼
       LLM 调用
          │
          ├── 无工具调用 → 生成最终回答
          │
          └── 存在工具调用
                 │
                 ├── 工具参数校验
                 ├── 重复调用检测
                 ├── 调用次数限制
                 ├── 工具执行
                 ├── 工具结果封装
                 └── 再次调用 LLM
                          │
                          ▼
                     最终回答
                          │
                 ┌────────┴────────┐
                 ▼                 ▼
            长期记忆提取       历史会话保存
                 │                 │
                 └────────┬────────┘
                          ▼
                       SQLite
                          │
                          ▼
                       返回响应
```

## 三、核心功能

### 1. RAG 知识库检索

- 支持知识库文档加载、文本切块与向量化。
- 采用段落优先切块策略，结合文本重叠减少语义信息丢失。
- 使用稳定的文本块 ID，支持重复入库去重及旧文本块清理。
- 基于 ChromaDB 实现向量相似度检索。
- 支持 TOP_K 与相似度阈值过滤。
- 检索结果包含文本内容、来源、文本块序号、距离及相似度信息。
- 无有效检索结果时，允许正常问答流程继续执行。

### 2. Agent 工具调用

- 基于原生 Python 实现多轮工具调用循环。
- 通过装饰器实现工具注册与函数映射。
- 根据模型返回的工具名称及参数执行对应工具。
- 对工具名称、参数类型、必填字段及调用标识进行校验。
- 使用调用签名检测重复工具调用。
- 设置最大工具调用轮数及调用数量限制，避免无限循环。
- 对可处理的工具执行异常进行统一封装。
- 将工具执行结果返回模型，生成最终回答。

### 3. 长期记忆管理

- 基于用户 ID 实现长期记忆逻辑隔离。
- 支持从自然语言中提取结构化记忆操作。
- 支持记忆新增、修改、删除及清除。
- 对记忆字段、数据类型、长度和数量进行校验。
- 支持敏感信息过滤及重复记忆检测。
- 使用 SQLite 持久化用户记忆。
- 记忆提取失败时进行异常处理，避免影响正常问答流程。

### 4. 多轮会话管理

- 基于 `user_id` 和 `conversation_id` 实现历史会话逻辑隔离。
- 支持历史消息读取、清洗及持久化。
- 限制历史上下文数量，控制模型输入规模。
- 使用 SQLite UPSERT 实现数据插入与更新。
- 将历史会话、长期记忆及 RAG 检索结果组合为模型上下文。

### 5. 接口与异常处理

- 支持 HTTP POST 和 WebSocket 通信。
- 使用 Pydantic 实现请求参数校验。
- 对同步模型调用及 RAG 检索采用线程执行，避免直接阻塞异步事件循环。
- 对模型调用超时、网络异常、HTTP 异常及响应格式异常进行处理。
- 支持请求标识及异常日志记录。

## 四、RAG 检索评估与参数优化

### 评估方法

基于当前知识库构建包含 50 道问题的人工标注评估数据集，将实际检索结果与预期相关文本块进行对比，计算平均召回率、平均精确率及完全未命中题数。

通过组合不同的 TOP_K 与相似度阈值进行参数对照实验。

| 实验参数 | 取值 |
|---|---|
| 评估问题数量 | 50 |
| TOP_K | 3、6、9 |
| 相似度阈值 | 0.15、0.35、0.52、0.55、0.60 |
| 参数组合数量 | 15 |
| Embedding 模型 | BAAI/bge-m3 |
| Chunk Size | 500 |
| Chunk Overlap | 80 |

### 部分实验结果

| TOP_K | 相似度阈值 | 平均召回率 | 平均精确率 | 未命中题数 |
|---:|---:|---:|---:|---:|
| 3 | 0.35 | 89.67% | 46.00% | 1 |
| 3 | 0.52 | 88.00% | 54.00% | 1 |
| 6 | 0.35 | 96.50% | 25.33% | 0 |
| **6** | **0.52** | **94.83%** | **42.63%** | **0** |
| 6 | 0.55 | 80.83% | 46.27% | 5 |
| 6 | 0.60 | 53.67% | 51.33% | 17 |
| 9 | 0.35 | 99.00% | 17.56% | 0 |
| 9 | 0.52 | 95.83% | 40.66% | 0 |

### 最终参数配置

```env
TOP_K=6
SIMILARITY_THRESHOLD=0.52
```

在优先保证检索覆盖率的前提下，通过调整相似度阈值减少无关文本块进入模型上下文。

与 TOP_K=6、相似度阈值为 0.35 的基线配置相比：

- 平均精确率由 25.33% 提升至 42.63%，提升 17.30 个百分点。
- 平均召回率保持在 94.83%，下降 1.67 个百分点。
- 50 道评估问题中完全未命中题数为 0。

上述结果仅代表当前知识库及评估数据集上的检索表现，不等同于最终问答准确率或生产环境表现。

### 运行检索评估

```bash
python rag_eval.py
```

评估数据集位于 `rag_eval_dataset.json`。

## 五、项目目录

```text
ai-assistant-rag-agent/
├── main.py
├── agent_service.py
├── llm_service.py
├── tools_service.py
├── rag_service.py
├── memory_service.py
├── history_service.py
├── storage_service.py
├── prompt_builder.py
├── schemas.py
├── config.py
├── docs.txt
├── rag_eval.py
├── rag_eval_dataset.json
├── test_calc_debug.py
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### 模块职责

| 文件 | 职责 |
|---|---|
| main.py | 接口服务、请求校验与异常处理 |
| agent_service.py | Agent 调度、工具调用循环与回答生成 |
| llm_service.py | 模型 API 调用与响应校验 |
| tools_service.py | 工具注册、参数校验与执行 |
| rag_service.py | 文档入库、向量检索与知识库更新 |
| memory_service.py | 长期记忆提取、校验与更新 |
| history_service.py | 历史会话读取与保存 |
| storage_service.py | SQLite 连接及数据库初始化 |
| prompt_builder.py | Prompt 与上下文构建 |
| schemas.py | 请求及响应数据模型 |
| config.py | 环境变量与系统配置 |
| rag_eval.py | RAG 检索评估与参数对照实验 |
| rag_eval_dataset.json | 检索评估数据集 |
| tests/ | 自动化测试 |

## 六、本地部署

### 1. 克隆项目

```bash
git clone https://github.com/541589/ai-assistant-rag-agent.git
cd ai-assistant-rag-agent
```

### 2. 创建虚拟环境

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS：

```bash
source .venv/bin/activate
```

### 3. 安装项目依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

将 `.env.example` 复制为 `.env`。

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

Linux / macOS：

```bash
cp .env.example .env
```

根据实际使用的模型服务填写以下配置：

```env
ARK_API_KEY=
ARK_API_URL=
ARK_MODEL=
```

RAG 核心配置：

```env
EMBEDDING_MODEL=BAAI/bge-m3
CHUNK_SIZE=500
CHUNK_OVERLAP=80
TOP_K=6
SIMILARITY_THRESHOLD=0.52
```

首次运行可能需要下载 Embedding 模型。

### 5. 启动服务

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Swagger API 文档：

```text
http://127.0.0.1:8000/docs
```

## 七、接口调用示例

### HTTP POST

请求地址：

```text
POST /chat
```

请求体：

```json
{
    "user_id": "demo-user",
    "conversation_id": "demo-chat",
    "message": "请介绍知识库中的相关内容"
}
```

响应结构示例：

```json
{
    "request_id": "example-request-id",
    "content": "模型生成的回答",
    "memory_updated": false
}
```

### WebSocket

连接地址：

```text
ws://127.0.0.1:8000/ws?user_id=demo-user&conversation_id=demo-chat
```

建立连接后发送用户消息，服务端完成检索、模型调用及相关业务处理后返回回答。

## 八、自动化测试

项目使用 Python unittest 及 Mock 进行自动化测试，覆盖以下核心模块：

- Agent 调用流程。
- 工具执行与参数校验。
- LLM 响应及异常处理。
- RAG 检索与文档同步。
- 历史会话与长期记忆管理。
- SQLite 数据存储。
- Prompt 上下文构建。
- 基础功能回归测试。

运行测试：

```bash
python -m unittest discover -s tests -v
```

单元测试与 RAG 检索评估相互独立。单元测试主要验证业务逻辑，检索评估主要衡量知识库检索效果。

## 九、安全与配置管理

- API Key 通过环境变量管理，不在源码中硬编码真实密钥。
- 使用 `.gitignore` 排除本地环境配置、虚拟环境、数据库文件、向量数据库及日志文件。
- 对外部输入、模型输出及工具调用参数进行校验。
- 对长期记忆中的敏感信息进行过滤。
- 用户 ID 与会话 ID 用于数据逻辑隔离，不等同于身份认证或访问授权。

## 十、当前边界与后续优化

本项目为面向企业知识库问答场景的 AI 应用后端原型，目前以单机运行及核心业务流程验证为主。

后续可根据实际业务需求进行以下扩展：

- BM25 与向量混合检索。
- Reranker 检索结果重排序。
- 扩展评估数据集与独立验证集。
- 完善用户身份认证与访问权限控制。
- 增加工具调用能力及动态工具选择。
- 优化并发处理、模型调用延迟及 Token 消耗。
- 扩展 PDF 等多格式文档解析能力。

上述扩展方向不属于当前已实现功能。