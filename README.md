# AI 助手工作基础版

这是从原始模块化代码逐步升级得到的工作基础版，不依赖 LangChain、
LangGraph 或 LlamaIndex。原来的核心调用顺序保持不变：

```text
WebSocket
→ History / Memory
→ RAG
→ Prompt
→ LLM
→ Tool Calling
→ 保存数据
→ 返回回答
```

## 这次升级解决了什么

- 使用 SQLite 按 `user_id`、`conversation_id` 隔离 History 和 Memory。
- Memory 从关键词匹配升级为自然语言事实抽取。
- 记忆操作经过字段、类型、长度和数量校验，支持新增、修改、删除。
- RAG 支持段落优先切块、稳定 ID、重复启动去重和旧块删除。
- 检索结果包含来源、chunk 序号、距离和相似度。
- LLM 超时、网络、HTTP、非 JSON 和响应缺字段都有明确错误。
- Tool Call 统一校验参数，不再暴露假联网工具。
- Agent 最多执行三步，并阻止相同工具调用无限重复。
- WebSocket 中的同步 LLM/RAG 工作放入线程，避免直接阻塞事件循环。

## 文件职责

| 文件 | 职责 |
| --- | --- |
| `main.py` | FastAPI、WebSocket、用户输入与错误边界 |
| `agent_service.py` | Prompt、LLM、工具循环和回答生成 |
| `llm_service.py` | 调用模型并校验网络响应 |
| `tools_service.py` | 工具注册、参数校验与执行 |
| `rag_service.py` | 文档入库、更新、删除和检索 |
| `memory_service.py` | 自然语言记忆抽取与更新 |
| `history_service.py` | 会话历史读取和保存 |
| `storage_service.py` | SQLite 连接和建表 |
| `prompt_builder.py` | 组装 Memory 和 RAG 上下文 |
| `config.py` | 环境变量和普通配置 |

## 本地运行

```bash
python -m venv .venv
```

激活虚拟环境后安装依赖：

```bash
pip install -r requirements.txt
```

复制 `.env.example` 为 `.env`，填写 `ARK_API_KEY`，然后启动：

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

WebSocket 示例地址：

```text
ws://127.0.0.1:8000/ws?user_id=demo-user&conversation_id=demo-chat
```

`user_id` 是用户隔离标识，`conversation_id` 是一次会话的隔离标识。
它们当前用于演示数据隔离，不等同于登录认证。

## 运行测试

测试不会访问真实 LLM、互联网、SentenceTransformer 或 ChromaDB：

```bash
python -m unittest discover -s tests -v
```

## 你需要能讲清楚的重点

1. 为什么不能让所有用户共用一个 `memory.json`。
2. `update_memory()` 如何从自然语言得到受控操作。
3. 为什么模型输出 JSON 后仍要由 Python 校验。
4. RAG 为什么需要稳定 ID，以及文档变化后怎样删除旧块。
5. Tool Call 为什么必须校验 `id`、`name` 和 `arguments`。
6. Agent 为什么要限制最大步数并检测重复调用。
7. 为什么错误回答不能保存成正常 assistant 历史。

## 当前边界

- 当前只有计算器工具，没有伪造的联网搜索。
- Memory 抽取会增加一次模型调用，应关注延迟和调用成本。
- SQLite 适合单机项目；多实例部署后才需要学习更完整的数据库方案。
- `user_id` 还不是认证系统，不能直接当作公网多租户产品。
- 暂未加入复杂 PDF、混合检索、Reranker、多智能体和 Kubernetes。
