# FastAPI + DeepSeek V4 Flash Supervisor 多 Agent 客服 Demo

## 编排与安全边界（v0.2）

系统使用有界的 **Supervisor → Worker → Validator DAG**，不是自由群聊：每轮 Supervisor LLM 仅能从允许的 Worker 中选择一个；Worker 仅能看到本职所需输入，并返回 `WorkerReport` 固定 schema；Validator 在每条边上执行 schema、证据、权限和写操作规则。单个用户请求最多运行 **3 轮**，全流程 `max_tokens` 上限为 **128000**；重复 Worker 产出相同事实会以 `no_new_information` 硬停止，输入 `exit` 会显式终止并取消待确认操作。

| Worker | 专属工具 | 职责 |
|---|---|---|
| `knowledge_agent` | `query_knowledge_sql` | 生成受限只读 SQL，经应用验证和参数化编译后检索知识文档，并引用文档编号 |
| `recommendation_agent` | `search_products` | 从受控公共商品目录中推荐 1 至 3 个商品；意图不明确时结合已脱敏用户画像，无画像时先给出目录推荐，用户不满意后追问使用场景 |
| `order_agent` | `list_owned_orders`, `get_owned_order` | 在认证客户的订单集中定位并查询订单 |
| `refund_agent` | `prepare_refund`, `submit_refund` | 校验退款资格，由 LLM 理解确认意图后幂等提交退款 |
| `account_agent` | `register_account_identity`, `verify_account_identity`, `change_account_password`, `get_account_info` | 为当前认证用户注册账户身份、验证身份、修改密码和查看脱敏账户信息 |
| `handoff_agent` | `open_handoff_ticket` | LLM 提取规范字段并进行语义去重后创建人工工单 |

请求先经过 API 认证取得客户身份和 `customer_no`，再由 LLM 优先、规则降级的意图识别器分类。订单号明确时，数据库在同一条联表查询中同时用 `order_no` 与认证客户的 `customer_no` 过滤；订单号未提供时，`order_agent` 先查询该客户的订单数量：零笔时说明无订单，恰好一笔时自动定位该订单，两笔及以上才要求用户补充订单号。命中的订单行会在工具层立刻标准化并拆分为三种边界：公开摘要供 Supervisor 和 API 轨迹使用、仅含数据库订单 ID 的私有工作流数据供退款流程使用、以及仅含允许业务字段的 LLM 上下文。`order_agent` 不接收原始数据库行。LLM 根据用户意图、原始问题和 LLM 上下文返回 `answer` 与 `used_fields` 的严格 JSON；输出无法通过结构校验时回退到确定性答复。LLM 不能执行数据库查询、决定授权范围或收到客户标识字段。`quantity` 为订单必填正整数，历史订单迁移时默认补为 `1`。

每个 Worker 和 Supervisor 均有独立系统提示词；`ToolScope` 在运行时拒绝未授权工具调用，而不是仅依赖提示词约定。Supervisor 接收的是结构化摘要（已验证 facts、证据、Worker 摘要和待确认状态），不接收完整对话广播。

### 数据访问边界

订单、商品、退款、账户和工单数据访问由 `CustomerServiceTools` 的固定工具契约和 `Database` 中的参数化 SQL 完成；LLM 不生成或执行这些 SQL。`knowledge_agent` 是唯一例外：它可生成 `knowledge_documents` 的只读查询文本，但应用只接受固定列、`active = 1`、最多四个 `LIKE` 条件、允许排序字段和 `LIMIT 1..5` 的语法。应用重新将筛选值绑定为参数后才执行，拒绝写操作、多表、子查询、注释和任意表/列访问。商品推荐看到的是 `search_products({query: string, profile: object, limit: integer}) -> {products: [...]}` 的输入输出契约与返回目录，而不是 `products` 表的 SQL。

人工转接由 LLM 输出 `category`、稳定 `topic` 和可选 `order_no` 的严格 JSON。系统使用认证客户编号与这些规范字段生成幂等键；同一客户针对同一语义问题的不同表述会复用同一张工单。LLM 不可用时使用规则分类降级。

退款闭环为：`订单归属查询 → 退款资格校验 → 用户回复 → LLM 结构化判断确认、等待或取消 → 使用已核验的待确认数据和幂等键创建申请`。LLM 只能决定待确认退款的用户语义，不能生成金额、订单或客户数据，也不能直接调用数据库。退款资格、归属、内部订单 ID、客户 ID 与金额会在待确认状态中保留；确认提交不再次查询订单。

### API 认证与幂等

`/chat`、会话和知识查询需要 `Authorization: Bearer <TOKEN>`。客户可在完成账户身份注册后调用 `POST /auth/login` 以 `user_id` 和密码换取一小时有效的签名 Bearer Token；该 Token 在每次请求时都会确认账户仍有效。修改密码会使此前签发的全部密码登录 Token 立即失效。所有 `/db/*` 写接口要求管理员角色和 `Idempotency-Key`。客户写退款必须走聊天确认工作流；`/db/refunds` 是管理员修复接口。

通过环境变量 `CUSTOMER_SERVICE_API_KEYS` 配置生产密钥，例如：

```bash
export CUSTOMER_SERVICE_API_KEYS='{
  "customer-secret": {"user_id":"u-1","customer_no":"CUST-001","role":"customer"},
  "admin-secret": {"user_id":"ops-1","role":"admin"}
}'
```

未配置时仅为本地演示提供 `demo-customer-token` 与 `demo-admin-token`，不得用于生产。前端通过 `VITE_CUSTOMER_SERVICE_API_KEY` 传入演示 Token；生产应由自己的身份提供方签发短期 Token，而不是把长期密钥打包到浏览器。

密码登录 Token 使用 `AUTH_TOKEN_SECRET` 进行 HMAC-SHA256 签名。生产环境必须设置足够长的随机值，并让所有应用实例共享该值；未设置时仅使用开发环境默认值。演示 API Key 只用于客户开户前的受控引导和管理员操作，生产环境应替换为邀请、短信验证码、企业单点登录或其他独立的开户证明流程。

### 账户操作

`account` 意图会固定路由到 `account_agent`。`account_agent` 先根据用户的自然语言选择一个受限账户工具；密码不应放在 `message` 中，而应放在 `/chat` 请求的 `account_operation` 结构化字段。该字段只在当前请求内提供给账户工具，不发送给 LLM，也不写入对话消息、工具调用轨迹或会话状态。账户身份只能绑定到当前 Bearer Token 已认证的 `user_id` 和 `customer_no`，不能通过聊天操作其他用户。

```json
{
  "session_id": "account-1",
  "message": "请帮我注册账户身份",
  "account_operation": {
    "password": "ExamplePass123"
  }
}
```

`account_agent` 的 LLM 会在受限工具中选择 `register_account_identity`、`verify_account_identity`、`change_account_password`、`get_account_info` 或不调用工具。注册和身份验证使用 `password`；改密码使用 `current_password` 与 `new_password`；查看账户信息不需要 `account_operation`。密码要求 12 至 128 个字符，且至少包含一个字母和一个数字。服务只保存 PBKDF2-HMAC-SHA256 加盐哈希，不保存明文密码；返回的电话和邮箱会脱敏。

注册完成后，可使用密码登录：

```bash
curl -X POST http://127.0.0.1:8000/auth/login \
  -H 'content-type: application/json' \
  -d '{"user_id":"demo-user","password":"ExamplePass123"}'
```

响应中的 `access_token` 可作为 `Authorization: Bearer <access_token>` 用于后续聊天请求。改密码后，旧密码和用旧密码取得的登录 Token 都会失效。

## 异步调用链

HTTP 请求通过 `await orchestrator.chat(...)` 进入 LangGraph `ainvoke`；图节点、Worker、意图识别、工具接口、分层记忆和 LLM 接口均为协程。直接在 Python 中调用这些接口或实现自定义 LLM/MemoryStore 时，也必须使用 `async def` / `await`；HTTP API 格式不变。

DeepSeek 使用 `httpx.AsyncClient`，Pi 使用异步子进程并在超时或取消时终止、回收进程，Redis 使用 `redis.asyncio` 并在首次连接失败时降级到内存。SQLite 事务、PBKDF2 密码哈希和本地 RAG/Chroma 仍使用同步适配器，通过 `run_blocking` 在线程池中执行；它们不会在请求事件循环中运行，但并未替换为原生异步数据库驱动。数据库事务继续完整地在一个线程内完成，取消请求不会中断已经开始的同步事务。

同一进程内，同一会话的聊天轮次通过异步锁串行处理；不同会话可以并发。多进程部署仍需共享存储和跨进程的会话锁或 CAS。

运行测试时使用新的隔离数据库，避免污染演示数据：

```bash
DATABASE_URL="$(mktemp -u /tmp/myagent-tests-XXXXXXXX.db)" RAG_USE_LOCAL_MODELS=0 python -m pytest -q -W error
```

测试覆盖业务流程、慢模型期间的跨会话并发、慢数据库期间的健康检查、同会话顺序、Redis 异步调用及降级、模型 HTTP 错误和取消、Pi 超时和取消后的进程回收。测试中的外部模型与 Redis 使用替身，无需密钥或付费调用。

## 快速启动

```bash
cd code/zzh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export DEEPSEEK_API_KEY='你的 DeepSeek API Key'
# 可选：显式启用已下载的 SentenceTransformers / CrossEncoder；默认使用确定性本地降级。
export RAG_USE_LOCAL_MODELS=1
uvicorn app.main:app --reload
```

### React 前端

另开一个终端：

```bash
cd code/zzh/frontend
npm install
npm run dev
```

浏览器访问 `http://127.0.0.1:5173`。前端会将 `/api/*` 代理到 FastAPI 的 `http://127.0.0.1:8000`，展示聊天结果、Agent 工具调用轨迹、RAG 运行状态和检索评测指标。

启动后访问 `http://127.0.0.1:8000/docs`，或调用：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'content-type: application/json' \
  -H 'Authorization: Bearer demo-customer-token' \
  -d '{"session_id":"demo-1","message":"帮我查订单1001的物流"}'
```

## 压力测试

项目提供 Locust 脚本 [`loadtest/locustfile.py`](loadtest/locustfile.py)，以不同权重模拟知识问答、商品推荐、订单物流查询、退款资格核验/确认和人工转接。每次任务使用唯一 `session_id`，并将 HTTP 失败、空回复、路由错误、退款未进入确认态等记为失败样本。它既可测接口时延和吞吐，也能暴露 Agent 路由和闭环流程的回归。

**必须在隔离环境运行。** 脚本默认 `LOADTEST_ENABLE_WRITES=0`：退款只执行“准备并等待确认”，人工转接不执行。只有测试数据库可随时销毁时，才能明确设为 `1`；退款确认和人工转接会创建真实的测试记录。不要对生产地址、生产 Token 或日常演示数据库执行写压测。

安装压测依赖并在一个终端启动隔离实例：

```bash
cd code/zzh
. .venv/bin/activate
pip install -r requirements-loadtest.txt

# 不设置 DEEPSEEK_API_KEY 时会测本地 fallback 链路；设置后会产生真实模型调用、成本和限流。
export DATABASE_URL=data/loadtest.db
export REDIS_URL=redis://127.0.0.1:6379/1  # 推荐；未配置时会使用单进程内存会话
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

`requirements-loadtest.txt` 只包含 Locust；运行被压服务的 Python 环境仍需先按“快速启动”安装 `requirements.txt`。这样压测客户端可以单独放在另一台机器或独立虚拟环境中。

另一个终端执行只读/半闭环基线压测：

```bash
cd code/zzh
. .venv/bin/activate
mkdir -p loadtest/reports
locust -f loadtest/locustfile.py --host http://127.0.0.1:8001 \
  --headless -u 20 -r 2 -t 5m --html loadtest/reports/baseline.html
```

如需验证完整退款提交和人工工单的写路径，只能针对上面的隔离数据库额外设置：

```bash
export LOADTEST_ENABLE_WRITES=1
locust -f loadtest/locustfile.py --host http://127.0.0.1:8001 \
  --headless -u 10 -r 1 -t 2m --html loadtest/reports/write-flow.html
```

可通过 `LOADTEST_API_KEY`、`LOADTEST_USER_ID`、`LOADTEST_ORDER_NO` 和 `LOADTEST_REFUND_ORDER_NO` 覆盖演示身份与订单。运行时应观察 RPS、成功率、P50/P95/P99、错误类型、CPU/内存、SQLite 锁竞争或 Redis 延迟，以及 Agent 特有的平均轮次、fallback/Validator 拒绝率、退款确认前写入率（必须为零）和同一幂等键是否只生成一条退款。Locust 的 HTML 报告提供端到端 HTTP 指标；要分析 LLM、检索、SQL、Redis 分段耗时，生产环境还应补 OpenTelemetry/Prometheus 埋点。

当前 SQLite 和内存会话仅适合单进程 Demo。多 worker/多实例压测时必须配置共享 Redis，且应迁移 PostgreSQL 并为同 session 更新增加锁或 revision/CAS，避免状态 last-write-wins。

## 目前实现

- FastAPI API：健康检查、Agent/工具目录、聊天、会话查询和清理；
- 有界 Supervisor DAG：Supervisor 每轮选择一个 Worker，最多 3 轮，并经过结构化 Validator；
- 角色能力隔离：知识、订单、退款、人工转接 Worker 有独立系统提示词和独立 ToolScope；
- 本地工具调用：查询订单、检查退款资格；
- 多轮记忆：按 `session_id` 保存用户和 Agent 消息；
- 高风险动作保护：退款必须由已认证客户明确确认，并携带确认令牌和幂等键后才执行写操作；
- DeepSeek LLM：固定调用 `deepseek-v4-flash`，通过 `DEEPSEEK_API_KEY` 注入密钥；没有密钥时使用确定性 Supervisor fallback；
- 数据层：默认创建 `data/customer_service.db` SQLite 数据库，启动时自动建表并写入演示数据；
- 业务表：客户、账户凭据、产品、订单、物流、退款申请、客服工单、知识文档；
- 数据库 API：`/db/customers`、`/db/products`、`/db/orders`、`/db/refunds`、`/db/tickets`、`/db/knowledge`；
- 知识 SQL：`knowledge_agent` 先生成受限只读 SQL，应用验证并参数化编译后执行，再将命中文档作为上下文交给 DeepSeek；`/db/knowledge/search?q=...` 保留为混合 RAG 检索 API；
- 商品推荐：`product_recommendation` 意图进入 `recommendation_agent`。该 Agent 只能调用只读 `search_products`，LLM 仅能从返回的目录编号中挑选商品并说明理由；系统固定输出名称、编号、分类、说明和规格特点。没有明确商品需求且没有画像时，先按目录优先级推荐三款；用户表示不满意后才询问使用场景；
- 混合检索：关键词与向量召回并行执行，通过 RRF 融合、去重与重排输出最终文档；Chroma、SentenceTransformers、CrossEncoder 和 Redis 均有本地降级路径；
- 检索评测：`GET /eval/retrieval` 输出 Recall@K、MRR、nDCG@K 和逐条用例结果；
- 测试覆盖：启动健康检查、Agent 路由、工具调用、退款确认、人工转接、记忆和会话清理。

当前内存存储、示例订单和本地 fallback 仅用于 Demo；生产环境应替换为 Redis/PostgreSQL、真实业务 API、MCP Server、认证/权限和审计存储。模型固定为 `deepseek-v4-flash`，不要把 API Key 写进代码或提交到 Git。

### 数据库与 RAG

当前使用标准库 `sqlite3`，不要求现在就部署外部数据库。数据库路径由 `DATABASE_URL` 控制，默认是 `data/customer_service.db`。数据库访问集中在 `app/database.py`，业务输入/输出模型集中在 `app/db_models.py`，后续迁移 PostgreSQL 时可以替换 Database 实现而不改变 Agent 工具和 API Schema。

结构化业务查询、知识 SQL 和 RAG 查询是三条不同链路：订单、客户、物流、退款、工单使用固定 SQL；`knowledge_agent` 可针对 `knowledge_documents` 生成受限只读 SQL；`/db/knowledge/search` 使用混合 RAG。知识 SQL 不直接执行模型文本，而是验证后编译成参数化 SQLite 查询；模型不可用或 SQL 被拒绝时，使用应用生成的安全回退查询。当前 RAG 是可运行的关键词检索基线，生产环境可以在不改接口的情况下替换为向量检索和重排序。

### 混合 RAG、Redis 与评测

`app/rag.py` 实现完整的检索编排：查询改写生成多个查询变体，SQLite 关键词召回和 Chroma 向量召回并行执行，基于 RRF 融合并按文档编号去重，最后使用 CrossEncoder 重排。配置并安装 `sentence-transformers` 后会使用 `BAAI/bge-small-zh-v1.5` 做 Embedding、`BAAI/bge-reranker-base` 做重排；模型未下载时使用确定性本地向量和词法重排，让开发与测试不依赖模型下载。

设置 `REDIS_URL` 且 Redis 可连接时，会话消息自动写入 Redis 并设置 TTL；Redis 不可用时回退到内存存储。检索专项测评数据在 `app/eval_data/retrieval_cases.json`，可通过 `/eval/retrieval?k=5` 查看 Recall@K、MRR 和 nDCG@K。
