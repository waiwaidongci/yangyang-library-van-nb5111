# 流动图书车站点便笺分流

石渚流动图书车两名线路协调员和一名回电员的纯后端工作流。车辆返站后收回乡镇停靠点的便笺。旧流程按第一个关键词把便笺分到改站通知、还书交接和大字阅读服务。同一张卡可能混写两个主题，错分到下一趟才发现，回电席位又有限。向三个交接岗分发建议便笺箱，另按下一趟到站时间、站点轮候与模型不确定性分配有限回电名额。

## 目录结构

```text
├── backend/                   构建 FastAPI 服务和后台计算进程
│   ├── migrations/            PostgreSQL 建表脚本，定义用户、数据集、计算任务和审核记录
│   ├── scripts/               装载演示账号和样本数据
│   │   └── seed_demo.py       创建演示用户并导入本项目的样本批次
│   ├── src/                   API 和后台任务共用的 Python 源码
│   │   ├── app.py             FastAPI 应用入口，挂载路由和中间件
│   │   ├── worker.py          后台进程入口，领取并执行队列中的计算任务
│   │   ├── domain/            流动图书车站点便笺分流的输入约束、算法和样本生成逻辑
│   │   │   ├── contract.py    定义观测字段、取值范围和计算参数
│   │   │   ├── algorithm.py   实现多项式朴素贝叶斯分类
│   │   │   └── fixture.py     生成演示用的合成观测数据
│   │   ├── models/            读写 PostgreSQL 中的用户、数据集、任务和审计记录
│   │   ├── routes/            提供登录、数据集导入、任务查询和结果审核接口
│   │   ├── schemas/           校验数据集和计算任务的请求字段
│   │   └── services/          处理数据导入、执行计算，并导出审核通过的结果
│   ├── Dockerfile             构建 API 和后台进程共用的镜像
│   └── requirements.txt       后端 Python 依赖
├── gateway/                   Nginx 入口配置，将 HTTP 请求转发至后端 API
└── docker-compose.yml         配置网关、API、后台进程、PostgreSQL 和 Redis
```

## 本机启动

```bash
cp .env.example .env
python3 -c 'import pathlib,secrets; p=pathlib.Path(".env"); s=p.read_text(); p.write_text(s.replace("replace-with-a-random-string-of-32-or-more-characters",secrets.token_hex(32))); p.chmod(0o600)'
docker compose up -d --build --wait
curl --fail http://127.0.0.1:18296/healthz
curl --fail http://127.0.0.1:18296/api/workflow
```

直接访问 API 使用端口 19296，通过网关使用 18296，PostgreSQL 映射至 17796。所有对外端口绑定到回环地址。`/openapi.json` 提供请求与响应结构。Redis、PostgreSQL、API、后台作业和 Nginx 网关各自带健康检查。

首次启动会按 `SEED_DEMO=true` 准备 `shizhu-van-stop-slips-W07.json` 的合成观测及三种角色。可在容器里执行 `docker compose exec -T backend python -m scripts.seed_demo` 重跑装载。密码 `Local-library-2026!` 仅供本地演示。非演示部署应设置独立的 `JWT_SECRET` 和 `POSTGRES_PASSWORD`，禁用 `SEED_DEMO`，并按部署环境配置 TLS。手工清理使用 `docker compose down`。只有明确要清除本地数据时才加 `-v`。

| 用户 | 角色权限 |
|---|---|
| analyst | 导入观测、提交计算、浏览并下载已发布产物 |
| reviewer | 审核门槛、记录最终结论、读取审计、下载已发布产物 |
| reader | 查看观测、运行摘要和已发布产物 |

## 按班次交接

1. 分析员在 08:30 从 `POST /api/auth/login` 获得令牌。
2. 值班员通过 `GET /api/mobile-library-stop-slips` 定位 `shizhu-van-stop-slips-W07.json`。自有批次通过 `POST /api/mobile-library-stop-slips` 以名称和 JSON 行导入。
3. 通过 `POST /api/runs` 提交 `dataset_id` 及可选 `parameters`。重复请求复用 `Idempotency-Key`。
4. 运行从 `queued` 进入 `running`，最终保存 `succeeded` 或 `failed`。使用 `GET /api/runs/{id}` 获取结果。该结果的 `handoff.review_ids` 列出待复核项。
5. 审核员检查 多项式朴素贝叶斯分类 指标 `holdout_macro_f1`。门槛为 ≥ 0.78，低质量输出只能拒绝。
6. 审核员向 `PUT /api/runs/{id}/review` 写入 `approve` 或 `reject` 及说明。
7. 下游从 `GET /api/runs/{id}/release` 取带输入 SHA-256 的发布清单，并从同前缀的 `release.csv` 获取观测级或特征级交付。

登录请求样例

```bash
curl --fail http://127.0.0.1:18296/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"analyst","password":"Local-library-2026!"}'
```

后续请求需提供 `Authorization: Bearer <access_token>`。读接口使用 `limit`、`offset` 分页。数据名称在同一工程内唯一，重复上传相同内容返回同一批次 ID。

## 容量约束交接

审批通过后，`GET /api/runs/{id}/release/mobile-library-inbox?capacity=5` 生成本班次计划。
容量接受 0–500 的整数。容量为 0 时交接项为空，同时保留本批的需求摘要。下游可用返回的输入 SHA-256 定位源批次。

18:10 回车后，协调员从已打标卡片和未派便笺分别录词簇计数，只留站点和六个计数，不收读者身份与原文。
历史已确认便笺按交接箱分层留出四分之一，宏平均 F1 达标后再用全部确认件拟合。零词簇和类别不明由作业拦截。
每类词频以加一平滑估计，输出三路建议中的首选、次选和能解释首选相对次选的计数项。置信阈值决定分给回电员的候选。
`capacity` 表示可拨打的回电次数。先为各候选站点排一张便笺，同一轮按下一次到站剩余时间排序。
可比较容量 0 与 5 的返回值，核对未排回电、各站分配和直接交接箱数量。

## 大字书装车出车前回读

审批通过的分类器还用于下一程：一张大字阅读便笺兑一册大字书。`src/domain/borrow_probability.py` 复用同一套固定种子的多项式朴素贝叶斯流程（25% 分层留出、宏平均 F1 ≥ 0.78 门槛、再用全部确认件拟合），取每张待办卡的 `accessible-reading` 后验作为该卡独立的借书概率 `p_i`。

`src/domain/loading.py` 按卡独立汇总各站需求 `D_s = Σ Bernoulli(p_i)`，用泊松-二项卷积精确计算 `K_s = max(0, D_s - a_s)` 的缺册分布与风险；分配规则为：

1. **封袋锁定**：封袋书只能送袋面写明的站，袋内册数计入该站锁定装车数，不参与散书重排。
2. **远站底线**：`visit_interval_days >= 14` 的隔周远站，封袋+散书合计至少 1 册。
3. **少空手**：剩余散书逐册分给边际减缺最大的站，`Δ(a)=P(D>a)`（期望缺册是离散凸函数，该贪心即期望空手读者数 `Σ E[K_s]` 的精确最优）；同值先远站、再按 `order` 线路顺序。
4. **短交重排**：库房短交只压缩散书预算（W07 情景计划 14 册、实交 11 册 = 封袋 6 + 散书 5），封袋不动，按新预算重跑分配，并在报告中给出计划/实际对照。
5. **并发与重试**：`src/domain/packing.py` 的 `PackingLedger` 用锁内检查-提交保证封袋与短交并发时 `已扣 ≤ 容量`；每个扣书动作带幂等键，重试同键同载荷只回放不重复扣书，同键异载荷报冲突。

W07 出车情景（六个 `loop-*` 站，loop-3/loop-5 为隔周远站，四个封袋）固化在 `src/domain/loading_fixture.py`。生成出车前回读（JSON + Markdown + 台账日志）：

```bash
cd backend
python -m scripts.plan_loading
# 也可直接运行：python scripts/plan_loading.py
```

产物写入 `backend/data/`：`loading-scenario-W07.json`（情景输入）、`departure-readback-W07.json`（按站封袋/待装册数、缺册分布、风险等级、逐条理由、短交对照、不变式、台账）、`departure-readback-W07.md`（司机/协调员回读文档）、`packing-journal-W07.json`（幂等扣书日志与并发自检）。也可用自定义情景与观测：`python scripts/plan_loading.py --scenario path/to/scenario.json --rows-json path/to/rows.json --out-dir out/`。

服务运行时同样提供只读接口（不依赖数据库）：`GET /api/loading/departure-readback` 返回完整报告，`GET /api/loading/departure-readback.md` 返回 Markdown 回读；`/api/workflow` 列出这两个路由。领域逻辑与并发台账由 `backend/tests/test_loading.py` 覆盖（含与暴力枚举对照的泊松-二项分布、贪心与全枚举最优性、线程并发不超装、重试去重、CLI 产物与路由）：

```bash
cd backend && python -m pytest tests -q
```

## 观测与算法

每行均需提供批次内唯一的 `id`。范围、参数默认值和错误由 `/api/workflow` 与 API 共同约束。

| 字段 | 输入范围 |
|---|---|
| `stop` | 类别字符串 |
| `service_minutes` | 0–1440 |
| `schedule_tally` | 0–20 |
| `venue_tally` | 0–20 |
| `return_tally` | 0–20 |
| `barcode_tally` | 0–20 |
| `large_print_tally` | 0–20 |
| `audio_tally` | 0–20 |
| `labeled_route` | 类别字符串 |

调优字段为 `review_confidence`。可查阅 `backend/src/domain/algorithm.py` 中的拟合、指标和导出字段。`fixture.py` 固定模拟数据随机种子，作业保存输入哈希及算法参数。演示数据用于验证代码和交接流程，门槛为该模拟团队的验收设置。

## 源码

- `backend/src/domain/` 定义观测、算法、复核门槛和样本。
- `backend/src/routes/`、`schemas/`、`services/`、`models/` 分别处理 HTTP、数据结构、业务和查询。
- `backend/src/worker.py` 执行后台任务。PostgreSQL 保存队列和领取租约，Redis 加速唤醒并执行请求配额。
- `backend/migrations/` 保存数据库约束。角色、作业状态及审核枚举同时见 `backend/src/enums.py`。

本地开发可在宿主机运行 Python 3.11。安装 `backend/requirements.txt` 并设置 `DATABASE_URL`、`REDIS_URL`、`JWT_SECRET` 后，在 `backend/` 执行 `uvicorn src.app:app` 及 `python -m src.worker`。也可以直接通过 Compose 验证完整工作流。

License: MIT
