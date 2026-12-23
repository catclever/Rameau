# Rameau

运行于私有云 **PVE（Intel i7-1165G7 + Iris Xe 核显）** 的全自动音频逆向工程、智能定调与练琴辅助中枢。

打通「联网找歌 / 本地音频 → 伴奏分离与扒谱 → 智能定调与多乐器指法 → 本地深度重编（Guitar Pro 8 / Sonic Visualiser / OnSong）」的完整链路。

## 仓库结构

```text
Rameau/
├── backend/              # FastAPI + SQLite 持久化任务队列 + 独立 Worker（uv 管理）
│   ├── pyproject.toml
│   ├── .env.example
│   ├── src/rameau/
│   │   ├── config.py     # 运行配置（数据目录、DB 路径、OpenVINO 设备）
│   │   ├── db.py         # SQLite 连接与表结构（WAL 模式、原子抢占）
│   │   ├── schemas.py    # API 请求/响应模型
│   │   ├── main.py       # FastAPI 应用与 /api/v1 路由
│   │   ├── worker.py     # 独立后台 Worker（轮询 SQLite 任务表）
│   │   ├── services/     # 双轨入库、ChordPro 解析、任务编排
│   │   └── engines/      # AI/DSP 引擎适配器（懒加载重型依赖）
│   └── tests/            # pytest 单元测试
├── docs/
│   ├── design.md         # 产品与算法完整设计蓝图
│   └── architecture.md   # 工程架构、拓扑与队列设计说明
├── data/                 # 运行时持久化产物目录（已忽略）
├── mutagen.yml           # Mac <-> PVE 双向同步配置
└── .vscode/settings.json # 项目主题色（古铜松香棕 #8C6239）
```

> `frontend/`（纯客户端 Web 交互工作台）将在后端核心接口稳定后初始化。

## 快速开始（PVE / Linux，使用 `uv`）

```bash
cd backend
cp .env.example .env
uv sync

# 运行测试
uv run pytest

# 启动 API 服务（终端 1）
uv run uvicorn rameau.main:app --host 0.0.0.0 --port 8000 --reload

# 启动后台 Worker（终端 2）
uv run rameau-worker
```

## 文档

- [设计蓝图（docs/design.md）](docs/design.md)
- [工程架构与 PVE 拓扑（docs/architecture.md）](docs/architecture.md)
