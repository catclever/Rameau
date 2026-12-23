# Rameau 工程架构与拓扑说明

本文件记录 Rameau 当前落地的工程决策与目录规范；完整产品、算法与硬件算力规划见 [design.md](design.md)。

## 1. 开发与运行拓扑（PVE-Native）

- **权威仓库与运行宿主**：PVE `Antigravity`（`/root/Projects/Rameau`，Intel i7-1165G7 + Iris Xe 核显）。
- **本地 Mac 端**：`/Users/kael/Projects/Rameau`，仅作为编辑镜像端，通过根目录 `mutagen.yml`（`two-way-resolved`）与 PVE 双向同步；不在 Mac 本地初始化 Git。
- **远端仓库**：GitHub 公开仓库 `https://github.com/catclever/Rameau`。
- **运行时数据目录**：`data/`（仅 PVE 本地持久化，`.gitignore` 与 `mutagen.yml` 均排除大文件与干音产物）。

## 2. 后端分层（`backend/`）

使用 Python 3.11+ 与 `uv` 管理，采用标准 `src/` 布局：

- `rameau.config`：基于 `pydantic-settings` 的环境变量配置（`RAMEAU_` 前缀）。
- `rameau.db`：SQLite 连接封装与 Schema 初始化。开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA foreign_keys=ON`。
- `rameau.schemas`：API 契约（歌曲、双轨入库请求、任务状态、资产清单）。
- `rameau.services`：业务编排层（`songs` / `chordpro` / `jobs`）。
- `rameau.engines`：6 大核心计算引擎与导出的适配器边界（`demucs_sep`、`chordino`、`basic_pitch_ext`、`crepe_pitch`、`quantizer`、`key_align`、`exporter`）。所有重型 ML/DSP 依赖（OpenVINO、ONNX Runtime、Demucs、Basic Pitch、CREPE、Chordino、librosa、music21、pyrubberband）统一采用可选依赖组与**懒加载**，确保核心 API 与任务队列测试在无模型权重的环境中可秒级通过。
- `rameau.main`：FastAPI 服务入口（`/api/v1/health`、`/api/v1/songs`、`/api/v1/songs/from-chordpro`、`/api/v1/jobs`）。
- `rameau.worker`：独立 Python 后台进程（`uv run rameau-worker`），零 Redis 依赖。

## 3. SQLite 持久化任务队列设计（零 Redis）

针对家用 PVE 低并发、单机重推理场景，采用 SQLite `jobs` 表 + 独立 Worker 进程：

- **原子抢占**：Worker 通过 `BEGIN IMMEDIATE` 事务查询最老的 `queued` 任务并原子更新为 `running`（记录 `worker_id`、`attempts`、`locked_at`），避免多 Worker 并发重复消费。
- **状态机**：`queued` → `running` → `completed` / `failed`（支持 `progress` 0–100 与 `stage` 字段供前端轮询）。
- **崩溃恢复**：Worker 启动时及周期性检查超时的 `running` 任务（`locked_at` 超过租约时间），在未超过 `max_attempts` 时重置回 `queued`，否则标记 `failed`。
- **数据表概览**：
  - `songs`：曲目元信息（`source_type`: `audio` | `chordpro`，原调 `original_key`，ChordPro 正文等）。
  - `jobs`：异步推理/导出任务记录（关联 `song_id`，支持 `job_type` 如 `analyze_audio`、`align_vocal`、`export_bundle`）。
  - `assets`：持久化缓存资产索引（`stem_vocals`、`chords_json`、`vocal_pitch_npy`、`score_musicxml` 等）。

## 4. 后续里程碑

1. 在 `backend/pyproject.toml` 引入可选依赖组（`audio` / `openvino` / `export`）并逐个打通 6 大引擎。
2. 编写 PVE `docker-compose.yml`（透传 `/dev/dri` 给 Iris Xe 核显）与模型缓存挂载。
3. 初始化 `frontend/` 纯客户端 Web 工作台（对接 `/api/v1` API 与全局 Key 状态总线）。
