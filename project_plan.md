# CourtSight — NBA 转播视频多目标追踪与 2D 战术小地图分析系统

> **Basketball Tracking & Tactical Minimap · Project Plan / Engineering Blueprint v1.0**
>
> 定位：面向 **AI / CV 工程师 + Data Science** 求职的作品集项目。
> 目标：把 NBA / CBA 全场 5v5 转播视频，自动转成 **可验证的结构化时空数据**（Parquet），并生成 **2D 战术小地图视频 + 战术统计 + 在线交互看板**。
>
> 本文档是整个项目的"唯一真相来源（Single Source of Truth）"。后续每个开发对话都应先读本文件，再按对应 Phase 执行。

---

## 目录

0. [项目一句话与核心卖点](#0-项目一句话与核心卖点)
1. [竞品调研与差异化定位](#1-竞品调研与差异化定位)
2. [已敲定的技术决策](#2-已敲定的技术决策)
3. [系统架构总览](#3-系统架构总览)
4. [数据契约（Data Contract）](#4-数据契约data-contract)
5. [仓库结构与工程规范](#5-仓库结构与工程规范)
6. [算力与成本编排](#6-算力与成本编排)
7. [数据集与防泄漏策略](#7-数据集与防泄漏策略)
8. [分阶段实施计划（Phase 0 – 9）](#8-分阶段实施计划phase-0--9)
9. [评估体系与消融实验](#9-评估体系与消融实验)
10. [风险清单与应对](#10-风险清单与应对)
11. [许可证与版权合规](#11-许可证与版权合规)
12. [求职包装：简历 / README / 面试](#12-求职包装简历--readme--面试)
13. [附录：球场几何、公式与术语](#13-附录球场几何公式与术语)

---

## 0. 项目一句话与核心卖点

**一句话**：输入一段 NBA 全场转播视频（30 秒 ～ 整场比赛），系统自动检测并追踪球员 / 裁判 / 篮球 / 篮筐，自动区分两队，把所有人和球映射到 2D 俯视球场，自动跳过回放 / 特写等无效镜头，并输出跑动距离、热力图、进攻 Spacing、空间控制（Voronoi）、2PT/3PT 出手分布等统计。

**五大核心卖点（简历主线）**

| # | 卖点 | 解决的真实痛点 | 对应 Phase |
|---|---|---|---|
| ① | **长视频机位门控状态机**（Broadcast View Gatekeeper）+ 流式管线 | 开源项目只能跑 15 秒干净片段，遇到回放/特写就崩 | P5 |
| ② | **鲁棒 2D 映射引擎**：自训球场关键点 + RANSAC + 几何校验 + 光流传播 + 时序平滑；**篮球空中视差修正** | 同类篮球项目标定覆盖率极低（PlaybookVision 仅 9.53%），小地图抖动、球飞出界 | P2 / P4 |
| ③ | **1280px 小目标篮球专项** + 跨架构消融（YOLO vs RF-DETR，640 vs 1280） | 通用 COCO 球模型对 15–25px 高速模糊篮球召回极低 | P2 / P7 |
| ④ | **SigLIP + UMAP + K-Means + 轨迹级投票** 无监督分队（对比 HSV 基线） | 颜色聚类受地板反光、光照影响，逐帧闪烁 | P3 / P7 |
| ⑤ | **工程闭环**：Parquet 数据契约、分阶段缓存、pytest、TrackEval 正规评测、ONNX/TensorRT FP16 Profiling、Cloud Run 在线看板 | 大多数作品集只有一段 MP4，没有指标、没有部署 | P7 / P8 |

---

## 1. 竞品调研与差异化定位

### 1.1 调研对象

| 项目 | 领域 | 技术栈 | 值得借鉴 | 局限（我们的机会） |
|---|---|---|---|---|
| YouTube/GitHub 教程复刻类（如 `HanaFEKI/AI_BasketBall_Analysis_v1`、`melih3774/AI-Basketball-Analysis` 等） | 篮球 | YOLO + ByteTrack + FashionCLIP/HSV + YOLO-Pose 球场点 + `findHomography` | 完整链路模板 | 无评估、无防抖、无长视频、速度数据失真 |
| `roboflow/sports` + Roboflow Basketball AI 系列 | 篮/足 | RF-DETR、SAM2、SigLIP+UMAP+KMeans、SmolVLM2 OCR | 现代模型选型、公开数据集 | 偏演示，SAM2 在 T4 上约 1–2 FPS，缺长视频与指标体系 |
| [`Sujar-Henry/pitch-replay`](https://github.com/Sujar-Henry/pitch-replay) | 足球 | RF-DETR + ByteTrack + 半自动标定 + Parquet + Skia 渲染 | **数据契约解耦**、`observed / carried` 严格区分、几何校验、空间控制、pytest | 依赖人工标定锚点；足球无"球在空中"问题 |
| [`mahin1-coder/PlaybookVision`](https://github.com/mahin1-coder/PlaybookVision) | 篮球 | YOLO11n + COCO 球模型 + ByteTrack + KaliCalib + DTW/HDBSCAN | **分阶段缓存 CLI**、SportsMOT + TrackEval 防泄漏评测、诚实的 Model Card | **标定覆盖率仅 9.53%**；球只投影到地面；战术聚类在真实视频上未跑出完整回合 |

### 1.2 我们的定位

> **吸收 `pitch-replay` 的数据契约与严谨统计 + `PlaybookVision` 的分阶段缓存与正规评测，正面攻克二者都没解决的：全自动标定覆盖率、篮球空中视差、长视频机位门控，并补齐推理加速与在线交付。**

不做的事情（刻意收敛范围，避免像 PlaybookVision 一样"做了但跑不出来"）：
- ❌ 不做球员真实身份识别（球衣号码 OCR 列为 Stretch Goal）
- ❌ 不做复杂战术套路自动识别（Pick & Roll 识别列为 Stretch Goal）
- ❌ 不做 3D 姿态 / 多机位融合

---

## 2. 已敲定的技术决策

| 维度 | 决策 | 备注 |
|---|---|---|
| 赛制 | **NBA / CBA 全场 5v5 为主**；架构通过 YAML 兼容 FIBA 球场尺寸 | 3v3 / 半场仅保留接口，不收集训练数据 |
| 主检测器 | **YOLO（YOLO26 / YOLO11 m 或 l）@ imgsz=1280**，单模型 4 类：`player / referee / ball / rim` | 你已熟悉 YOLO 训练与导出 |
| 对比检测器 | **RF-DETR**（消融实验） | 展示 CNN vs DETR 理解 |
| 追踪 | **ByteTrack**（主）/ BoT-SORT（对比） | 球单独用 Kalman + 物理门限，不走人类追踪器 |
| 球场关键点 | **YOLO-Pose（或 RF-DETR Keypoint）** 在 `basketball-court-detection-2` 上微调 | 与检测器解耦训练 |
| 分队 | **SigLIP 特征 + UMAP + K-Means(k=2) + 轨迹级多数投票**；HSV/Lab K-Means 作基线 | 前 N 分钟拟合一次后冻结 |
| 2D 映射 | RANSAC Homography + 几何合法性校验 + 光流帧间传播 + 关键点时序滤波 | 详见 Phase 4 |
| 长视频 | 流式逐帧 + 分块 Parquet 落盘 + 机位门控状态机 + 可配置 `stride` | 详见 Phase 5 |
| 数据产物 | Parquet（时序数据）+ JSON（元数据 / 诊断） | 详见 §4 |
| 交付 | ① 画中画战术视频（主画面 + 2D 小地图 + HUD）② Streamlit 交互看板 ③ Cloud Run 在线 Demo | |
| 推理部署 | 本地 RTX 4060：ONNX Runtime (CUDA EP) / TensorRT FP16 | 输出逐模块 Latency 表 |
| 周期 | **约 6 周**（每周 15–20 小时）；可压缩为 4 周（砍 Stretch Goals） | 见 §8 时间线 |

---

## 3. 系统架构总览

### 3.1 两层解耦架构

```mermaid
flowchart LR
    subgraph Extract["上游：感知层（GPU，只跑一次）"]
        V["视频 MP4"] --> S["shots：镜头切分 + 机位门控"]
        S --> D["detect：人/裁判/球/篮筐"]
        S --> K["court：球场关键点"]
        D --> T["track：ByteTrack + 球轨迹"]
        T --> TM["teams：SigLIP 分队"]
        K --> H["homography：RANSAC + 校验 + 光流 + 平滑"]
        TM --> P["project：脚底点 / 球状态机 → 球场坐标"]
        H --> P
    end
    P --> PQ[("Parquet 数据契约")]
    subgraph Analyze["下游：分析与展示层（CPU，秒级重跑）"]
        PQ --> ST["stats：距离/速度/Spacing/Voronoi/Shot Chart"]
        PQ --> R["render：画中画视频"]
        ST --> APP["Streamlit 看板"]
        R --> APP
    end
```

**设计原则**
1. **GPU 推理只跑一次**：上游所有结果写入 Parquet；下游调指标、改可视化不需要重跑模型。
2. **每个 Stage 可单独运行、可缓存**：输入（视频哈希 + 配置哈希 + 代码版本）不变则跳过。
3. **诚实优先**：插值 / 外推出来的数据必须带 `is_observed=False`，**不计入任何速度与距离统计**；标定失败的帧，球场坐标为 `NaN` 且 `valid_position=False`，绝不编造。
4. **配置驱动**：球场尺寸、阈值、模型路径全部来自 YAML，代码中不写死魔法数字。

### 3.2 CLI 设计

```bash
cs run   game.mp4 --out runs/game01 --config configs/default.yaml   # 全流程
cs shots game.mp4 --out runs/game01      # 单阶段，自动构建依赖
cs stats runs/game01                     # 只重算统计（无需 GPU）
cs render runs/game01 -o demo.mp4 --minimap bottom --hud
cs eval  --suite sportsmot --split val   # 评测套件
```

Stage 列表：`shots → detect → court → track → teams → homography → project → stats → render`

---

## 4. 数据契约（Data Contract）

> 所有坐标单位：**球场坐标 = 米**，原点在球场中心，x 轴沿长边（-14.325 ～ +14.325），y 轴沿短边（-7.62 ～ +7.62）。图像坐标 = 原始分辨率像素。

### 4.1 `frames.parquet`（每帧一行）

| 列名 | 类型 | 说明 |
|---|---|---|
| `frame_idx` | int32 | 原视频帧号 |
| `t_sec` | float64 | 时间戳 |
| `shot_id` | int32 | 镜头片段编号 |
| `view_state` | category | `MAIN` / `TRANSITION` / `NON_MAIN` |
| `view_reason` | string | 门控判定原因（如 `few_keypoints`, `closeup_scale`, `scene_cut`） |
| `processed` | bool | 是否被推理（受 `stride` 影响） |
| `h_valid` | bool | 本帧 Homography 是否可用 |
| `h_source` | category | `DETECTED` / `PROPAGATED` / `NONE` |
| `h_reproj_err_px` | float32 | RANSAC 内点平均重投影误差 |
| `h_n_inliers` | int16 | 内点数 |
| `H` | list<float32>[9] | 图像→球场单应性矩阵（行优先，`H[8]=1`） |

### 4.2 `tracks.parquet`（每帧每目标一行）

| 列名 | 类型 | 说明 |
|---|---|---|
| `frame_idx` | int32 | |
| `track_id` | int32 | 人类目标追踪 ID；球固定为 `-1` |
| `cls` | category | `player` / `referee` / `ball` / `rim` |
| `conf` | float32 | 检测置信度 |
| `x1,y1,x2,y2` | float32 | 图像框 |
| `team` | category | `A` / `B` / `REF` / `UNK` |
| `team_conf` | float32 | 轨迹投票占比 |
| `court_x, court_y` | float32 | 球场坐标（米），无效时 NaN |
| `valid_position` | bool | 坐标是否可信 |
| `is_observed` | bool | `True` = 真实检测；`False` = 插值/外推 |
| `ball_state` | category | 仅球：`POSSESSED` / `IN_FLIGHT` / `LOOSE` / `UNKNOWN` |
| `possessor_id` | int32 | 仅球：持球人 track_id，否则 -1 |

### 4.3 `events.parquet`

| 列名 | 说明 |
|---|---|
| `event_id`, `type` | `SHOT` / `POSSESSION_CHANGE` / `VIEW_PAUSE` / `VIEW_RESUME` |
| `frame_start`, `frame_end` | 事件帧范围 |
| `track_id`, `team` | 相关球员与球队 |
| `court_x`, `court_y` | 事件位置（如出手点） |
| `shot_zone` | `2PT` / `3PT` / `UNK` |
| `confidence` | 启发式置信度 |

### 4.4 `run_meta.json`

视频信息（分辨率、FPS、时长、哈希）、各模型权重哈希、配置快照、代码 git commit、各 Stage 耗时、标定覆盖率、门控统计。

**验收**：`tests/test_schema.py` 用 `pandera`（或手写校验）对所有产物做 schema 校验。

---

## 5. 仓库结构与工程规范

```
courtsight/
├── README.md                  # 求职门面（GIF + 指标表 + 在线 Demo 链接）
├── project_plan.md            # 本文件
├── MODEL_CARD.md              # 模型用途、数据、指标、已知局限
├── DECISIONS.md               # 架构决策记录（ADR），每个关键取舍一条
├── pyproject.toml
├── configs/
│   ├── default.yaml           # 全局阈值、stride、模型路径
│   ├── court_nba.yaml         # NBA 球场 2D 模板 + 关键点对应
│   ├── court_fiba.yaml        # FIBA/CBA 球场
│   └── train/                 # 训练超参（det_1280.yaml / pose_court.yaml）
├── src/courtsight/
│   ├── cli.py
│   ├── io/        video.py  parquet_writer.py  cache.py
│   ├── perception/ detector.py  court_keypoints.py  tracker.py  ball.py  teams.py
│   ├── geometry/  court_model.py  homography.py  propagation.py  smoothing.py  projection.py
│   ├── gating/    scene_cut.py  view_gate.py
│   ├── analytics/ kinematics.py  spacing.py  control.py  shots.py  possession.py  heatmap.py
│   ├── render/    minimap.py  overlay.py  compose.py
│   └── eval/      det_eval.py  trackeval_bridge.py  homography_eval.py  gate_eval.py  profile.py
├── app/streamlit_app.py       # 交互看板
├── notebooks/                 # Colab 训练 notebook（只做训练，不放业务逻辑）
├── scripts/                   # 数据下载、重映射、去重、打包
├── tests/                     # pytest：几何、schema、状态机、统计
├── docker/Dockerfile.app      # Cloud Run 镜像
└── .github/workflows/ci.yml   # lint + pytest（CPU）
```

**工程规范**
- Python 3.11；`ruff` + `black` + `mypy`（核心模块）；`pre-commit`。
- 单元测试重点：Homography 合成测试（已知 H 生成点 → 求解误差 < 1e-6）、门控状态机（构造信号序列 → 断言状态切换）、统计函数（构造匀速轨迹 → 断言速度/距离）。
- 大文件（视频、权重、数据集）**一律不进 Git**：放 Google Drive / GCS，仓库内只放下载脚本与哈希。
- 每个关键取舍写进 `DECISIONS.md`（面试时直接讲）。

---

## 6. 算力与成本编排

### 6.1 资源分工

| 资源 | 用途 | 原则 |
|---|---|---|
| **Colab Pro（Google One AI Pro 赠送算力）** L4 / A100 | **主力训练**：1280px 检测、关键点、RF-DETR 消融 | 随用随开，训练完立即断开运行时 |
| **Google Drive 5TB** | 数据集 zip、权重、实验产物、比赛视频 | **只存 zip**，训练前复制到 Colab 本地盘解压 |
| **GCP \$300 新人赠金 + 每月 \$10** | ① GCS（可选）② Spot L4 VM 跑长时消融（可选）③ **Cloud Run 部署 Streamlit 看板** | 设预算告警；Spot VM 训练完自动关机 |
| **本地 RTX 4060 Laptop 8GB**（Win11 + Anaconda） | 代码开发、视频推理、ONNX/TensorRT 导出、Profiling、渲染 | 8GB 足够 1280 FP16 检测 + 关键点 + 追踪 |

### 6.2 Colab 训练标准流程

```python
# 1) 挂载 Drive
from google.colab import drive; drive.mount('/content/drive')
# 2) 复制 zip 到本地 NVMe 解压（避免 Drive FUSE 小文件 IO 拖慢 GPU）
!cp /content/drive/MyDrive/courtsight/datasets/det_v1.zip /content/ && unzip -q /content/det_v1.zip -d /content/data
# 3) 训练结果直接写回 Drive，断线不丢
model.train(data='/content/data/data.yaml', imgsz=1280, project='/content/drive/MyDrive/courtsight/runs', name='det_1280_m')
```

### 6.3 省钱铁律
1. 先在 640px + 10 epoch 做 **smoke test**，确认数据与配置无误后再上 1280px 全量训练。
2. GCP 控制台设置 **Budget Alert**（如 \$20 / \$50 / \$100 三档）。
3. Spot VM 启动脚本末尾：上传权重 → `sudo shutdown -h now`。
4. 不用的磁盘、静态 IP、镜像及时删除。
5. Cloud Run 设 `min-instances=0`（无访问时不计费）、限制 `max-instances`。

---

## 7. 数据集与防泄漏策略

### 7.1 数据清单

| 用途 | 数据集 | 规模 | 体积（约） | 角色 |
|---|---|---|---|---|
| 目标检测 | Roboflow Universe `roboflow-jvuqo/basketball-player-detection-2` | ~1,398 张 | 数百 MB | 训练 / 验证主力 |
| 球场关键点 | Roboflow Universe `roboflow-jvuqo/basketball-court-detection-2` | ~850 张 | 数百 MB | 训练 / 验证主力 |
| 追踪评测 | **SportsMOT**（ICCV 2023）篮球子集 | 篮球约 6.7 万帧 | 全量约 36 GB，篮球子集更小 | 只用于 MOT 评测（只标了球员，不含球） |
| 自采测试集 | YouTube / B站 NBA、CBA 转播片段（`yt-dlp`） | 3 类片段（见 7.3） | 5–10 GB | **独立测试集 + Demo** |
| 困难样本补充 | 从自采视频（**非测试场次**）抽取模糊球、遮挡、广告误检帧 | 100–300 张 | 很小 | 二阶段微调 |

> 合计 < 50 GB，远低于 5TB 网盘容量。

### 7.2 类别重映射

`basketball-player-detection-2` 原始类别较多（包含 `ball`、`rim`、`player`、`referee`、`number` 以及若干球员动作子类，以实际下载版本为准）。
- 训练主检测器时重映射为 4 类：`player`（合并所有球员动作子类）、`referee`、`ball`、`rim`；`number` 丢弃。
- **保留原始标签副本**：球员"跳投"类子类可作为 Phase 6 出手事件检测的辅助信号（Stretch Goal）。

### 7.3 自采测试片段（3 层）

| 片段 | 时长 | 内容 | 用途 |
|---|---|---|---|
| **Clip A（黄金片段）** | 30–60 秒 | 纯主转播机位，含半场阵地战 + 快攻转换 + 至少 1 次投篮 | V1 开发、Demo |
| **Clip B（泛化片段）** | 30 秒 × 2 | 不同球馆 / 地板颜色 / 球衣对比度；**至少 1 段 CBA** | 跨场馆、跨联赛泛化 |
| **Clip C（压力测试）** | 5 分钟集锦 + 1 节完整转播 | 含罚球特写、慢动作回放、暂停、字幕遮挡 | V2 门控 + 长视频稳定性 |

### 7.4 防泄漏规则（必须写进 README）

1. **Train / Val**：下载后用感知哈希（`imagehash.phash`）检测 train 与 val 的近重复帧，汉明距离 ≤ 阈值的样本移入同一侧，记录移除数量。
2. **SportsMOT**：严格使用官方 split，按视频划分，不跨 split 调参。
3. **自采 Test**：Clip A/B/C 的场次 **绝不进入任何训练集**（包括困难样本补充）。困难样本只从其他场次抽取。
4. **测试集标注**：Clip A/B 各抽 100–150 帧，模型预标 + 人工精修（CVAT / Roboflow），并为其中约 50–100 帧手工标注 ≥ 6 个球场点，用于 Homography 误差评估。
5. 所有划分清单（文件列表 + 哈希）提交到仓库 `data_splits/`，保证可复现。

---

## 8. 分阶段实施计划（Phase 0 – 9）

### 时间线总览

```mermaid
flowchart LR
    P0["P0 环境与仓库<br/>第1周前半"] --> P1["P1 数据工程<br/>第1周"]
    P1 --> P2["P2 模型训练<br/>第1-2周"]
    P2 --> P3["P3 V1 MVP 全链路<br/>第2-3周"]
    P3 --> P4["P4 几何鲁棒性<br/>第3-4周"]
    P4 --> P5["P5 V2 长视频门控<br/>第4周"]
    P5 --> P6["P6 战术统计<br/>第5周"]
    P6 --> P7["P7 评估与消融<br/>第5-6周"]
    P7 --> P8["P8 加速与部署<br/>第6周"]
    P8 --> P9["P9 作品集包装<br/>第6周"]
```

每个 Phase 统一格式：**目标 → 核心原理 → 任务清单 → 交付物 → 验收标准（DoD）**。
验收标准里的数值是 **目标值**，实测达不到时：记录原因写进 `MODEL_CARD.md`，而不是改指标定义。

---

### Phase 0 — 环境与仓库（0.5 周）

**目标**：搭好可复现的开发、训练、推理环境。

**任务**
- [ ] 创建 GitHub 仓库 `courtsight`，按 §5 建目录骨架，配置 `pre-commit`、`ruff`、`pytest`、CI（CPU）。
- [ ] 本地 Conda 环境：PyTorch（CUDA）、ultralytics、supervision、opencv-python、onnxruntime-gpu、pyarrow、pandas、scipy、umap-learn、scikit-learn、transformers、streamlit、plotly。
- [ ] Colab 训练 notebook 模板（挂载 Drive → 解压 → 训练 → 写回）。
- [ ] Google Drive 目录：`courtsight/{datasets,weights,runs,videos,artifacts}`。
- [ ] GCP：创建项目、设置 Budget Alert（暂不开 VM）。
- [ ] 实现 `io/video.py`（生成器逐帧读取，支持 `stride`、起止时间）与 `io/cache.py`（Stage 哈希缓存）。

**交付物**：仓库骨架、`environment.yml`、Colab 模板、CI 通过。

**DoD**
- `pytest` 在 CI 上通过（至少包含 video 读取与 cache 的单测）。
- 本地 `python -c "import torch; print(torch.cuda.is_available())"` 输出 `True`。

---

### Phase 1 — 数据工程（1 周）

**目标**：拿到干净、无泄漏、可复现的训练 / 验证 / 测试数据。

**任务**
- [ ] `scripts/download_roboflow.py`：下载检测与关键点数据集（YOLO 格式），记录版本号。
- [ ] `scripts/remap_classes.py`：检测数据集重映射为 4 类；统计每类实例数、球的像素尺寸分布（直方图 → 用于论证 1280px 的必要性）。
- [ ] `scripts/dedup_phash.py`：train/val 近重复检测与修正。
- [ ] **核对关键点骨架**：逐一确认 `basketball-court-detection-2` 每个关键点编号对应的球场物理位置，写入 `configs/court_nba.yaml` 的 2D 模板坐标（米）。**这是整个 Homography 的地基，必须可视化核对**（把模板点画在 2D 球场图上，与样本图片标注一一对照）。
- [ ] 下载 Clip A/B/C（`yt-dlp`），记录来源 URL、时间段、分辨率。
- [ ] 标注测试集：检测框（100–150 帧/片段）、球场点（50–100 帧）、Clip C 的镜头类型时间段（`MAIN` / `NON_MAIN`）。
- [ ] 下载 SportsMOT 篮球子集（只下载需要的部分）。
- [ ] 打包 zip 上传 Drive；`data_splits/` 提交清单与哈希。

**交付物**：`datasets/det_v1.zip`、`datasets/court_v1.zip`、`data_splits/`、`notebooks/01_eda.ipynb`（数据分布 EDA）。

**DoD**
- EDA 报告包含：类别分布、球尺寸分布、关键点可见率分布。
- `court_nba.yaml` 模板点叠加图人工核对无误。
- train/val 近重复帧数量已记录并处理。
- 测试片段与训练集场次无交集（脚本校验）。

---

### Phase 2 — 模型训练（1–1.5 周，Colab）

**目标**：训练主检测器与球场关键点模型，并为消融实验准备对照组。

#### 2.1 核心原理：为什么小目标要 1280？

1080p 转播里篮球直径约 15–25 px。按 640 输入缩放（约 1/3），球只剩 5–8 px，经过 stride=8 的最浅检测层后只占约 1 个特征格，信息几乎丢失。1280 输入让球保留约 10–16 px，特征可分性显著提升。代价是计算量约为 640 的 4 倍——这正是云端 24GB+ 显存的用武之地；推理端用 FP16 + TensorRT 弥补速度。

#### 2.2 检测器训练

| 实验 ID | 模型 | imgsz | 说明 |
|---|---|---|---|
| `det_640_m` | YOLO-m | 640 | 基线 |
| `det_1280_m` | YOLO-m | 1280 | **主候选** |
| `det_1280_l` | YOLO-l | 1280 | 容量对比（可选） |
| `rfdetr_base` | RF-DETR-Base | 按官方推荐分辨率 | 跨架构对比 |

关键超参建议（以实测调整为准）：
- `mosaic` 正常开启，`close_mosaic` 设为最后 10–15 个 epoch，避免小球在拼接中被切碎后期仍影响收敛；
- 增强：适度 `hsv`、`scale`，加入 **运动模糊**（Albumentations `MotionBlur`）模拟高速球；
- `rect=False`、`batch` 尽量大（L4 24GB 下 1280 + m 模型可先试 batch=8–16）；
- 早停 `patience=30`；记录 `ball` 类单独的 AP50 / Recall。

#### 2.3 球场关键点训练

- 模型：YOLO-Pose（m）@ 640 或 960（关键点是大尺度结构，不必 1280，可做小消融）。
- 关键：**关闭水平翻转增强或正确配置 `flip_idx`**——球场左右关键点翻转后编号必须对调，否则模型会学乱。
- 评估：关键点 OKS-mAP + 每个关键点的可见率召回。

#### 2.4 困难样本二阶段微调（可选）
用 Phase 3 跑出来的误检/漏检帧（来自非测试场次）补充标注 100–300 张，低学习率微调。

**交付物**：`weights/det_1280_m.pt`、`weights/court_pose.pt`、训练曲线、`results/train_summary.csv`。

**DoD**
- `det_1280_m` 在 val 上 `ball` 类 AP50 **明显高于** `det_640_m`（目标：相对提升 ≥ 10 个百分点；以实测为准并如实记录）。
- 整体 mAP50 目标 ≥ 0.85（player/referee/rim 通常较高，ball 较低，分类别汇报）。
- 球场关键点模型在 val 上，主转播画面中平均可见且置信度 > 0.5 的关键点数 ≥ 6。
- 所有权重已导出 ONNX 并在本地 4060 跑通单帧推理。

---

### Phase 3 — V1 MVP 全链路（1 周）

**目标**：在 Clip A 上跑通 "视频 → Parquet → 画中画战术视频"。

#### 3.1 任务
- [ ] `perception/detector.py`：统一检测接口（支持 `.pt` / ONNX / TensorRT 后端切换）。
- [ ] `perception/tracker.py`：ByteTrack 只追踪 `player` + `referee`；参数 `track_buffer` 按 FPS 设置（约 1–2 秒）。
- [ ] `perception/ball.py`（V1 简版）：每帧取置信度最高的球候选 + 距上一位置的速度门限；短缺失（≤ 8 帧）线性插值并标记 `is_observed=False`。
- [ ] `perception/teams.py`：
  1. 采样：从前 N 秒（默认 60–120 秒的主机位帧）每隔 k 帧取球员框；
  2. 裁剪：取框的 **上半身中央区域**（如纵向 15%–55%、横向 20%–80%），减少地板与背景；
  3. 特征：SigLIP 图像编码器提取 embedding；
  4. UMAP 降到 3 维 → K-Means(k=2) 拟合并冻结；
  5. 推理：每个检测预测队伍 → **按 track_id 滑动窗口多数投票**，投票占比写入 `team_conf`；
  6. 裁判由检测器的 `referee` 类直接给出，不参与聚类。
- [ ] `geometry/homography.py`（V1 简版）：每帧 `cv2.findHomography(img_pts, court_pts, cv2.RANSAC, 5.0)`，内点 ≥ 4 才可用。
- [ ] `geometry/projection.py`：球员用 **框底中点** `((x1+x2)/2, y2)` 投影。
- [ ] `render/minimap.py` + `compose.py`：主画面下方拼接 2D 球场（按比例绘制），两队不同颜色圆点 + track_id + 球的位置与尾迹。
- [ ] Stage 化 CLI + Parquet 落盘。

#### 3.2 核心原理：为什么用脚底点？

Homography 是 **平面到平面** 的映射，只对地面（Z=0）上的点成立。框中心在球员腰部（离地约 1 米），投影后会沿相机视线方向偏移 1–2 米；框底中点近似脚的接地点，误差最小。

**交付物**：`runs/clipA/`（Parquet + `demo_v1.mp4`）。

**DoD**
- Clip A 全程跑通无报错，产物通过 schema 校验。
- 小地图上球员位置与画面肉眼一致（抽查 20 帧，人工判断位置偏差大致 < 1 米）。
- 分队在 Clip A 上抽查 100 个球员框，准确率目标 ≥ 90%（HSV 基线同时跑一遍留作 P7 对比）。
- 已知问题清单（抖动、球丢失、标定失败帧）记录进 `PROGRESS.md`，作为 P4 的输入。

---

### Phase 4 — 几何鲁棒性：防抖、传播与篮球视差（1–1.5 周）⭐ 核心技术难点

**目标**：把 "标定可用帧覆盖率" 和 "小地图稳定性" 做到可量化、可对比的高水平——这是相对 PlaybookVision 最直接的超越点。

#### 4.1 单帧几何合法性校验（拒绝坏矩阵）

一个 H 只有同时满足以下条件才被接受：
1. RANSAC 内点数 ≥ 4（推荐 ≥ 6），且内点不共线（内点凸包面积 > 阈值）；
2. 内点平均重投影误差 < 阈值（如 3–5 px）；
3. **方向一致性**：`det(H[:2,:2])` 符号符合预期（防止镜像翻转解）；
4. **球场可见区域合理**：把图像四角用 H 投到球场平面，所得四边形为凸、面积在合理区间、不超出球场外过远；
5. **时序一致性**：与上一有效 H 相比，投影后球场中心点位移不超过物理上可能的相机运动量。

不满足 → 本帧标记 `h_source=NONE` 或进入 4.2 传播。

#### 4.2 光流帧间传播（提升覆盖率的关键）

当关键点不足（如快攻时镜头只拍到半场一角）时，不直接放弃，而是利用相邻帧的相机运动传播：

1. 在上一帧的 **球场地面区域**（用上一有效 H 反投影得到的球场掩码，并扣除球员框）提取特征点（Shi-Tomasi / ORB）；
2. Lucas-Kanade 光流追踪到当前帧，RANSAC 求帧间单应性 $G_{t-1 \to t}$（把上一帧像素映射到当前帧像素）；
3. 传播：$H_t = H_{t-1} \cdot G_{t-1 \to t}^{-1}$（$H$ 为图像→球场）；
4. 传播的帧标记 `h_source=PROPAGATED`，**连续传播帧数设上限**（如 1–2 秒），超过则失效，防止误差累积；
5. 一旦重新检测到足够关键点，立即用检测结果重置。

#### 4.3 时序平滑（消除抖动）

**推荐在"点空间"平滑，而不是直接平均矩阵元素**（矩阵元素平均没有明确几何意义）：
- 方案 A：对每个球场关键点的图像坐标做 One-Euro Filter / Kalman 平滑，再求 H；
- 方案 B：把固定的 4 个球场参考点用 H 投到图像，对这 4 个图像点做平滑，再用 `getPerspectiveTransform` 反求平滑后的 H；
- 镜头切换（scene cut）时 **必须重置滤波器状态**。

对球员 2D 轨迹再做一层：Savitzky-Golay（离线）或 Kalman（在线）平滑，用于速度/距离计算。

#### 4.4 篮球空中视差修正（球状态机）

单目视频无法直接恢复球的高度。把球投影到地面会在传球 / 投篮时把球"甩"到远处甚至场外。解决方式是 **基于状态的投影策略**：

```mermaid
stateDiagram-v2
    [*] --> UNKNOWN
    UNKNOWN --> POSSESSED: 球与某球员手部区域持续重叠
    POSSESSED --> IN_FLIGHT: 球离开持球人且速度超过阈值
    IN_FLIGHT --> POSSESSED: 被另一名球员控制
    IN_FLIGHT --> SHOT_END: 进入篮筐区域
    IN_FLIGHT --> LOOSE: 落地/弹出无人控制
    LOOSE --> POSSESSED: 被球员拾起
    SHOT_END --> LOOSE
    POSSESSED --> UNKNOWN: 丢失超过阈值
```

| 状态 | 2D 球位置策略 |
|---|---|
| `POSSESSED` | 使用 **持球人脚底点** 的球场坐标（运球时球与人基本同位） |
| `IN_FLIGHT`（传球） | 起点 = 出手人脚底坐标，终点 = 接球人脚底坐标，按时间线性插值 |
| `IN_FLIGHT`（投篮） | 起点 = 出手人脚底坐标，终点 = 篮筐中心的地面投影（篮筐模板坐标已知） |
| `LOOSE` | 使用球的地面投影（反弹球接近地面，误差可接受） |
| `UNKNOWN` | 不显示 / NaN |

持球判定（V1 启发式）：球中心落在某球员框上半部扩展区域内，且距离最近，持续 ≥ N 帧；多人同时满足时记为 `UNKNOWN`（诚实处理，不瞎猜）。
进阶（Stretch）：在图像空间对 `IN_FLIGHT` 段拟合抛物线，结合篮筐已知高度 3.05 m 粗估球高。

**交付物**：`geometry/` 完整模块、`tests/test_homography.py`（合成数据测试）、对比视频 `raw_vs_stable.mp4`（左右对比）。

**DoD**
- **标定覆盖率**（主机位帧中 `h_valid=True` 的比例）：Clip A/B 目标 ≥ 80%，并分别报告 `DETECTED` 与 `PROPAGATED` 占比。
- **重投影误差**（测试集手工标注球场点，单位：米）：中位数目标 ≤ 0.5 m。
- **抖动下降**：静止/慢速球员 2D 轨迹的平均二阶差分（jitter），平滑后相对原始逐帧方案下降 ≥ 50%。
- 物理合理性：Clip A 中所有球员平滑后瞬时速度 ≤ 10 m/s（36 km/h）的比例 ≥ 99%。
- 投篮 / 长传片段中，球的 2D 位置不再出现在球场外。

---

### Phase 5 — V2 长视频：机位门控 + 流式管线（1 周）

**目标**：支持 5 分钟集锦与单节 / 整场比赛，自动跳过回放、特写、暂停画面，内存恒定。

#### 5.1 门控信号（低成本、可解释）

| 信号 | 计算方式 | 直觉 |
|---|---|---|
| `scene_cut` | HSV 直方图帧间差（或 PySceneDetect `ContentDetector`） | 切镜头边界 |
| `n_kp` | 置信度 > 0.5 的球场关键点数 | 主机位通常可见较多关键点 |
| `h_ok` | Phase 4 几何校验是否通过 | 特写/观众镜头无法通过 |
| `scale` | 球员框高度中位数 / 画面高度 | 特写镜头人物极大 |
| `n_players` | 检测到的球员数 | 主机位通常 ≥ 6 人 |
| `court_ratio`（可选） | 地板主色像素占比 | 观众席/演播室画面极低 |

#### 5.2 状态机（带滞回）

```mermaid
stateDiagram-v2
    [*] --> NON_MAIN
    NON_MAIN --> TRANSITION: 连续 N1 帧满足主机位条件
    TRANSITION --> MAIN: 再连续 N2 帧满足
    TRANSITION --> NON_MAIN: 任一帧不满足
    MAIN --> NON_MAIN: scene_cut 且新镜头不满足 / 连续 M 帧不满足
```

- 进入 `NON_MAIN`：冻结 2D 映射、暂停距离累计、**重置追踪器与滤波器**、在 HUD 显示 `PAUSED: Non-broadcast view`。
- 进入 `MAIN`：重新初始化 Homography（必须由检测关键点建立，不允许由传播建立）。
- 主机位条件（初版规则，可在 P7 用 Clip C 标注调参）：`n_kp ≥ 6 AND h_ok AND scale < 0.35 AND n_players ≥ 5`。
- **进阶（Stretch）**：每个镜头首帧用轻量 MobileNetV3 二分类器或 SigLIP 零样本（"wide basketball broadcast view" vs "close-up"）作为第二意见。

#### 5.3 流式工程

- 生成器逐帧读取 → 推理 → 结果写入内存缓冲 → **每 1,000 帧 flush 一次 Parquet 分片**（`part-0000.parquet` …），结束时合并或保留分片。
- `stride` 可配置：分析模式默认 `stride=2`（30 FPS 视频 → 15 Hz），渲染模式对跳过的帧用插值补显示（标记 `is_observed=False`）。
- 分队模型：只在第一个足够长的 `MAIN` 区间拟合一次，后续冻结复用。
- 断点续跑：记录已处理到的帧号，中断后可从最后一个分片继续。

#### 5.4 长视频语义注意事项
- **track_id ≠ 球员身份**：每次切镜头都会产生新 ID。统计口径定义为"**镜头内轨迹（stint）级**"与"**球队级**"，README 中明确说明。
- **半场换边**：进攻方向不写死，按每个回合中持球方所在半场与投篮目标篮筐动态判定。

**交付物**：`gating/` 模块、Clip C 处理结果、`gate_timeline.png`（门控状态时间轴 vs 人工标注）。

**DoD**
- Clip C（集锦 + 单节）全程跑通，**峰值内存 < 4 GB**（任务管理器 / `psutil` 记录）。
- 门控在 Clip C 标注上：`NON_MAIN` 识别 Recall 目标 ≥ 95%（漏放回放会污染统计，优先保 Recall），`MAIN` Precision 目标 ≥ 95%。
- `NON_MAIN` 期间距离累计为 0；切回后 1 秒内恢复映射。
- 单节视频（约 20–30 分钟转播）本地 4060 处理时间有记录（目标：`stride=2` 下 ≤ 视频时长的 0.5 倍，以实测为准）。

---

### Phase 6 — 战术统计（Data Science 层）（1 周）

**目标**：从 Parquet 产出可信、可解释的篮球战术指标。所有统计 **只使用 `is_observed=True` 且 `valid_position=True` 的样本**。

#### 6.1 指标定义

| 指标 | 定义 | 实现要点 |
|---|---|---|
| **跑动距离** | 平滑后相邻有效样本位移之和 | 跨越无效帧 / 切镜头时不累计；单步速度 > 10 m/s 视为异常丢弃 |
| **瞬时速度 / 冲刺次数** | 中心差分速度（如 0.5 秒窗口）；速度 > 阈值（如 5.5 m/s）持续 ≥ 1 秒记一次冲刺 | 输出速度分布直方图 |
| **热力图** | 球场坐标 2D KDE 或网格计数 | 按球员轨迹 / 球队 / 攻防切换筛选 |
| **进攻 Spacing** | 进攻方可见球员的 **凸包面积**（m²）+ 平均两两距离 | 至少 4 名可见球员才计算，并输出 `n_visible`；画成时间曲线 |
| **空间控制（Voronoi）** | 球场划分为 0.25–0.5 m 网格，每格归属最近的可见球员，按队统计占比 | 只在相机可见区域内统计（用 H 反投影画面范围作掩码），参考 `pitch-replay` 的保守做法 |
| **控球率（启发式）** | 有持球人的帧中各队占比 | 未知持球帧不计入分母，并单独报告 |
| **出手事件 + Shot Chart** | 球状态 `POSSESSED → IN_FLIGHT` 且轨迹朝向篮筐区域、最终进入篮筐附近 | 出手点 = 出手人脚底坐标；按 NBA 三分线几何（7.24 m 弧 / 底角 6.71 m）判定 2PT/3PT |

#### 6.2 2PT / 3PT 判定（几何）

设篮筐中心地面投影为 $R$，出手点为 $P$：
- 若 $|P_y - R_y|$ 足够大，处于底角直线区：$|P_y| \ge 6.71$ m（以篮筐为参考的横向距离）→ 3PT；
- 否则：$\lVert P - R \rVert \ge 7.24$ m → 3PT；
- 距离线 ±0.3 m 内标记为 `UNK`（脚底点存在误差，诚实处理）。
（FIBA/CBA 用 6.75 m 弧 / 6.60 m 底角，从 `court_fiba.yaml` 读取。）

**交付物**：`analytics/` 模块、`notebooks/02_analysis.ipynb`（以 Clip A/C 为例的分析报告）、`tests/test_analytics.py`。

**DoD**
- 单元测试：构造匀速直线轨迹 → 距离与速度误差 < 1%；构造已知多边形 → 凸包面积精确；构造已知出手点 → 2PT/3PT 判定正确。
- Clip A 球员平均速度落在合理区间（NBA 比赛中球员平均速度约 1–2 m/s 量级，冲刺 5–9 m/s），异常值有解释。
- Shot Chart：Clip A/B 中人工核对所有出手事件，**出手检测 Recall 与 Precision 均有报告**（目标各 ≥ 70%，启发式方法如实汇报）。

---

### Phase 7 — 评估与消融（1 周）⭐ 面试最有说服力的部分

见 §9 完整定义。本阶段任务：
- [ ] 实现 `eval/` 下所有评测脚本，统一输出 `results/*.json` + Markdown 表格。
- [ ] SportsMOT 篮球 **val** split 上跑 TrackEval（HOTA / MOTA / IDF1 / IDSW）。注：SportsMOT test 标注不公开，以 val 为准，并说明未在 val 上反复调参。
- [ ] 完成 §9.2 全部消融实验。
- [ ] 生成误差分析（Error Analysis）：失败案例图集（漏检球、ID 切换、标定失败、门控误判），每类配 2–3 张图 + 原因分析。

**DoD**：README 中的每个数字都能由 `cs eval ...` 一条命令复现。

---

### Phase 8 — 推理加速与部署（0.5–1 周）

#### 8.1 推理加速（本地 4060）
- [ ] 导出：`.pt` → ONNX（FP32 / FP16）→ TensorRT engine（FP16）。Windows 上若 TensorRT 安装受阻，以 ONNX Runtime CUDA / TensorRT EP 为保底方案。
- [ ] `eval/profile.py`：逐模块计时（`torch.cuda.synchronize()` 后计时；预热 50 帧后统计 200 帧的中位数与 P95）。

| 模块 | PyTorch FP32 | ONNX FP16 | TensorRT FP16 |
|---|---|---|---|
| 检测 @1280 | | | |
| 球场关键点 | | | |
| ByteTrack | | | |
| 分队（冻结后推理） | | | |
| Homography + 传播 + 平滑 | | | |
| **端到端 FPS** | | | |

- [ ] 精度回归：FP16 / TensorRT 与 FP32 的 mAP 差异 < 1 个百分点。
- [ ] 优化手段（按需）：检测与关键点异步/批处理、关键点每 2 帧推理一次 + 中间帧光流传播、视频解码与推理分线程。

#### 8.2 Streamlit 交互看板
页面设计：
1. **比赛概览**：时长、有效机位占比、标定覆盖率、两队控球率。
2. **战术回放**：时间轴滑块 → 同步显示原视频帧与 2D 小地图（可开关尾迹、Voronoi、凸包）。
3. **球员 / 球队分析**：热力图、速度分布、跑动距离排行（按 stint 轨迹）。
4. **Spacing 曲线**：进攻方凸包面积随时间变化，点击曲线跳转对应时刻。
5. **Shot Chart**：2PT/3PT 出手点分布。
6. **系统诊断**：门控时间轴、标定来源（DETECTED / PROPAGATED）分布、各模块耗时。

看板 **只读取预计算的 Parquet + 渲染好的短视频**，不在云端跑 GPU 模型。

#### 8.3 Cloud Run 部署
- [ ] `docker/Dockerfile.app`（`python:3.11-slim` + streamlit + 依赖，暴露 8080）。
- [ ] 演示数据放入镜像或 GCS（只放派生数据与短片段，见 §11）。
- [ ] `gcloud run deploy`：`--min-instances=0 --max-instances=2 --memory=1Gi`（按实测调整）。

**DoD**
- Profiling 表填写完整；TensorRT/ONNX FP16 端到端相对 PyTorch FP32 有可量化提速。
- 在线 Demo URL 可公开访问，冷启动后页面可交互。
- GCP 账单在预算告警以内。

---

### Phase 9 — 作品集包装（0.5 周）

- [ ] **README**（结构见 §12.2）：顶部 GIF（画中画战术视频）+ 在线 Demo 链接 + 指标总表。
- [ ] `MODEL_CARD.md`：训练数据、预期用途、指标、已知失败场景、不适用场景。
- [ ] `DECISIONS.md`：至少 8 条关键决策（如"为什么在点空间平滑而不是矩阵空间"、"为什么篮球不走 ByteTrack"）。
- [ ] Demo 视频（60–90 秒）：展示 Clip A 画中画 + 门控暂停/恢复 + 看板操作，发 LinkedIn。
- [ ] 技术博客（可选）：《从 9.5% 到 80%+：篮球转播 Homography 覆盖率的工程实践》。

---

## 9. 评估体系与消融实验

### 9.1 指标总表（README 核心表格）

| 层级 | 指标 | 数据 | 说明 |
|---|---|---|---|
| 检测 | mAP50、mAP50-95；**ball AP50 / Recall** 单列 | Roboflow val + 自采 Test | 分类别报告 |
| 追踪 | HOTA、MOTA、IDF1、IDSW | SportsMOT 篮球 val（TrackEval） | 仅球员 |
| 分队 | 准确率（Track-level 与 Frame-level） | 自采 Test 人工标注 200+ 球员框 | HSV 基线 vs SigLIP |
| 关键点 | OKS-mAP、关键点可见召回 | Roboflow val | |
| 标定 | **覆盖率**（DETECTED / PROPAGATED 分开）；重投影误差（米，中位数 / P90） | 自采 Test 手工球场点 | 核心差异化指标 |
| 稳定性 | 2D 轨迹 jitter（平均二阶差分）；速度 > 10 m/s 异常比例 | Clip A/B | 原始 vs 平滑 |
| 门控 | NON_MAIN Recall、MAIN Precision、F1；切换延迟 | Clip C 时间段标注 | |
| 事件 | 出手检测 Precision / Recall；2PT/3PT 判定准确率 | Clip A/B 人工核对 | |
| 系统 | 各模块延迟、端到端 FPS、峰值内存 | 本地 4060 | |

### 9.2 消融实验清单

| # | 实验 | 变量 | 观察指标 |
|---|---|---|---|
| A1 | 输入分辨率 | 640 vs 1280（同模型） | ball AP50 / Recall、推理耗时 |
| A2 | 检测架构 | YOLO vs RF-DETR（相近参数量） | 各类 AP、ball Recall、延迟 |
| A3 | 运动模糊增强 | 有 vs 无 | ball Recall |
| A4 | 分队方法 | HSV K-Means vs SigLIP+UMAP+KMeans vs + 轨迹投票 | 分队准确率 |
| A5 | 标定策略 | 逐帧裸求解 vs + 几何校验 vs + 光流传播 vs + 平滑 | 覆盖率、重投影误差、jitter |
| A6 | 球投影 | 直接地面投影 vs 状态机修正 | 场外球位置比例、Shot Chart 位置误差 |
| A7 | 追踪器 | ByteTrack vs BoT-SORT | HOTA / IDF1 / IDSW |
| A8 | 推理后端 | PyTorch FP32 vs ONNX FP16 vs TensorRT FP16 | 延迟、精度回归 |
| A9 | 采样步长 | stride 1 / 2 / 3 | 距离统计偏差 vs 处理耗时 |

> A1、A4、A5、A8 为 **必做**；其余视时间完成。

---

## 10. 风险清单与应对

| 风险 | 可能性 | 影响 | 应对 |
|---|---|---|---|
| 公开关键点数据集与目标转播视角差异大，关键点泛化差 | 中 | 高 | 从非测试场次补标 100–200 张；提高光流传播比例；关键点模型输入分辨率消融 |
| 关键点骨架编号与 2D 模板对应错误 | 中 | 致命 | Phase 1 强制可视化核对；单元测试检查模板几何（如对称性、距离） |
| 篮球召回仍不足 | 中 | 中 | 上一帧位置附近 ROI 放大二次检测；困难样本微调；状态机利用持球人位置兜底 |
| 两队球衣颜色相近（如白 vs 浅灰） | 低–中 | 中 | SigLIP 特征 + 轨迹投票；置信度低时标 `UNK` |
| Colab 断线 / 额度用尽 | 中 | 低 | Checkpoint 写回 Drive、`resume=True`；GCP Spot VM 兜底 |
| Windows 上 TensorRT 环境难配 | 中 | 低 | ONNX Runtime CUDA EP 保底；或 WSL2 |
| 范围蔓延（想加 OCR、战术识别…） | 高 | 中 | 严格按 Phase 推进，Stretch Goals 放最后 |

**Stretch Goals（核心完成后再做）**
1. 球衣号码 OCR → 球员身份跨镜头关联（Re-ID）。
2. 投篮抛物线拟合 + 球高粗估。
3. 镜头首帧轻量分类器作为门控第二意见。
4. 挡拆（Pick & Roll）等简单战术事件检测。
5. 关键点 / 检测 每 N 帧推理 + 光流补帧的实时模式（目标本地实时 30 FPS）。

---

## 11. 许可证与版权合规

- **Ultralytics YOLO 为 AGPL-3.0**：若仓库使用 Ultralytics 代码/权重并公开，建议仓库整体以 AGPL-3.0 发布（PlaybookVision 即如此）。若希望更宽松的许可，可将 RF-DETR（Apache-2.0）作为主检测器——**在 Phase 0 做出选择并写入 `DECISIONS.md`**。
- **数据集**：遵守 Roboflow Universe 各数据集许可（多为 CC BY 4.0，需署名）、SportsMOT 的使用条款，在 README 中引用。
- **比赛视频版权**：NBA / CBA 转播受版权保护。
  - 原始视频 **不提交到 GitHub、不在 Cloud Run 上公开提供下载**；
  - 公开 Demo 只使用 **短片段** 的处理结果（画中画视频 / 派生数据），并注明来源与"仅用于技术研究与教育演示"；
  - README 写明使用者需自行获取视频并对其版权负责。
- **模型权重**：发布权重前确认训练数据许可允许再分发。

---

## 12. 求职包装：简历 / README / 面试

### 12.1 简历 Bullet 模板（数字在 P7 完成后填入真实值）

- Built an end-to-end basketball broadcast analytics system (detection → tracking → team clustering → court registration → tactical analytics) processing **full-quarter NBA footage** with a streaming, stage-cached pipeline and a versioned Parquet data contract.
- Improved small-object **ball recall from X% to Y%** by training detectors at 1280px on cloud GPUs (L4/A100), with ablations across input size and architectures (YOLO vs RF-DETR).
- Raised **court registration coverage to Z%** (vs ~9.5% reported by a comparable open-source baseline) using a fine-tuned court-keypoint model, RANSAC with geometric validity checks, optical-flow homography propagation and temporal filtering; reduced minimap jitter by **W%**.
- Designed a **broadcast-view gating state machine** (scene-cut, keypoint, scale and geometry signals with hysteresis) achieving **F1 = V** on replay/close-up detection, enabling stats on long broadcasts.
- Implemented unsupervised team assignment with **SigLIP + UMAP + K-Means + track-level voting** (accuracy **A% vs B%** for HSV baseline).
- Derived tactical metrics (offensive spacing via convex hull, Voronoi space control, 2PT/3PT shot charts) and deployed an interactive **Streamlit dashboard on GCP Cloud Run**; accelerated inference **N×** with ONNX/TensorRT FP16 on an RTX 4060.

### 12.2 README 结构

1. 标题 + 一句话 + GIF + 在线 Demo 按钮
2. Highlights（5 个卖点，每个一行 + 一个数字）
3. Results（§9.1 指标表 + 关键消融表）
4. How it works（架构图 + 每个 Stage 一段）
5. Quick start（安装 → 一条命令跑示例）
6. Data contract（Parquet schema 链接）
7. Evaluation & reproducibility（防泄漏说明 + 复现命令）
8. Limitations（诚实列出失败场景）
9. License & Acknowledgements

### 12.3 面试高频问题（准备答案）

1. 为什么球员用框底中点做投影？篮球为什么不能直接投影？你怎么处理的？
2. RANSAC 的原理？阈值怎么选？为什么还要额外做几何校验？
3. 光流传播的误差会累积吗？你怎么限制？
4. 为什么在点空间做平滑，而不是对 H 矩阵元素做 EMA？
5. 1280 输入带来多少收益、多少代价？推理端怎么弥补？
6. DETR 类检测器与 YOLO 的本质区别（NMS、匹配方式、小目标表现）？
7. ByteTrack 的核心思想（低分检测框二次关联）？为什么球不走 ByteTrack？
8. HOTA 与 MOTA、IDF1 的区别？各自偏重什么？
9. SigLIP 特征 + UMAP + K-Means 为什么比 HSV 更稳？UMAP 在这里的作用？
10. 你如何防止数据泄漏？SportsMOT 为什么按视频划分？
11. 门控状态机为什么要滞回？优先保 Recall 还是 Precision？为什么？
12. FP16 / TensorRT 加速的原理？精度损失怎么验证？
13. 如果要做到实时直播级处理，你会怎么改架构？
14. 这个系统最大的局限是什么？下一步怎么做？

---

## 13. 附录：球场几何、公式与术语

### 13.1 球场尺寸（`court_nba.yaml` / `court_fiba.yaml` 参考值）

| 参数 | NBA | FIBA / CBA |
|---|---|---|
| 球场长 × 宽 | 28.65 m × 15.24 m（94 × 50 ft） | 28 m × 15 m |
| 篮筐中心距底线 | 1.575 m（5.25 ft） | 1.575 m |
| 篮筐高度 | 3.05 m | 3.05 m |
| 三分线弧半径（距篮筐中心） | 7.24 m（23.75 ft） | 6.75 m |
| 底角三分距离 | 6.71 m（22 ft） | 6.60 m |
| 禁区宽度 | 4.88 m（16 ft） | 4.90 m |
| 罚球线距底线 | 5.79 m（19 ft） | 5.80 m |
| 中圈半径 | 1.83 m（6 ft） | 1.80 m |

> 实际 2D 模板坐标以 Phase 1 核对后的 `court_*.yaml` 为准。

### 13.2 核心公式

**单应性投影**（图像点 → 球场点）：

$$
\begin{bmatrix} x' \\ y' \\ w \end{bmatrix} = H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \qquad (X, Y) = \left(\frac{x'}{w}, \frac{y'}{w}\right)
$$

**重投影误差**（N 个内点）：

$$
e = \frac{1}{N}\sum_{i=1}^{N} \left\lVert \pi(H\,\tilde{p}_i) - q_i \right\rVert_2
$$

**帧间传播**（$G$ 把 $t-1$ 帧像素映射到 $t$ 帧像素，$H$ 为图像→球场）：

$$
H_t = H_{t-1}\, G_{t-1 \to t}^{-1}
$$

**轨迹抖动度**（平滑效果评估，$p_t$ 为 2D 位置）：

$$
J = \frac{1}{T-2}\sum_{t=2}^{T-1} \left\lVert p_{t+1} - 2p_t + p_{t-1} \right\rVert_2
$$

**进攻 Spacing**：进攻方可见球员位置集合的凸包面积 $A = \text{area}(\text{ConvexHull}(\{p_i\}))$。

### 13.3 术语表

| 术语 | 含义 |
|---|---|
| Homography（单应性） | 3×3 矩阵，描述两个平面之间的透视映射 |
| RANSAC | 随机采样一致性，鲁棒拟合中剔除离群点 |
| Court Registration（球场标定） | 求出图像与球场平面之间的映射 |
| Propagation（传播） | 用帧间相机运动把上一帧的 H 推到当前帧 |
| View Gating（机位门控） | 判断当前画面是否为可分析的主转播机位 |
| Hysteresis（滞回） | 状态切换需要连续多帧确认，防止来回抖动 |
| Stint | 一个轨迹 ID 在连续镜头内的存续区间 |
| HOTA / MOTA / IDF1 | 多目标追踪评测指标（综合 / 检测主导 / 身份一致性） |
| OKS | 关键点相似度，关键点检测评测基础 |
| Spacing | 进攻方球员在场上拉开的空间程度 |
| Voronoi / Space Control | 按"最近球员"划分球场区域的空间控制模型 |

---

## 执行指南（给后续开发对话）

1. 每个新对话先读本文件，并声明当前处于哪个 Phase。
2. 每完成一个 Phase：更新 `PROGRESS.md`（完成项、实测指标、遗留问题），重要取舍写入 `DECISIONS.md`。
3. 验收标准未达到时：先做误差分析，再决定是改进还是如实记录，不修改指标定义。
4. 模型选择建议：P4（几何）、P5（门控）、P7（评估）用高推理强度模型；P0、P6 的常规编码、P8 的看板页面可用中等强度模型。

**第一步行动**：Phase 0 —— 创建 GitHub 仓库 `courtsight`，搭建目录骨架与环境，并在 `DECISIONS.md` 记录主检测器许可证选择（Ultralytics AGPL vs RF-DETR Apache-2.0）。
