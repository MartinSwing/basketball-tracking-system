# CourtSight 每周打卡清单（6 周通关版）

> 这份清单是 [`project_plan.md`](./project_plan.md) 的**大白话执行日历**。
> 你不需要一次看懂所有内容，每周只盯着**当前这一周的复选框**打勾即可！

---

## 项目总览：一共 10 个步骤（Phase 0 – Phase 9），分 6 周完成

| 周次 | 对应阶段 | 一句话目标 | 推荐模型（省额度版） |
| :--- | :--- | :--- | :--- |
| **第 1 周** | Phase 0 + Phase 1 | 搭好仓库环境 + 准备好干净的 NBA 图片与测试视频 | `Sonnet 5.5 (Medium)` / `Hydrogen (Medium)` |
| **第 2 周** | Phase 2 | 在 Colab Pro 上训练 2 个核心模型（检测 + 球场关键点） | `Sonnet 5.5 (Medium)` / `Hydrogen (Medium)` |
| **第 3 周** | Phase 3 | **跑通 V1 最小闭环！** 产出第一条带 2D 小地图的 NBA 视频 | `Sonnet 5.5 (Medium)` / `Carbon (Medium)` |
| **第 4 周** | Phase 4 + Phase 5 | **硬核攻坚周**：小地图防抖、篮球空中修正 + 长视频自动跳过回放 | `Opus 5.5 (High)` / `Carbon (High)` ⭐ |
| **第 5 周** | Phase 6 + Phase 7 | 算出战术统计图表 + 跑完整套评估与对比实验（攒简历数字） | P6 用 `Medium`，**P7 用 `High`** ⭐ |
| **第 6 周** | Phase 8 + Phase 9 | 本地 4060 加速测试 + 上线在线网页看板 + 写简历与 README | `Claude Sonnet 5.5 (Medium)` / `Gemini 4 Hydrogen (Medium)` |

> **小提示**：如果时间紧（只有 4 周），可以跳过对比实验里的 RF-DETR 和 SportsMOT 全量评测，核心效果完全不受影响。

### 模型切换口诀（省额度又好用）
- **平时默认开 `Medium`**（`Claude Sonnet 5.5 (Medium)` 或 `Gemini 4 Hydrogen (Medium)`）：第 1–3 周搭环境/数据处理/V1 串联、第 5 周写统计代码、第 6 周做前端和文档，速度飞快、额度极省。
- **核心攻坚切 `High`**（`Claude Opus 5.5 (High)` 或 `Gemini 4 Carbon (High)`）：**第 4 周（P4 几何防抖 & P5 机位门控）**、**第 5 周的 P7（TrackEval 评测与消融分析）**，以及遇到卡住解不开的 Bug 时再切 `High` 救场！

---

## 第 1 周：搭地基 + 找数据（Phase 0 & Phase 1）

**本周目标**：仓库建好、环境跑通、训练集和测试视频准备就绪。

- [ ] **P0-1**：新建 GitHub 仓库 `courtsight`，放入 `project_plan.md` 和 `weekly_roadmap.md`
- [ ] **P0-2**：让 AI 搭好代码目录骨架 + 本地 Anaconda 环境（确认 4060 CUDA 可用）
- [ ] **P0-3**：在 5TB Google Drive 建好 `courtsight/` 文件夹，配好 Colab 训练模板
- [ ] **P0-4**：在 GCP 控制台设置好预算告警（如 \$20 / \$50），避免意外扣费
- [ ] **P1-1**：从 Roboflow 下载 `basketball-player-detection-2` 和 `basketball-court-detection-2`
- [ ] **P1-2**：把检测类别合并为 4 类（`player / referee / ball / rim`），并用脚本去除 train/val 重复帧（防数据泄漏）
- [ ] **P1-3**：**关键一步**：把球场关键点编号画在 2D 球场图上，亲眼核对编号和位置完全一致，写入 `configs/court_nba.yaml`
- [ ] **P1-4**：准备 3 段独立测试视频（Clip A：30–60 秒黄金片段；Clip B：换球馆/CBA 片段；Clip C：5 分钟含回放和罚球的片段）
- [ ] **P1-5**：把数据集打成 `.zip` 存到 Google Drive

**周末通关标准**：本地能跑通 `pytest` 基础测试；Google Drive 里有打包好的训练 zip；你亲眼确认了球场关键点编号没对错。

---

## 第 2 周：云端炼丹（Phase 2）

**本周目标**：用 Google One Pro 送的 Colab Pro（L4 / A100）训好 2 个主力模型。

- [ ] **P2-1**：Colab 挂载 Drive，把 zip 复制到 Colab 本地盘解压（切记不要直接读网盘散装小图）
- [ ] **P2-2**：先跑一个 `imgsz=640`、10 epoch 的快速冒烟测试，确认不报错
- [ ] **P2-3**：正式训练 **基线检测模型**（`det_640_m`）留作对比
- [ ] **P2-4**：正式训练 **高清主检测模型**（`det_1280_m`，加运动模糊增强），重点看 `ball` 类的 AP 和 Recall
- [ ] **P2-5**：正式训练 **球场关键点模型**（`court_pose`，注意关闭或配好左右翻转）
- [ ] **P2-6**：把最好的 `.pt` 权重存回 Google Drive，并下载到本地 4060 跑通 1 张图片的推理

**周末通关标准**：拿到 `det_1280_m.pt` 和 `court_pose.pt`；确认 1280 比 640 的小篮球识别率明显更高；本地 4060 能正常出框和出球场点。

---

## 第 3 周：跑通第一版炫酷 Demo（Phase 3 — V1 MVP）

**本周目标**：在 30–60 秒的 Clip A 上，产出第一条「主画面 + 2D 战术小地图」视频！

- [ ] **P3-1**：接通检测器 + `ByteTrack` 追踪球员和裁判（球单独追踪，不走 ByteTrack）
- [ ] **P3-2**：实现自动分队（`SigLIP + UMAP + K-Means + 轨迹级多数投票`），并顺手跑一版 HSV 分队留作对比
- [ ] **P3-3**：写第一版 Homography 映射，把球员**脚底中点**映射到 2D 球场坐标
- [ ] **P3-4**：把所有结果存成标准化的 `frames.parquet` 和 `tracks.parquet`
- [ ] **P3-5**：写 2D 球场渲染器，拼出画中画视频 `demo_v1.mp4`

**周末通关标准**：你亲眼看到 `demo_v1.mp4` 里，两队球员和篮球在 2D 小地图上跟着视频同步跑动！同时记下目前还存在的小毛病（比如抖动、球飞出界），留给第 4 周解决。

---

## 第 4 周：解决最硬核的 2 个 CV 难题（Phase 4 & Phase 5）⭐ 本项目含金量最高的一周

**本周目标**：把「玩具 Demo」升级成「能稳跑长视频的工业级系统」。（**建议本周切换到 `Opus 5.5 (High)` 或 `Carbon (High)`**）

- [ ] **P4-1**：给 Homography 加上几何体检（拒绝镜像反转、拒绝误差过大的坏矩阵）
- [ ] **P4-2**：加上**光流帧间传播**（某几帧关键点没找全时，用画面移动推算，大幅提高标定覆盖率）
- [ ] **P4-3**：在点空间加上时序平滑滤波，消除小地图抖动，导出「防抖前后左右对比视频」
- [ ] **P4-4**：加上**篮球状态机**（持球绑定持球人脚底 / 空中传球与投篮线性插值修正），解决空中球飘出界的问题
- [ ] **P5-1**：实现**机位门控状态机**（切镜检测 + 关键点数 + 球员框占比 + 滞回防抖），遇到罚球特写和慢动作回放自动暂停映射与距离统计
- [ ] **P5-2**：改成流式处理 + 每 1,000 帧写一次 Parquet 分片，在 Clip C（5 分钟集锦 / 单节视频）上实测，确认内存不炸（< 4GB）

**周末通关标准**：小地图丝滑不抖；5 分钟带回放的视频全程跑完不崩，回放时屏幕显示 `PAUSED`，切回主画面 1 秒恢复；标定覆盖率明显高于同类开源项目。

---

## 第 5 周：Data Science 战术分析 + 简历指标评测（Phase 6 & Phase 7）

**本周目标**：算出硬核篮球战术指标，并产出写进简历和 README 的全部真实对比数据。

- [ ] **P6-1**：基于 Parquet 计算球员**跑动距离、速度分布、热力图**（只统计 `is_observed=True` 的实测帧）
- [ ] **P6-2**：计算**进攻 Spacing**（进攻方凸包面积曲线）与 **Voronoi 球场空间控制图**
- [ ] **P6-3**：实现自动出手事件检测 + **2PT / 3PT Shot Chart（投篮分布图）**
- [ ] **P7-1**：跑 4 组必做消融实验并生成表格：
  1. `640 vs 1280` 小篮球召回对比
  2. `HSV vs SigLIP+UMAP+轨迹投票` 分队准确率对比
  3. `原始 Homography vs 校验+光流+平滑` 覆盖率与抖动对比
  4. `PyTorch FP32 vs ONNX/TensorRT FP16` 速度对比
- [ ] **P7-2**：（进阶加分）在 SportsMOT 篮球验证集上跑 TrackEval（HOTA / MOTA / IDF1），或做 RF-DETR 跨架构对比
- [ ] **P7-3**：整理失败案例图集（Error Analysis），诚实记录系统短板

**周末通关标准**：所有简历要填的真实数字全部跑出来并可复现；输出一份漂亮的战术分析 Notebook。

---

## 第 6 周：加速部署 + 上线看板 + 简历包装（Phase 8 & Phase 9）

**本周目标**：把项目包装成 HR 和面试官点开就会哇塞的求职王牌！

- [ ] **P8-1**：在本地 RTX 4060 上导出 ONNX / TensorRT FP16，测出每个模块的耗时（Profiling 表）
- [ ] **P8-2**：用 Streamlit 做出高颜值交互式战术看板（时间轴回放、热力图、Spacing 曲线、Shot Chart、门控诊断）
- [ ] **P8-3**：打包 Docker 镜像，用 GCP 赠金部署到 **Cloud Run**（设 `min-instances=0` 几乎零费用），拿到公网在线 Demo 链接
- [ ] **P9-1**：精修 `README.md`（顶部动图 GIF + 在线 Demo 按钮 + 核心指标表 + 架构图）
- [ ] **P9-2**：写完 `MODEL_CARD.md`（诚实说明局限）和 `DECISIONS.md`（架构取舍，面试直接背）
- [ ] **P9-3**：把真实数字填入 `project_plan.md` 第 12 节的简历模板，录一条 60 秒演示视频发 LinkedIn / 放作品集

**最终通关标准**：简历顶部挂上「GitHub 链接 + Cloud Run 在线体验链接」，能流利回答 `project_plan.md` 中的 14 道高频面试题。
