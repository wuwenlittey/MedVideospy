# MedVideoSpy：统计先验与动态路由版本

本分支 `prior-routing` 整理了 MedHorizon / MedVidBench 上的先验增强视频理解智能体，供换服务器部署、复核实验与继续研究使用。它以本仓库 `main` 的 `25bbf46` 为基础，迁入原实验工作目录 `Videospy_cvpr` 中的先验实现和冻结资产；原目录的 Git 基点为 `ec7c5c6`，但包含未提交修改，因此不能把该提交号当成完整实验版本。

**当前方法是不微调模型的统计先验路由，而非已经实现的医学知识学习。** 先验主要来自来源集标签统计和人工编写的任务模板。系统依据题型与先验置信度，选择直接作答、参考引导的视觉核验、局部视觉补充或普通视频智能体。文末单独列出后续知识化改进方向。

已有 VideoSpy 工具、模型客户端、轨迹、视觉记忆与 RSI 代码继续复用，没有另复制一套 Base。先验实验预设关闭视觉记忆、进化与 observation judge，以免混入其他实验机制。旧项目说明归档于 [docs/README_base.md](docs/README_base.md)。

## 1. 快速部署

推荐 Linux、Python 3.11，并准备系统级 FFmpeg。视频解码使用 Decord。模型权重、模型推理服务器、原始视频/图片、官方数据集评测程序均不随代码上传。

```bash
git clone --branch prior-routing https://github.com/wuwenlittey/MedVideospy.git
cd MedVideospy
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[priors,dev]'
cp .env.example .env
# 编辑 .env，填写已经启动的 OpenAI-compatible 服务地址与模型名
set -a
source .env
set +a
python scripts/check_priors.py
```

所有下述命令都在仓库根目录运行；本分支推荐源码 editable 安装，benchmark 与资产路径按仓库布局解析，不是一个独立分发的推理 wheel。`priors` 额外安装 SciPy，部分先验构建器的 MILP 划分需要它。未提供全环境锁文件；正式复现实验时另外记录 Python、依赖、模型权重与推理服务版本。

`.env` 不会自动读取，上面的 `source` 必须执行。环境变量含义：

| 变量 | 作用 |
| --- | --- |
| `VIDEOSPY_MODEL` | LiteLLM 模型标识，例如 `openai/Qwen3.5-9B` |
| `OPENAI_API_BASE` | 问答和视觉工具共用的模型服务，例如 `http://127.0.0.1:23334/v1` |
| `OPENAI_API_KEY` | 该服务的密钥；本地免鉴权服务可使用 `dummy` |
| `MEDVIDBENCH_JUDGE_MODEL` | 官方评测调用的裁判模型服务名，例如 `Qwen3.5-4B`，通常不带 LiteLLM 的 `openai/` 前缀 |
| `MEDVIDBENCH_JUDGE_API_BASE` / `MEDVIDBENCH_JUDGE_API_KEY` | 裁判服务连接参数 |

`config/priors/runtime.yml` 将 agent、overview、clip_skim、frame_inspect 都指向这些环境变量。仅给 agent 改模型而漏改视觉工具，会得到混合模型实验；请使用该预设。可用重复的 `--config` 叠加自己的 `*.local.yml`，后者不入 Git。

典型数据目录：

```text
data/
├── MedHorizon/
│   └── DBD123_MedHorizon/
│       ├── medhorizon_test.jsonl
│       ├── multibypass/*.mp4
│       ├── tmvp/*.mp4
│       └── ...
└── MedVidBench/
    ├── MedVidU_ECCV2026_TrainVal/
    │   ├── medvidu_eccv2026_trainval.json
    │   └── valdata/...
    ├── MedVidBench-Leaderboard/...
    └── MedVidBench-data/             # 可选：无标签 leaderboard test
        ├── cleaned_test_data_11_04.json
        └── testdata/...
```

也可在 `data` 尚不存在时链接到自己的数据根目录：`ln -s /mnt/datasets data`。MedHorizon 支持 `--data-root`、`--metadata-path`、`--video-dir`；MedVidBench 支持 `--metadata-path`、`--frame-root`。原始 JSON 的条目顺序和 UID 必须与冻结清单对应，不能重排后继续使用原清单。

### MedHorizon：先检查，再推理

```bash
python -m benchmark.medhorizon.run --dry-run \
  --sample-manifest experiments/test/medhorizon/full_fixed20_heldout.json

# 首次可加 --limit 2，并使用单独的 smoke 输出目录
python -m benchmark.medhorizon.run --agent videospy --mode full --workers 2 \
  --sample-manifest experiments/test/medhorizon/full_fixed20_heldout.json \
  --config config/priors/runtime.yml \
  --run-dir output/priors/medhorizon_routed

# 同一 held-out 清单上的 Base 对照
python -m benchmark.medhorizon.run --agent videospy --mode full --workers 2 \
  --sample-manifest experiments/test/medhorizon/full_fixed20_heldout.json \
  --no-specialized-routes --config config/priors/runtime.yml \
  --config config/priors/base.yml \
  --run-dir output/priors/medhorizon_base

# 推理后自动计算准确率；也可独立重算
python -m benchmark.medhorizon.evaluate --run-dir output/priors/medhorizon_routed
```

MedHorizon 的 `routing.yml` 由适配器自动加载，不必额外指定。**不要省略 held-out 清单**：不指定时会跑完整 1,253 题，其中包含构建先验的来源视频，不能作为独立测试成绩。`full/lite/debug` 步长分别为 1/3/100；筛选后才抽样，`--limit` 最后应用。

**SBP 文件编号映射：** `benchmark/medhorizon/assets/sd_sbp_video_map.json` 保存旧服务器的文件映射。当前 runner 仅在 `medhorizon_routing.resolve_sbp_video_map: true` 时应用，默认不启用，按发布标注路径读视频。若迁移的是旧服务器那批重命名文件，应先核对文件内容、时长和映射，再在本地配置开启；Base 与先验组必须使用一致的视频对应关系。对原版命名视频可叠加 `config/priors/medhorizon_original_video_names.yml` 清空映射路径。映射构建器的时长匹配只是辅助，不能保证语义身份正确。

### MedVidBench：当前八任务组合

```bash
python -m benchmark.medvidbench.run --agent videospy --mode full --workers 2 \
  --sample-manifest experiments/data_splits/main/medvidbench/current_routes_test_seed42.json \
  --config config/priors/runtime.yml --config config/priors/medvidbench.yml \
  --run-dir output/priors/medvidbench_routed

python -m benchmark.medvidbench.run --agent videospy --mode full --workers 2 \
  --sample-manifest experiments/data_splits/main/medvidbench/current_routes_test_seed42.json \
  --config config/priors/runtime.yml --config config/priors/base.yml \
  --run-dir output/priors/medvidbench_base

python -m benchmark.medvidbench.evaluate \
  --run-dir output/priors/medvidbench_routed \
  --leaderboard-dir data/MedVidBench/MedVidBench-Leaderboard
```

这里务必显式给 `--agent videospy`。当前协议清单不是默认的 `test.json`。小规模检查可把 `--mode full` 改为 `--mode debug` 并换一个输出目录；MedVidBench 没有 `--limit` 参数，`full/lite/debug` 步长为 1/10/100。

评测依赖用户提供的官方 Leaderboard 源码及其依赖，具体参考 [benchmark/medvidbench/README.md](benchmark/medvidbench/README.md)。推理不自动启用官方评测，需上面的独立命令或 `--evaluate`。`--skip-llm-judge` 只算确定性指标，不会得到完整 DVC/VS/RC 裁判分数。裁判模型、采样参数和代码版本会影响结果。

相同参数与输出目录可续跑；改变选题、模型或路由后应使用新目录，以免混合结果。无标签 `leaderboard_test` 是另一份数据，不能用本地带标签评测结果替代提交成绩。

## 2. 核心代码在哪里

| 模块 | 路径 | 职责 |
| --- | --- | --- |
| 公共 agent | `videospy/agent.py` | 工具循环、专用路由入口、直接答案、视觉证据检查、轨迹 |
| 模型与配置 | `videospy/model.py`、`config/videospy/` | OpenAI-compatible 调用、配置合并、环境变量解析 |
| 基础视觉工具 | `videospy/tools/{overview,clip_skim,frame_inspect}.py` | 全局概览、片段采样、指定时刻检查 |
| 局部 Refine | `videospy/tools/clip_refinement.py` | 高分辨率复查与时间补帧 |
| PR / SD / IR | `videospy/pr_single_pass.py`、`videospy/sd_hierarchical.py`、`videospy/ir_instrument.py` | 先验读取、评分门控、提示词生成 |
| MedHorizon | `benchmark/medhorizon/{dataset,router,run,evaluate}.py` | 数据规范化、能力路由、并发推理、准确率 |
| MedVidBench | `benchmark/medvidbench/{router,gating,run,evaluate}.py` | 任务路由、先验门控、推理、官方指标桥接 |
| STG | `benchmark/medvidbench/stg_spatial.py` | 空间参考与视觉跟踪提示 |
| 稀疏图像序列 | `benchmark/medvidbench/image_sequence.py` | 将数据集图片按原始时间轴提供给视频工具 |
| 可选语义索引 | `videospy/index/`、两个 benchmark 的 `build_index.py` | 视频片段 embedding 缓存与检索；默认先验预设不用 |
| 先验构建 | 两个 benchmark 中的 `build_*.py` | 来源划分、统计、模板资产生成 |
| 冻结先验 | 两个 benchmark 的 `assets/*.json` | 实际推理加载的离线资产 |
| 冻结划分 | `experiments/test/medhorizon/`、`experiments/data_splits/main/medvidbench/` | 来源/测试 UID 或样本索引 |
| 部署预设 | `config/priors/` | 模型连接、Base、先验版本开关 |

主干的 `videospy/visual_memory/`、`videospy/evolving/`、`videospy_rsi/` 等仍保留，用于后续研究，不等于本分支先验方法的组成部分。`observation_judge.py`、`pr_refinement.py` 与旧版/crossfit 资产也属于可选或历史实验，当前默认路由不启用。

## 3. 方法：每一步实际上做什么

### 3.1 离线：从来源视频构建 JSON

先固定来源视频和测试清单；只用来源集的回答/阶段/区间/框/评分等标注生成统计资产。不同构建器会计算阶段归一化位置、类别分布、评分分布、目标空间统计，或从标注配合人工规则构成描述模板。存储形式是普通 JSON，**不是模型参数，也不是自动训练出的 skill**。

例如 [pr_timeline_fixed20_seed42.json](benchmark/medhorizon/assets/pr_timeline_fixed20_seed42.json) 中的真实条目：

```json
"Dividing Ligament and Peritoneum": {
  "count": 4,
  "support_videos": 4,
  "median_position": 0.21341982,
  "mad": 0.02307066
}
```

这表示该阶段有 4 条来源记录、来自 4 个视频；阶段标注区间中点在完整视频中的相对位置中位数约为 21.34%；`mad` 是这些位置相对于中位数的绝对偏差的中位数，约 2.31 个视频进度百分点。当前 PR 门控使用中位位置与视频支持数，**没有把保存的 `mad` 用作门控阈值**。

### 3.2 在线：先路由，再决定看多少视觉证据

```text
问题 + 数据来源/题型 + 合法输入元数据
    → benchmark 适配器规范化
    → 选择能力/任务路由
    → 查 JSON 中相关条目，计算支持量、距离、概率/间隔
    → 高置信度：部分任务直接输出，无模型调用
      有参考：拼接任务提示词，执行受限视觉检查后回答
      局部细节任务：Base 工具循环 + Refine
      无可靠参考：Base 视觉工具循环
    → 保存逐题路由、轨迹、答案与指标
```

这里的“动态”主要指根据样本与先验统计的确定性门控，不是另训练了一个路由网络，也不是额外用一个 LLM 来选择路由。

**JSON 不是整体原样塞进上下文。** PR 的 `timeline_decision()` 先筛选选项对应阶段，计算 `r=(start+end)/(2×duration)` 和 `distance=|r−median_position|`；随后 `initial_prompt()` / 后续核验提示通过 Python 字符串格式化生成文字。MedVidBench 的 `prior_reference()` 与 `gated_question()` 采用相同思路。生成参考文字本身不调用 LLM；后续 agent 作答及视觉工具分析才调用模型。部分引用模板会格式化嵌套字段或局部 JSON，但不会加载整份资产进入对话。

例如给上面阶段一个**演示输入** `r=0.25`、选项字母 `A`，它的距离为 `0.03658018`，输出排名行会是：

```text
- A. Dividing Ligament and Peritoneum: temporal distance 0.037, supported by 4 source videos
```

若该题进入参考视觉分支，真实提示词模板的部分内容是：

```text
[PR single-pass inspection required]
Call clip_skim exactly once with start_time=... and end_time=... .
...
Reliable timeline references, ranked by proximity (reference only, not visual evidence):
- A. Dividing Ligament and Peritoneum: temporal distance 0.037, supported by 4 source videos
...
The default reference answer is A. Treat the reliable timeline references and their ranking as the primary evidence.
The inspection is a conservative contradiction check, not a fresh unconstrained classification.
```

上面的省略号表示还有候选项与采样说明，不是逐字完整对话，也不是一个新的实测案例。完整模板见 `videospy/pr_single_pass.py`，真实运行展开后的内容在 `trajectories/<UID>.json`。尤其需要注意：当前 PR 提示词确实偏向先验、要求强视觉反证才推翻它；不能将它描述成无偏的医学知识推理。

### 3.3 MedHorizon 的具体路由

| 能力 | 当前行为 |
| --- | --- |
| PR 阶段识别 | 至少两个可匹配候选；最优阶段支持视频 ≥3、距离 ≤0.15、次优距离减最优距离 ≥0.075 时直接作答。否则有支持充分的阶段参考则执行单次片段视觉核验；没有可靠参考或非手术阶段任务回退 Base |
| SD 阶段判别 | 来源阶段位置以带宽 0.04 的核密度方式打分；冻结门控清单的 65 道测试题中，38 道直接采用先验、15 道参考视觉核验、12 道 Base。未知 UID 默认 Base |
| IR 器械识别 | 查询来源集中的阶段—器械分布；默认支持视频 ≥4、最高比例 ≥0.75、概率差 ≥0.40 进入高置信度分支，其余按参考可用性视觉核验或 Base |
| LLS、CPR | clip_skim 上开启高分辨率复查与时间补帧，各默认 4 帧，每题最多对一个片段 Refine |
| RL、RSR、LA、size、site、Hist、BPQ、WR | Base |

PR 核验默认目标区间内 12 帧，前后各 2 帧；SD 视觉分支默认区间内 12 帧、前后各 4 帧。前后上下文窗口默认 30 秒，实际受视频边界约束。默认 Base overview 64 帧、clip_skim 16 帧、frame_inspect 最多 4 帧；任务路由可能覆盖这些设置。

SD 的冻结门控门槛保存在 `sd_fixed20_gate_seed42.json`，不要把其 UID 表误当成能直接泛化到任意新数据集的通用决策器。新数据上应重新计算可迁移的门控特征和校准，而不是沿用测试 UID。

### 3.4 MedVidBench 的具体路由

入口配置为 `config/priors/medvidbench.yml`，加载 `final_routed_prior_seed42.json`。该文件组合八个任务组件；`router.py` 中较早的静态任务映射不等于最终执行路径，最终以 `gating.py` 和轨迹里的 gate 为准。本次对 3,267 题做了不调用模型的完整路由检查，分支计数及元数据哈希见 [route_audit.json](docs/priors/route_audit.json)。

| 任务 | 先验内容与执行方式 |
| --- | --- |
| CVS | 按视频相对位置加权的三个标准评分分布；支持充分时给参考并检查视觉证据；缺少校准时可回到 Refine |
| Skill assessment | 操作类别下六个评分维度的分布，按支持量及分布置信度决定参考分支 |
| Next action / NAP | 优先按“数据来源＋候选动作集合”查询类别概率，不足时查来源级分布。当前直接作答需支持视频 ≥4、记录 ≥100、最高概率 ≥0.6、概率差 ≥0.4；较弱可靠分布走视觉核验 |
| TAL | 动作/手术类型的区间密度、持续时间与出现次数；最终组合资产中强参考也可能回退 Base、较弱参考用于搜索引导。保留 focused/partial 实验分支，不能只凭文件名判断当前全部启用 |
| STG | 目标框中心/尺寸与运动统计，按目标及来源支持程度选择空间参考或视觉跟踪；CholecTrack20 有专门保护逻辑 |
| DVC | 手术级事件布局、描述槽位和转移统计，按 full/partial 可信度注入。AVOS/CholecT50 保留 legacy4 取帧，其他相应模板路径可用 timeline12 |
| VS | 按手术类型组织的段落模块与表达约束，full/partial 门控 |
| RC | 对象角色、动作与区域描述槽位，按支持程度引导视觉描述 |

`prior_visual` 通常限制为一次成功视觉观察，允许失败工具调用重试；TAL/DVC 的部分专用分支有不同轮数和取帧预算。只有 `prior_direct` 不需要视觉调用。参数细节以 `gating.py`、各组件 JSON 和 `build_task_agent_config()` 为准。

## 4. 先验有多少、分别保存在哪里

按任务机制计 **11 组：MedHorizon 3 组，MedVidBench 8 组**。这不是 JSON 文件数量：split、gate、映射、历史版本、总包均会增加文件数，也不是所有阶段/器械条目的数量。

| 数据集/机制 | 当前主要资产（相对对应 benchmark 的 `assets/`） |
| --- | --- |
| MH PR | `pr_timeline_fixed20_seed42.json` |
| MH SD | `sd_timeline_fixed20_seed42.json` + `sd_fixed20_gate_seed42.json` |
| MH IR | `ir_instrument_fixed20_seed42.json` |
| MV CVS | `cvs_score_prior_seed42.json` |
| MV Skill | `skill_score_prior_seed42.json` |
| MV Next action | `next_action_prior_seed42.json` |
| MV TAL | `tal_time_prior_seed42.json` |
| MV STG | `stg_spatial_prior_seed42.json` |
| MV DVC | `dvc_template_prior_seed42.json` |
| MV VS | `video_summary_template_prior_seed42.json` |
| MV RC | `region_caption_template_prior_seed42.json` |
| MV 最终运行总包 | `final_routed_prior_seed42.json`，实际由 runtime 读取；修改单个组件不会自动更新它 |

按**内容**可归为五类：时间/流程位置（PR、SD、TAL）、类别关联（IR、NAP）、评分分布（CVS、Skill）、空间几何（STG）、结构化描述模板（DVC、VS、RC）。按**运行角色**可归为三类：直接决策参考、视觉观察/搜索参考、输出组织参考；同一资产可同时承担多个角色。

`time_prior_fixed20_seed42.json` 保存 MedHorizon 来源视频划分；`sd_sbp_video_map.json` 是视频对应关系；它们不额外算作一种医学先验。`pr_timeline_calibration_105.json`、`sd_timeline_crossfit_seed42.json`、MV `prior20*`、`prior51*`、`dvc_template_prior_v2*` 是历史实验资产，保留用于追溯，不是当前默认总包的替代品。

## 5. 划分协议与复现边界

### MedHorizon：固定 20% 视频来源集

发布标注 340 个视频、1,253 题。固定选 68 个视频作为先验来源，从测试中移除这些视频上的全部 306 题，得到 **272 个视频、947 题**的 held-out 集。选择过程含来源/标签覆盖约束，并非简单随机抽 20% 问题；相关实现见 `build_fixed_time_prior_split.py`。

- 总测试清单：`experiments/test/medhorizon/full_fixed20_heldout.json`。
- PR/SD 来源与测试：同目录 `time_prior_fixed20_*`。
- IR 来源与测试：同目录 `ir_fixed20_*`。
- GPU 分片仅用于并行执行，合并时按 UID 去重，不能平均两个分片的百分比。

### MedVidBench：当前按任务划分的 3,267 题

| 任务 | 来源题数 | 测试题数 |
| --- | ---: | ---: |
| CVS | 301 | 299 |
| Skill assessment | 75 | 75 |
| Next action | 335 | 335 |
| Video summary | 290 | 290 |
| Region caption | 155 | 155 |
| Dense captioning | 740 | 740 |
| TAL | 883（另利用 DVC 来源区间） | 817 |
| STG | 224 | 556 |
| 当前测试合计 | — | **3,267** |

清单都在 `experiments/data_splits/main/medvidbench/`，八个 `*_test_seed42.json` 的并集是 `current_routes_test_seed42.json`；`current_routes_test_seed42_audit.json` 记录组成。来源文件与每个组件 JSON 的 `protocol` 对应。

**视频隔离的范围是组件/任务内部，不是跨任务全局隔离。** 对原始元数据复核得到来源视频并集 216、测试视频并集 271，跨任务交集 42。总包的 `video_overlap: 0` 必须结合 `scope: componentwise task-specific video-disjoint priors` 理解，不能宣传为所有任务统一的 unseen-video 协议。TAL 还利用 DVC 来源区间，需同时审计其跨任务依赖。后续论文应新增一次全局固定视频划分并冻结超参数。

不要混用其他历史协议：原 `train.json/test.json` 为 5,146/1,124 题；`prior20` 是原 1,124 题内部的 225/899 来源/测试划分；`prior51` 是全 6,270 题的 3,189/3,081 划分。当前 3,267 题组合不是这些协议的别名。leaderboard 无标签集合又是独立的数据版本。

## 6. 怎么测评、结果保存在哪里

### MedHorizon

每题四选一，`normalize_answer` 提取选项字母，指标为 `correct / total`，失败、缺失和无效输出均计错，不调用裁判模型。

### MedVidBench

推理适配器生成结果后，`benchmark/medvidbench/evaluate.py` 转换格式并调用本地官方 Leaderboard 源码。CVS、NAP、Skill、STG、TAL 和 DVC F1 等各按相应实现计算；DVC、VS、RC 的部分分数调用 LLM 裁判。`nap_acc` 是官方指标，`nap_exact_acc` 是补充的精确标签匹配指标，二者可能不同。

当前评测会筛掉部分执行失败记录，因此**必须同时报告计划题数、成功评测题数和失败数**，不能只比较平均分。不要把先验直接返回答案的正确率等同于视觉理解能力提升，也不要把裁判评分当作同一量纲的准确率。

| 输出文件 | 用途 |
| --- | --- |
| `run.json` | 模型、配置、清单、数据路径等运行快照；密钥应被隐藏 |
| `records.jsonl` | 逐题状态、预测、路由、耗时/调用等；续跑可能追加多次记录，按 sample key 取最后一次 |
| `trajectories/*.json` | 展开后的上下文、工具调用、视觉结果和诊断，用于核对真实注入内容 |
| `predictions.json` | 汇总预测 |
| `metrics.json` / `report.md` | 推理与本地统计；MedHorizon 的准确率也在这里 |
| `evaluation.json` | MedVidBench 官方评测结果、裁判信息与警告；不是 `metrics.json` 的同义文件 |
| `run.log` | 调用、异常与运行日志 |

### 找到的历史结果（非此次重新跑模型得到）

脱敏提取的指标与原文件路径、SHA-256 保存在 [docs/priors/historical_results.json](docs/priors/historical_results.json)。原始大型输出和轨迹留在旧服务器 `Videospy_cvpr/output/videospy/`，没有上传。

MedHorizon 的 `full_routed_fixed20_heldout_{4b,9b}_20261028_gpu{0,1}/metrics.json` 合并结果：

| 模型 | 正确/总数 | 准确率 |
| --- | ---: | ---: |
| Qwen3.5-4B + 路由 | 471/947 | 49.74% |
| Qwen3.5-9B + 路由 | 498/947 | 52.59% |

MedVidBench 的 `current_split_base_9b_20261103/evaluation.json` 与 `final_routed_9b_20261102/evaluation.json`：

| 指标 | 9B Base | 9B 路由 |
| --- | ---: | ---: |
| CVS_acc | 0.5139 | 0.7860 |
| NAP_acc | 0.2060 | 0.3552 |
| SA_acc | 0.0933 | 0.3778 |
| STG_mIoU | 0.0479 | 0.1210 |
| TAG_mIoU@0.3 | 0.2312 | 0.2216 |
| TAG_mIoU@0.5 | 0.1768 | 0.1657 |
| DVC_F1 | 0.2646 | 0.2731 |
| DVC_llm | 2.1207 | 2.1921 |
| VS_llm | 3.3890 | 4.3862 |
| RC_llm | 2.7406 | 3.1445 |

这两次计划均为 3,267 题，历史路由评测实际使用 3,261 条（6 条 STG 失败），不能称为所有题完全一致的无失败比较。裁判为 Qwen3.5-4B。TAL 指标没有提升，保留这一结果以避免选择性报告。之后的重试输出未静默合并到这张表。

## 7. 如何改进与重新构建

先保留这些冻结 JSON 与清单，在新的输出路径/分支上构建新版本，避免覆盖基线。主要入口：

| 目标 | 构建脚本 |
| --- | --- |
| MH 固定来源划分与 PR | `benchmark/medhorizon/build_fixed_time_prior_split.py`、`pr_timeline.py` |
| MH SD 校准/门控 | `build_sd_fixed_calibration.py`、`build_sd_gated_manifests.py` |
| MH IR | `build_ir_instrument_prior.py` |
| MV 八类组件 | `benchmark/medvidbench/build_{cvs_score,skill_score,next_action,tal_time,stg_spatial,dvc_template,video_summary_template,region_caption_template}_prior.py` |
| MV 历史通用划分 | `build_priors.py`、`build_prior51_split.py` |

先阅读对应脚本参数与默认输出位置；部分旧实验构建器仍固定了输出路径，不要在冻结基线上直接执行。需要原始元数据，部分模板还含人工编写规则，不能理解为完全自动知识抽取流水线。最终总包是历史组合资产；本分支保留其确切内容和校验值，没有声称仅重新运行单个构建器即可逐字重建总包。

后续研究建议分四步进行：

1. 将位置/类别统计升级为带来源证据的“手术—阶段—操作—器械—解剖结构”表示，保留允许分支、可选步骤、异常和顺序变化，避免假设所有手术步骤严格相同。
2. 把知识用于提出可检验的视觉假设与决定观察位置，要求答案关联实际帧/片段证据；单独统计先验正确、视觉纠错、先验误导三种情况。
3. 将任务过程抽象为可组合的 skill，明确输入、步骤、证据要求、停止条件与失败回退，而不是把固定答案模板换一个名字。
4. 采用全局视频隔离、来源集内部调参、跨数据集/术式/题型迁移和相同视觉预算对照；分别报告纯先验、纯视觉、融合、打乱/错误先验消融。

以上是后续方向，**不属于当前已实现的功能或已验证结论**。

## 8. 验证与发布范围

```bash
# 纯标准库：核对资产哈希、当前组合清单与组件划分
python scripts/check_priors.py

# 无真实模型调用：先验和公共 agent 回归
python -m pytest -q \
  tests/test_pr_single_pass.py tests/test_pr_refinement.py \
  tests/test_ir_instrument.py tests/test_sd_hierarchical.py \
  tests/test_medhorizon.py tests/test_medhorizon_index.py \
  tests/test_medvidbench_router.py tests/test_medvidbench_judge_config.py \
  tests/test_clip_refinement.py tests/test_videospy.py \
  tests/test_observation_strategy.py tests/test_observation_judge.py \
  tests/test_visual_memory_integration.py tests/test_visual_memory_switches.py
```

发布验证记录见 [docs/priors/VALIDATION.md](docs/priors/VALIDATION.md)。本次代码迁移不等于在新服务器重跑了全量模型实验；完整复现仍需数据、模型服务、裁判和官方评测依赖。仓库还保留主干旧实验测试与脚本，全量测试的已知失败单独记录，不把它们描述为全部通过。

上传范围包括核心代码、测试、冻结先验、划分清单、部署配置与说明；不上传 API 密钥、模型权重、原始数据、视频/图片、缓存、运行日志和完整轨迹。代码沿用仓库 LICENSE；数据和官方评测程序遵循各自授权。
