# MedHorizon

MedHorizon 推理与本地评测适配，支持 VideoSpy 和 VideoSeek。参数、运行目录、日志、统计与续跑约定对齐 LVBench / EgoLife。辅助函数放在本目录的 `utils.py`，不导入其他数据集适配器，仅复用核心 agent、公共采样与进化统计模块。

## 数据

默认读取 `data/MedHorizon/DBD123_MedHorizon/medhorizon_test.jsonl`，也支持将该 JSONL 直接放在 `--data-root` 下。发布数据为 340 个视频、1,253 道四选一题，只有 test 划分。`medhorizon_testbench.jsonl` 是相同的嵌套结构，可用 `--metadata-path` 指定；不读取 Swift 扁平格式。

视频路径由标注目录与每条记录的 `video_path` 拼接，例如 `multibypass/SBP12.mp4`。视频另存其他位置时，用 `--video-dir` 指定包含这些子目录的根目录。推理使用完整视频，保留问题内的原始时间坐标。不会按照题目时间自动裁剪视频，也不会传入答案或改写前的标注。

## 推理

在仓库根目录运行。环境与核心 agent 相同，模型配置沿用 `config/videospy` 或 `config/videoseek`。

```bash
# 未下载 MP4 时检查全量标注、题目选项和视频路径，不加载模型或写入结果
python -m benchmark.medhorizon.run --dry-run

# 单题验证，MP4 就绪后运行
python -m benchmark.medhorizon.run --agent videospy --limit 1

# 与 LVBench 一致，debug 按步长 100 取样
python -m benchmark.medhorizon.run --agent videospy --mode debug

# 全量推理，保存至指定目录
python -m benchmark.medhorizon.run --agent videospy --workers 2 \
  --run-dir output/videospy/medhorizon/full

# 指定模型配置，筛选任务和来源
python -m benchmark.medhorizon.run --config /path/to/model.yml \
  --task-ids C1 M1 --datasets tmvp --limit 20

# VideoSeek
python -m benchmark.medhorizon.run --agent videoseek --mode debug
```

采样配置位于 [config/benchmark_sampling.yml](../../config/benchmark_sampling.yml) 的 `medhorizon` 项，与 LVBench 一致：`full: 1`、`lite: 3`、`debug: 100`，即按 `samples[::stride]` 取样。对当前完整数据分别得到 1,253、418、13 道题。小规模结果不代表完整 benchmark 成绩。

可用 `--sample-manifest /path/to/samples.json` 指定 UID 清单，支持 JSON 列表或 `{"sample_ids": [...]}` / `{"uids": [...]}`。先按清单顺序选题，再按任务与来源筛选、按模式步长采样，最后应用 `--limit`。默认没有额外的训练或验证清单，使用发布的完整 test 标注。

VideoSpy 支持重复 `--config` 叠加配置，并支持 `--enabled-tools`、`--evolution-db`、`--evolution-version` 和 `--[no-]evolved-skill` / `--[no-]evolved-memory` / `--[no-]evolved-hyperparameter`。模型参数可通过 `--model-name`、`--api-base`、`--api-key`、`--max-completion-tokens`、`--max-steps` 等覆盖。默认不依赖预建视频索引，显式启用索引工具时使用核心 VideoSpy 索引机制。

### 能力路由

VideoSpy 默认加载 `routing.yml` 中的 MedHorizon 专用路由，13 类题按能力及置信度分配到不同路径：

- PR 走时间先验 `pr_timeline_single_pass`；当前先验覆盖手术阶段题，超声宫缩 PR 安全回退 Base。
- SD 走冻结的置信度门控：独立测试集中的 38 道高置信度题直接采用固定时间先验且不调用模型，其余 27 道题进一步按支持量和距离分为参考引导视觉核验及 Base；不在该测试清单中的先验来源题同样走 Base，避免泄漏。
- LLS、CPR 走 `clip_skim` refine，同时开启高分辨率复查和时间稠密补帧。
- IR 走阶段—器械类别先验：高置信度直接输出，其余参考视觉核验或 Base。
- RL、RSR、LA、size、site、Hist、BPQ、WR 走 Base，不启用额外方案。

每题选中的路由写入 `records.jsonl` 的 `route` 字段，各模块执行详情写入轨迹诊断。
纯 Base 对照可显式关闭：

```bash
python -m benchmark.medhorizon.run --no-specialized-routes
```

重复相同命令并使用相同 `--run-dir` 即可续跑。与 LVBench 一致，包含统计信息的成功作答和无效答案都视为已完成尝试，续跑不会重复作答；执行异常会重试。配置、标注、视频根目录及选题必须与原运行一致，worker 数和日志详细程度可以变化。每题使用独立 agent，避免并发共享对话状态。默认 worker 数为 2。

未指定 `--run-dir` 时，保存到 `output/<agent>/medhorizon/{mode}_{model_name}_{time}`，VideoSpy 目录名额外附带 Git commit ID，与 LVBench 一致。输出目录应位于 `output` 等可写位置，不要设置到 `data` 中。也支持直接运行 `python benchmark/medhorizon/run.py ...`。

每个运行目录包含：

- `run.json`：`dataset`、`agent`、`mode`、`sample_keys`、配置及选题标注快照，API key 隐去。
- `records.jsonl`：逐题追加记录，包含答案、状态、错误、耗时、轮数和 token 用量，同一 UID 以最后一次尝试为准。
- `trajectories/<UID>.json`：逐题 agent 轨迹，包含无效作答和支持快照的异常运行轨迹。
- `predictions.json`：UID 到选项字母的映射，失败为空字符串。
- `metrics.json`：总体与分组准确率、`run_statistics` 运行统计、`evolution_usage` 进化组件使用统计。
- `report.md`：按任务类别汇总 Agent、模式、模型、完成数、准确率、平均轮数、token 和耗时。
- `run.log`：运行参数、逐题状态、agent 详细输出和异常堆栈，续跑时追加。

终端通过 `tqdm` 显示题目级进度，使用 `--verbose` 查看并保存 agent 逐步日志。逐题失败会继续运行其余题目。与 LVBench 一致，全部题目失败时退出码为 1，至少一道有效作答时为 0；部分失败可通过 `metrics.json` 中的 `unanswered` 和逐题记录检查。

## 多模态索引与语义工具

建索引入口与 LVBench、EgoLife 一致，使用核心 `VideoIndex` 和公共批量构建器：

```bash
# 未下载 MP4 时仅检查选题和去重后的视频数量
python -m benchmark.medhorizon.build_index --dry-run

# 全量预建索引，默认 8 个 worker
python -m benchmark.medhorizon.build_index --workers 8 --config /path/to/semantic.yml

# 推理使用相同的 embedding 和缓存配置
python -m benchmark.medhorizon.run --agent videospy --mode debug \
  --config /path/to/semantic.yml \
  --enabled-tools semantic_search semantic_overview clip_skim frame_inspect
```

也可直接运行 `python benchmark/medhorizon/build_index.py ...`。`--config` 可重复叠加，
索引参数读取 `tools.semantic_search`。默认使用完整 test 集，可通过与推理相同的
`--sample-manifest`、`--mode`、`--task-ids`、`--capabilities`、`--datasets`、`--limit` 选题，
再按 `video_path` 去重，每个选中视频构建一次完整视频索引。

视频路径解析与推理相同，支持 `--data-root`、`--metadata-path` 和 `--video-dir`。
索引与推理共用 `medhorizon` 缓存命名空间，保存到
`tools.semantic_search.cache_dir` 下的 `medhorizon/<模型>/<维度与采样参数>/`。
重复执行会复用已有兼容索引，`--force` 强制重建。单个视频失败后继续处理其余视频，
有失败时退出码为 1。建库使用共享的 embedding client，不调用问答模型。

## 评测

推理结束自动评测，也可独立重算，不需要视频或模型服务：

```bash
python -m benchmark.medhorizon.evaluate --run-dir output/videospy/medhorizon/full

# 对外部 UID -> 答案 JSON 按完整标注评测，指标输出到标准输出
python -m benchmark.medhorizon.evaluate --predictions /path/to/predictions.json
```

主指标为逐题选项准确率 `correct / total`，范围为 0 到 1，Markdown 报告显示百分比。使用核心 `normalize_answer` 提取明确给出的选项字母，例如 `A`、`(A)`、`Final answer: A`；不使用 LLM 裁判，也不从解释文本猜测选项。缺失、无效和失败结果均计为错误，不从分母排除。

同时按 `task_id`、`task_name`、`task_class`、`category`、`dataset`、`organ`、`scene_type` 和 `duration_tier` 分组统计。`answered` 是有效回答数，包含选错的答案。运行目录评测使用 `run.json` 的选题快照，外部预测评测使用完整标注，外部文件的缺失 UID 计错、未知 UID 报错。

本地数据未附官方评测脚本，这里实现可复核的四选一准确率，不声称复现未提供的官方聚合规则。

## 验证

```bash
python -m unittest tests.test_medhorizon tests.test_medhorizon_index -v
```

测试使用临时标注、模拟 agent、视频读取器和 embedding client，覆盖推理评测、索引去重、缓存复用及异常恢复，不依赖真实 MP4 或模型服务。
