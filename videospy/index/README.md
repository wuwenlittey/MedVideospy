# 视频多模态索引与语义检索

索引按默认 10 秒切片，每秒抽取 1 帧，将有序图片和重叠字幕一起交给 WeMM 生成一个 2048 维向量。没有字幕时只使用画面。每个视频使用一个 NanoVectorDB JSON，检索返回候选时间范围，供 `clip_skim` 或 `frame_inspect` 核实。

支持普通本地视频，以及 benchmark 显式注入索引适配器的 MedVidBench 图片序列和 EgoLife 时间线。
其他自定义 Reader 仍会禁用索引工具并记录警告，不重新打开源文件绕过限制。
[MedVidBench](../../benchmark/medvidbench/README.md) 支持预建和首次调用自动建库，
[EgoLife](../../benchmark/egolife/README.md) 必须预建，评测严格按当前提问时间过滤。
文件锁使用 `fcntl`，适用于 Linux 和 macOS。

## 配置和服务

更新项目依赖后，准备一个 YAML 覆盖配置，例如 `semantic.yml`：

```yaml
tools:
  enabled: [overview, semantic_search, clip_skim, frame_inspect]
  semantic_search:
    clip_seconds: 10
    sample_fps: 1
    top_k: 8
    cache_dir: ./output/videospy/index
    benchmark: custom
    model_local_path: null
    model:
      model_name: tencent/WeMM-Embedding-2B
      api_base: http://127.0.0.1:8000/v1
      api_key: EMPTY
      timeout: 120
      max_retries: 3
```

`model_name` 必须与服务的模型名一致，不添加 LiteLLM 的 `openai/` 前缀。地址、模型名和 API key 支持现有的环境变量名解析。Embedding 配置独立于 Agent 的 `--api_base` 等命令行参数。默认工具列表不包含 `semantic_search`，不启用时不会构建索引或连接服务。

### 从本地加载模型

将 `tools.semantic_search.model_local_path` 设为已下载模型的目录后，本地加载优先于远程 `model` 配置，`api_base` 可以保持 `null`：

```yaml
tools:
  enabled: [overview, semantic_search, clip_skim, frame_inspect]
  semantic_search:
    model_local_path: /path/to/WeMM-Embedding-2B
```

先安装本地模式的可选依赖：

```bash
pip install -e '.[local-embedding]'
```

依赖版本按 [WeMM 模型卡](https://huggingface.co/tencent/WeMM-Embedding-2B)配置。首次实际编码时通过 `SentenceTransformer(path, trust_remote_code=True, local_files_only=True)` 加载模型，同一索引实例后续复用。设备由 SentenceTransformers 自动选择。查询使用 `encode_query`，片段的有序 PIL 图片、时间和字幕作为一个多模态文档调用 `encode_document`，继续校验 2048 维向量。

路径支持 `~` 和相对路径，必须是已有模型目录。依赖缺失或本地加载失败会报错，不自动回退到远程服务。设回 `null` 则继续使用远程服务。本地和远程索引分开缓存，本地缓存使用规范化模型目录识别模型，不受远程地址和模型名影响；原地替换本地权重后请使用 `--force` 重建。

### 远程服务

按 [WeMM 模型卡](https://huggingface.co/tencent/WeMM-Embedding-2B)部署服务，使用官方的 `embedding_chat_template.jinja`。模型卡给出的 vLLM 版本为 0.27.0。以下示例为默认 10 张图片配置：

```bash
vllm serve /path/to/WeMM-Embedding-2B \
  --served-model-name tencent/WeMM-Embedding-2B \
  --runner pooling \
  --chat-template /path/to/WeMM-Embedding-2B/embedding_chat_template.jinja \
  --limit-mm-per-prompt '{"image":10}'
```

增加片段长度或采样率时，相应提高服务端图片数量和上下文容量。客户端使用 vLLM 的 `POST /v1/embeddings` 扩展，通过 `messages` 发送多图与字幕。图片最长边缩至 768 像素，不放大小图。查询通过相同接口只发送文本。每片段一个请求，首版顺序构建，不生成 caption，不自动转写音频。

## 预构建与问答

在仓库根目录执行：

```bash
python -m videospy.index build \
  --video_path /path/to/video.mp4 \
  --subtitle_path /path/to/subtitles.srt \
  --config semantic.yml

videospy-cli \
  --video_path /path/to/video.mp4 \
  --subtitle_path /path/to/subtitles.srt \
  --user_query '人物什么时候打开了门？' \
  --config semantic.yml
```

字幕参数可省略，`--config` 可重复。建库命令显示进度、片段数、索引路径和耗时，增加 `--force` 可重建。没有预构建时，Agent 首次调用检索工具会自动建库，因此首次检索可能较慢。同一视频后续问题复用已加载的索引。

索引路径为 `<cache_dir>/<benchmark>/<模型名>/<维度>d_clip<秒数>s_fps<采样率>/<视频名>.<缓存指纹>.json`，
例如 `output/videospy/index/lvbench/tencent_WeMM-Embedding-2B/2048d_clip10s_fps1/wgBlACG927Y.<指纹>.json`。
`tools.semantic_search.benchmark` 默认为 `custom`，三个 benchmark 的预构建和评测入口
分别自动设为 `lvbench`、`medvidbench`、`egolife`。
单视频建库可用 `--benchmark lvbench` 覆盖配置，其他入口需使用相同配置才能共享对应目录。
远程模型名来自 `model.model_name`，本地模式使用模型目录名，Hugging Face snapshot 目录会还原模型仓库名。
目录名中的斜线等字符转为下划线。维度来自实际编码协议，当前固定为 2048，不能仅修改目录名来改变维度。
旧目录布局及缓存根目录下的视频名 JSON 验证有效后可复用，不重新调用片段 Embedding；纯指纹旧文件仅兼容按当前配置可定位的文件。

缓存目录相对于当前工作目录，跨目录运行时建议配置绝对路径。缓存身份包含视频文件名、大小和修改时间、时长、字幕内容、模型、切片和采样配置。更换这些信息会使用新缓存。视频所在目录和远程 API 地址不影响复用，便于在服务器预构建后复制到本机使用。已有视频名索引即使带旧指纹，也会校验元数据后直接复用。相同服务模型名视为同一向量空间，切换到不同权重但仍使用同名模型时，应主动 `--force` 重建。跨机器复制视频时，若一侧修改时间只保留到整秒，允许同一秒内的精度差异，但仍校验其余元数据；双方均保留小数秒时仍严格比较。缓存文件名和锁文件指纹规则不变，已有 JSON 无需改写。缓存不含图片或 API key。并发构建使用文件锁，全部片段完成后原子发布 JSON。失败时清除临时文件，下次从头构建；已有完整文件不会因失败重建而被覆盖。

锁文件统一保存在 `<cache_dir>/.locks/`，文件保留不表示锁仍被占用。
升级到此目录布局前应停止旧版建库进程，避免新旧版本使用不同位置的锁。
旧的根目录 `.lock` 文件不会自动搬移或删除，确认相关进程全部停止后可手动清理。

## 检索行为

工具参数示例：

```json
{"query":"人物打开门", "start_time":null, "end_time":null}
```

`null` 分别代表视频起点和终点。也可指定秒数范围，要求 `0 <= start_time < end_time <= 视频时长`。先筛选与范围重叠的片段，再按余弦相似度选取配置中的 Top-K，结果保留完整片段边界，可能超出指定搜索范围。

工具使用固定模板返回分段的自然语言，不增加模型调用。先召回最多 `top_k` 个片段，默认合并相邻或重叠命中，并按组内最高相似度返回最多 `max_regions` 个候选区域。每个区域列出整体边界、按时间排列的原始片段及各自的余弦相似度，并保留去重后的字幕原文。不生成查看范围或代表帧建议，也不返回采样帧列表。`group_results: false` 仍可用于返回未合并片段的对照实验。时间显示一位小数，相似度显示三位小数，排序和索引仍使用原始精度。范围截断、空区间和无候选会明确说明。候选尚未核实，也不保证覆盖全部事件；相似度不代表置信度，未命中不能证明事件不存在。底层 `VideoIndex.search()` 和索引文件格式不变，已有索引可直接复用。检索占用工具步骤预算，但不计为视觉证据；轨迹的 `retrieval_calls` 单独统计检索，`visual_calls` 仅统计已有视觉工具。

## Semantic Overview

`semantic_overview(query)` 根据 Agent 提供的 query 检索相关片段，按视频时间排序，从命中片段已有的采样时间中去重、均匀选取最多 64 帧，再进行一次视觉模型分析。每 8 帧组成 2×4 拼图，剩余帧单独输入，画面顺序和时间标签保留。返回带时间的自然语言观察与采样覆盖信息，不将检索帧称为已验证关键帧，也不把局部采样当作全视频覆盖。

新工具默认不启用，原 `overview` 保留。主 CLI 和 LVBench 均可使用以下参数做替换对照：

```bash
--enabled-tools semantic_overview clip_skim frame_inspect
```

视觉模型、帧数和字幕窗口配置在 `tools.semantic_overview`。召回数量由该工具独立的 `top_k` 控制，默认 16，不受 `tools.semantic_search.top_k` 影响。两个工具只共享索引和 Embedding 配置（仍位于 `tools.semantic_search`），无需启用 `semantic_search` 工具。新工具直接读取原始召回片段，不受 `max_regions`、`group_results` 影响，已有索引可直接复用。不同 query 允许重新选择画面，相同 query 会被重复检测拦截。

每次调用同时计入 `retrieval_calls` 和 `visual_calls`，这两项不能相加当作总工具调用数。无候选帧或服务失败按工具错误处理，不产生视觉证据。不支持自定义 Reader 的限制与现有索引相同。仅改变工具选择不会重建索引，但尚无有效缓存时仍会自动补建。

## 验证

离线测试：

```bash
python -m pytest -q tests/test_video_index.py
```

测试使用模拟视频和 Embedding 服务，以及真实 NanoVectorDB，覆盖多模态请求、HTTP 重试、时间过滤、缓存、并发和 Agent 联动。真实服务部署后，使用事件时间已知的短视频验证文本检索到候选时间，再回看画面确认。分别记录冷启动建库时间和复用索引后的检索时间，不把建库成本混入后续检索性能。耗时细节记录在 `videospy.index.store` 的 DEBUG 日志中。Agent 默认不打印索引内部日志，启用 `--verbose` 时在检索观察结果旁显示实际使用的索引路径。
