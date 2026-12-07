# 项目交接文档 · Name That LLM W14 V16

> 交接对象：接手本方案继续迭代或复现的同学
> 版本：W14 V16（GLM 复核覆盖 60%）
> 代码快照时间：2026-12-07
> 权威代码：`notebook/name-that-llm-w14-v16-glm-coverage-60.ipynb`（Kaggle 内核 `ye070301/name-that-llm-w14-v16-glm-coverage-60`，私有）

---

## 1. 一屏摘要

| 项 | 内容 |
|---|---|
| 任务 | 18 类文本作者归属，指标 balanced accuracy |
| 当前公榜（已验证） | W14 V12 = **0.729** |
| 本版改动 | 双 GLM 似然的复核覆盖上限 55% → **60%**，其余流程与参数不变 |
| 本版公榜 | **未验证**（V15、V16 都还没提交过） |
| 本地回放 | 2,699 条全量：V12 1,862 → V16 **1,869** 条正确 |
| 运行环境 | Kaggle Code Competition，2× T4，无联网，≤ 9 小时 |
| 主要风险 | 增加 50.6% 的 GLM token 工作量，可能触发时间回退；本地回放非独立验证 |
| 交付物 | `submission.parquet`（`id,model` 两列，18 个合法标签） |

---

## 2. 当前状态

### 2.1 版本谱系

```
V12（0.729，已提交）
 └─ V15：自适应覆盖，上限 55%（未提交）
     └─ V16：上限提到 60%（本快照，未提交）
```

V16 相对 V12 只动了一处：`--max-cover 0.60`。其余——双 GLM 概率排序、PB115 分类器、GLM54 条件投票、Apex V2 后处理、尾部混合权重 0.60——沿用 V12/V15。

### 2.2 本地回放（探索性，不可当作独立验证）

| 回放集 | V12 · 40% | V15 · 55% | V16 · 60% |
|---|---:|---:|---:|
| 90 个开发提示词，1,619 条 | 1,115 | 1,118 | 1,119 |
| 60 个预留提示词，1,080 条 | 756 | 756 | 758 |
| 150 个提示词全量，2,699 条 | 1,862 | 1,865 | 1,869 |

三点必须清楚：

1. 回放用的是「三个读者代理组合 + 完整分类器」，不是全量读者集成，绝对分数低于线上。
2. reader 的折号是从已有预测反推的，没有独立训练记录可以确认。
3. 60 个预留提示词在后几轮候选探索中被反复用过，已经污染。

全量回放里 60% 方案相对 40%：**9 条由错改对、2 条由对改错**，净 +7。

### 2.3 运行时间预算

- GLM token 工作量：60% 比 40% 多 **50.6%**，比 55% 多 **9.5%**（仅 GLM 阶段，不是整本 Notebook 的耗时增幅）
- `RUN_LIMIT_S = 7.0 h`：S10 读者集成阶段的时间上限，剩下的约 1.8–2 小时归 V1
- `V1_DEADLINE_H = 8.8`：V1 阶段的硬截止（总时长上限 9 h 留 0.2 h 余量）
- `COMP_SEC = 0.0`：旧 stacking 集成（comp_stack）已关闭，省下的约 30 分钟 GPU 时间留给 V1
- 队列策略：原 40% 队列保留 10% 时间余量，扩展队列保留 25%，并为第二个 GLM 预留时间；实际覆盖以隐藏测试运行日志为准

---

## 3. 复现步骤

### 3.1 最短路径（推荐）

1. 打开 Kaggle 内核 `ye070301/name-that-llm-w14-v16-glm-coverage-60`（或在 Kaggle 新建 Notebook 后粘贴本仓库的 `.ipynb` 内容）。
2. 确认内核设置与 `kernel-metadata.json` 一致：GPU T4 ×2、关闭联网、`machine_shape: NvidiaTeslaT4`。
3. 按 `kernel-metadata.json` 的 `dataset_sources` / `kernel_sources` / `model_sources` 全部挂载（少一个，第 5–7 单元格的断言会直接失败）。
4. 点 Run All 跑通交互预览（`FAST_COMMIT` 路径，只做断言与冒烟测试，几分钟）。
5. Save Version → **Save & Run All (Commit)**，等待 9 小时内的完整重跑，产出 `submission.parquet`。

`FAST_COMMIT` 的判定是：`KAGGLE_IS_COMPETITION_RERUN` 未设置 **且** `test.csv` 少于 50 行。正式评分重跑时该环境变量存在，所以永远走全量路径——这是本方案区分「预览」与「评分」的唯一开关。

### 3.2 本地复现

不现实，也不必要：需要 27 个数据集、10 个上游内核输出、9 个基座模型（含 38B 级 GGUF 分段共 25 个文件、单个最大 15.6 GB），以及 CUDA 13 运行时。全部逻辑依赖 `/kaggle/input` 的挂载布局。若确需离线审计，可只跑 `modules/` 里与数据无关的部分（如 `pngy_residual.py` 的残差拟合）做单元验证。

---

## 4. 输入依赖清单

完整清单以 `kernel-metadata.json` 为准：**27 个数据集 + 10 个内核输出 + 9 个基座模型 + 1 个赛题数据集**。

### 4.1 按用途归类

| 用途 | 来源 | 说明 |
|---|---|---|
| GLM 分层 GGUF | `tbn12321/glm53-iq3xxs-segs-a-mirror2`（10 段）、`...segs-b-mirror2`（9 段）、`tbn12321/glm53-flash-iq3xxs-segs-mirror2`（6 段） | IQ3_XXS 量化，按层切段，逐段做前向 |
| V1 二进制与训练 | `estopadilla/ntl-glm-prefix-ab`（内核输出，含 `ntl-bin/ntl-segrun` 与 CUDA 13 `lib/`）、`estopadilla/ntl-glm-likelihood-train` | 二进制校验 sha256 = `a9e071e1…`，缺失或哈希不符直接退出 |
| PB115 特征 | `lumibee/ntl-prefixb-full-115` | 115 维 token 对齐特征 + `spec.json` |
| 读者适配器 | `dhruvtibarewal/nlm-l24-adapters(-v5)`、`nuridudak/ntl-q14-lora(-v4)`、`nishantdahal/ntl-two-stage-lora`、`zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` | 多折 LoRA，每折一个 `heads.pt` |
| 多深度 / native | `dhruvtibarewal/nlm-enc-v5`、`lightningv08/ntl-olmo2-native24-final-inference-assets` | Qwen3-Embedding-8B 多深度五折 |
| GSQ 蒸馏头 | `bbucxi/qwen35-9b-safetensors` + 内核输出中的 `gsq3-base` / `gsq120k-trained` | Qwen3.8 27B 蒸馏头，预算受限时按 3.25% 抽样参与 |
| prefit core | `nuridudak/ntl-svc-prefit-pool-v4n` | 分片 zip（`ntl666-prefit.partNNN.bin`），有 COMPLETE / provenance 校验 |
| 扩展语料 | `crtproduction/name-that-llm-open-pool`、`prvsiyan/…extended…`、`abdullah1afify/ntl-generations`、`dophuchung/ntl-proxy-generations`、`lucasboesen/ntl-free-proxy-generations`、`dhruvtibarewal/nlm-matched-clean` | 按 match_weight 加权抽样补齐类别 |
| 风格/编码器头 | `kirilltym/ntl-spectral-style-heads-paired-4404`、`pjmathematician/ultrabert-380m-ntl`、`lucasboesen/name-that-llm-*-weights` | DeBERTa-v3-large 与 ELECTRA 系读出头 |
| 基座模型 | `qwen-lm/qwen-3`（4b/8b/14b base、8b/14b）、`qwen-lm/qwen2.5`（7b/14b）、`qwen-lm/qwen-3-embedding/8b`、`alexchilton/llama-3-1-8b-base` | Llama 需先 `copytree` 到 `/tmp`，并校验 4 个分片字节数 |

### 4.2 挂载布局陷阱

`configs` 的排序键用了一张 slug → `/kaggle/input/datasets/<owner>/<slug>` 的映射表，因为同一份数据可能挂在 `/kaggle/input/<slug>/` 或 `/kaggle/input/datasets/<owner>/<slug>/` 两种布局下。新增依赖时若忘了加映射，`model_dir()` 会取到错误目录或断言失败。

---

## 5. 执行流程与单元格对照

| 单元格 | 作用 | 关键点 |
|---|---|---|
| 1–2 | Markdown 版本说明与流水线概述 | 版本差异、成绩表都写在这里 |
| 3 | 路径探测、`FAST_COMMIT` 判定、占位提交 | 预览路径在此直接写全 `gpt-5.5` |
| 4 | GLM GGUF 分段文件字节数校验 | 19 段 glm53、6 段 flash，尺寸表硬编码 |
| 5–7 | 输入挂载完整性断言 | **提交时也执行**，是最早的失败点 |
| 8 | 主 setup | 装 bitsandbytes wheel、定位全部模型目录、构建 `open_pool.parquet` 与 `extra_matched.parquet`、解包并校验 ntl666-prefit、校验 GSQ 资产与 PB115 |
| 9 | 诊断审计 + GroupKFold 验证 | 仅提交路径；检查 ` — ` 空格、em dash 等排版分布 |
| 10–24 | `%%writefile` 生成 15 个模块 | `infer.py` 与 `comp_stack.py` 是主体 |
| 25 | 关闭 comp stack | `COMP_SEC = 0.0` |
| 26 | 读者集成主调用 | 6 个读者 + native + GSQ + group embed，落盘 `final-logits.npz` |
| 27 | 提交格式校验 + 清理临时文件 | 校验 id 集合、列名、唯一性 |
| 28 | V1 开关与代价常数 | `V1_DEADLINE_H=8.8`、`V1_COST`（实测每行秒数） |
| 29 | `%%writefile prefix_variant_stage.py` | V1 主逻辑（会被第 31 格覆盖为打包版本） |
| 30 | 双 GLM 条件投票的单元断言 | `conditional_glm_vote` 冒烟 |
| 31 | 解包 V1 base64 payload、校验 sha256、定位二进制、链接 GGUF 段、tokenize + GPU 冒烟 | **最脆弱的一格**，见第 7 节 |
| 32 | 运行 `v1_stage.py` 并融合进 logits | `--hybrid-alpha 0.50 --max-cover 0.60` |
| 33 | `%%writefile prefix_decisions.py` | `fable_return`、`sibling_agreement` |
| 34 | Apex Grandmaster V2 后处理 | 质量守恒 sibling 残差 + sibling odds + 排版不变量 |
| 35 | `FAST_COMMIT` 下的 TF-IDF + LinearSVC 冒烟 | 验证输出文件格式真的可用 |
| 36 | 提交审计 + `variant-proof.json` | 记录行数与 sha256，便于事后核对提交物 |
| 37 | 上游来源与致谢 | 完整谱系，改动前请先读 |

---

## 6. 关键参数

### 6.1 V1 双 GLM 似然融合

| 参数 | 值 | 含义 |
|---|---|---|
| `--max-cover` | 0.60 | 覆盖上限，本版唯一改动点（V12 为 0.40，V15 为 0.55） |
| `--hybrid-alpha` | 0.50 | GLM log-odds 在前 30% 行的混合占比 |
| 尾部爬升 | +0.10 @ 30%–40% | 之后维持 0.60 |
| `V1_DEADLINE_H` | 8.8 | V1 必须在开跑 8.8 小时内收尾 |
| `V1_ROBUST` | True | `--priority-order --shrink`：模型变慢时保住高优先级文本 |
| `V1_COST` | flash: 638.4 s 固定 + 0.01172 s/行；glm53: 1325.7 s + 0.019489 s/行 | 同硬件实测，用于估算队列长度 |

### 6.2 后处理

| 规则 | 参数 |
|---|---|
| sibling odds 注入权重 | 0.55，delta 截断 ±3 |
| 生效条件 | 家族内胜者一致 且 top1−top2 < 0.8 |
| 排版不变量 1 | 文中含 ` — `（空格 em dash）时，只允许 `claude-opus-4-6`、`claude-opus-5`、`glm-5.3`、`glm-5.3-flash` |
| 排版不变量 2 | 文中含弯引号 `’ ‘ “ ”` 时，排除 `claude-*` 与 `glm-*` |
| 排版不变量 3 | 文中含裸 em dash 时，排除 `gemini-*` |
| 保护位 | V1 判定为 GLM 的行、`fable_return` 命中的行不改写 |

### 6.3 读者集成

`MODELS` 里 6 个读者的权重与子参数（`w`、`keep`、`layers`、`max_len`、`twin`、`gauss`）写在单元格 26，改动前建议先只改一个读者的 `w` 做消融。`--sinkhorn 0.30 --sinkhorn_target_mix 0.35` 用于向目标类别配比做软校准；`--native_share 0.40`、`--gsq_share 0.0325` 控制两条辅助通路的参与比例。

---

## 7. 已知坑

1. **输入少挂一个就全盘失败**：单元格 5–7 会逐个断言 `/kaggle/input` 下的 slug。报错信息就是缺失的 slug，按提示补挂即可，不要注释掉断言。
2. **`FAST_COMMIT` 会掩盖真实错误**：预览时几乎不加载权重，能跑通不代表提交能跑通。改动后必须做一次 Commit 重跑。
3. **V1 payload 是 base64 内嵌的 tar.gz**，解包后校验 `v1_stage.py` 的 sha256；如果改了 `prefix_variant_stage.py`（单元格 29），单元格 31 会用打包版本覆盖它——改哪个位置要想清楚。
4. **`ntl-segrun` 二进制强绑定**：要求 sha256 = `a9e071e1…` 且同目录 `lib/libcublasLt.so.13` 存在，因为镜像自带的是 CUDA 12.8 工具链，V1 需要 CUDA 13 运行时。`V1_ENV` 通过 `LD_LIBRARY_PATH` 覆盖 RUNPATH，且只对 V1 子进程生效，不能全局改。
5. **GGUF 段数是硬编码的**：flash 6 段、glm53 19 段，数量不符直接 assert。换数据集版本会连带失败。
6. **Llama 需要复制到 `/tmp`**：`copytree` 前会校验 4 个分片字节数（4976698672、4999802720、4915916176、1168138808）。磁盘不足时这一步会失败。
7. **`ntl666-prefit` 是分片 zip**：按 `parts.json` 顺序拼接成 zip，再校验总字节数、条目数、路径安全性、`COMPLETE` 魔数和 `provenance.json`（`pool_rows=190588`、`dataset_version=13`）。任何一项不符都会抛异常，别绕过。
8. **时间回退是静默的**：覆盖率按剩余预算动态收缩，实际覆盖只有跑完看 `v1/report.json` 才知道。60% 是上限，不是保证。
9. **提交校验在单元格 36**：要求行数、id 顺序、标签集合完全匹配；`variant-proof.json` 记录了 sha256，可用于确认到底提交了哪个文件。
10. **清理逻辑在单元格 27**：会删掉 `open_pool.parquet`、`extra_matched.parquet`、`deberta_v3_large`。如果要复跑后半段，注意这些文件已经没了。

---

## 8. 后续待办

按优先级：

1. **提交一次 V16，拿到公榜分**。目前所有判断都建立在本地回放上，V15/V16 的真实收益未知。建议同时保留 V12 的提交历史，便于对比。
2. **确认 60% 覆盖率在隐藏集上的实际值**。看 V1 的 `report.json` 里 `status` 与覆盖行数，若明显低于 60%，说明时间预算估算偏乐观，应回到 55%。
3. **修掉回放的独立性缺陷**：reader 折号需要独立记录，预留提示词不应参与候选筛选。否则后续所有本地对比都不可信。
4. **长尾模型专项**。balanced accuracy 对每类等权，`kimi-k3`、`qwen3.8-max` 这类单模型家族没有同胞可借力，是当前最可能的失分点。
5. **评估 comp_stack 是否值得重启**。现在为 V1 让路关掉了，如果 V1 覆盖率的边际收益低于 comp stack，值得做一次 A/B。
6. **排版不变量可以再挖**。现有 3 条规则来自 Apex v44，训练集上还有哪些标点/空白特征与模型强相关，可以再系统性统计一轮。

---

## 9. 上游来源与致谢

本方案是公开方案的多层叠加，**改动前请先读 Notebook 最后一个 Markdown 单元格的完整谱系**。主干贡献者：

- **lightningv08**：读者流水线与 GLM54 条件投票
- **LumiBee**：PB115 特征、LR + LightGBM 概率混合、三段式 GLM 校准、Apex v44 sibling 残差与排版规则
- **RanJeet Gupta / zayd88903 / Areeb Ali / dennis6886**：Sibling Odds 决策、家族内修正、guarded Fable return
- **José Padilla（estopadilla）**：GLM-5.3 似然阶段与 PB115 分类器训练
- **prvsiyan**：prompt-shaped user turn
- **mathleteutd**：PB115 + Sibling Odds 的早期整合（V12 直接上游）
- **ozertuu / lbjyang / feiyu26 / alexchilton**：Apex 集成线
- **concyclics / Dhruv Tibarewal / Nuri Dudak / Nishant Dahal / Lucas Boesen / crtproduction**：读者权重、适配器与语料

基座模型版权归 Qwen 团队、Meta、Z.ai 等原发布方；`llama.cpp / ggml` 为 MIT 许可。

---

## 10. 术语表

| 术语 | 含义 |
|---|---|
| S10 | 第一段读者集成阶段的内部代号（6 个读者 + 辅助通路） |
| V1 | 第二段双 GLM 似然阶段（GLM-5.3-Flash + GLM-5.3） |
| PB115 | 115 维 token 对齐特征集，含单模型统计与两模型差分统计 |
| GLM54 / 条件投票 | 家族内「两个 GLM 谁更像」的投票机制 |
| sibling odds | 同家族模型之间按似然差做再分配，保持总概率不变 |
| 覆盖率（cover） | 被 GLM 似然复核过的测试行占比 |
| Apex V2 | 本版使用的最终后处理组合（残差 + sibling odds + 排版不变量） |
| prefit core | 预训练的 SVC / TF-IDF / distortion 三路读出头 |

---

## 11. 交接检查清单

- [ ] 能完整跑通一次 Commit（9 小时内）并产出合法 `submission.parquet`
- [ ] `variant-proof.json` 的行数与 sha256 与提交物一致
- [ ] 确认 `kernel-metadata.json` 的 27 + 10 + 9 个依赖全部可访问
- [ ] 读过 Notebook 第 37 格的来源说明，清楚哪些代码是继承的
- [ ] 清楚本地回放不是独立验证，不能据此断言公榜会涨
