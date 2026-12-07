# Name That LLM · W14 V16（GLM 复核覆盖 60%）

Kaggle 赛事 [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) 的一套完整推理方案：给定一段 40–250 词的英文段落，判断它由 18 个前沿大模型中的哪一个生成。本仓库是 **W14 V16** 版本的源码快照，包含 Notebook 原始文件、从中拆出的 Python 模块、赛题说明与项目交接文档。

- 公榜基线：**W14 V12 = 0.729**（已提交并验证）
- 本版 V16：把双 GLM 似然的复核覆盖上限从 55% 提到 **60%**，公榜成绩尚未验证
- 本地回放（2,699 条、150 个提示词）：V12 对 1,862 条 → V16 对 **1,869** 条

## 任务与方法

评测指标是 **balanced accuracy**：对 18 个模型分别算召回率再平均，因此每个模型权重相同，长尾模型不能放弃。

方案是「多读者集成 + 双 GLM 似然复核 + 家族内决策修正」三段式：

1. **读者集成（S10）**：6 个风格读者并行打分，包括 Qwen3-14B/8B 与 Llama-3.1-8B 的多折 LoRA、Qwen2.5-14B 的 in-style 适配器、DeBERTa-v3-large 编码器；再叠加 Qwen3-Embedding-8B 多深度专家（5 折）、GSQ3 蒸馏头与分组嵌入，输出 18 类 logits 并落盘 `final-logits.npz`。
2. **双 GLM 似然（V1）**：用 GLM-5.3-Flash 与 GLM-5.3 的 GGUF 分层分段，对排队靠前的文本算逐 token 似然，经 PB115 的 115 维 token 对齐特征喂给 LR + LightGBM 分类器，再以对率混合进 S10 的后验。混合比例分三段：前 30% 行为 0.50，30%–40% 爬升到 0.60，尾部维持 0.60；本版只把最大覆盖从 55% 提到 60%。
3. **决策修正与后处理**：家族内 sibling odds、Apex V2 的质量守恒 sibling 残差、以及排版不变量过滤（例如 ` — ` 带空格只允许出现在 `claude-opus-4-6`、`claude-opus-5`、`glm-5.3`、`glm-5.3-flash`；弯引号排除 `claude-*` 与 `glm-*`；em dash 排除 `gemini-*`）。

## 仓库结构

```
.
├── notebook/
│   └── name-that-llm-w14-v16-glm-coverage-60.ipynb   # Kaggle 原始 Notebook（权威版本）
├── modules/                                           # 从 Notebook %%writefile 单元格原样拆出的模块
│   ├── infer.py               # 读者集成主入口（6 个读者 + 多深度/native/GSQ 分支）
│   ├── comp_stack.py          # 旧版 stacking 集成（本版 COMP_SEC=0.0 已关闭）
│   ├── gauss.py               # 高斯/概率校准相关
│   ├── pipe.py                # 设备并行与批处理工具
│   ├── atlas_infer.py         # Apex/Atlas 头部推理
│   ├── native_q8.py           # Qwen3-Embedding-8B 多深度 native 通路
│   ├── ntl660_readout.py      # prefit core（svc4 / tfidf / distort）读出头
│   ├── gsq_*.py / delta_turing.py / qwen_groups.py / adapter.py
│   ├── prefix_variant_stage.py # V1 双 GLM 似然 + PB115 分类 + 混合
│   ├── prefix_decisions.py    # fable_return 等判决规则
│   └── pngy_residual.py       # 质量守恒 sibling 残差
├── kernel-metadata.json       # Kaggle 内核元数据（数据集/内核/模型依赖清单）
├── docs/
│   ├── COMPETITION.md         # 赛题说明（指标、数据、提交格式、时间线）
│   └── HANDOVER.md            # 项目交接文档（复现步骤、依赖、参数、坑、待办）
└── .gitignore
```

`modules/` 里的文件由 Notebook 的 `%%writefile` 单元格逐字导出，仅作阅读与审查用途；**真正跑起来的是 Notebook 本身**，两处若不一致以 Notebook 为准。

## 运行方式

在 Kaggle 上以 Code Competition 方式运行，不需要本地环境：

- 硬件：2× T4，**关闭联网**，GPU 运行上限 9 小时
- 数据：`/kaggle/input/competitions/name-that-llm/`（`train.csv` 2,699 条 / 150 提示词，`test.csv` 隐藏集约 4,000 条）
- 依赖：`kernel-metadata.json` 里挂载的 27 个数据集、10 个上游内核、9 个基座模型，全部为公开资源
- 输出：`/kaggle/working/submission.parquet`，两列 `id,model`，18 个合法标签之一

Notebook 有两条执行路径：交互预览时 `test.csv` 只有 1–3 行，走 `FAST_COMMIT` 捷径（做输入挂载断言、写占位提交、跑冒烟测试，不加载权重）；正式评分重跑时环境变量 `KAGGLE_IS_COMPETITION_RERUN` 存在，才执行完整推理。

详细的环境依赖、超参数、时间预算和踩坑记录见 [docs/HANDOVER.md](docs/HANDOVER.md)，赛题规则见 [docs/COMPETITION.md](docs/COMPETITION.md)。

## 本地验证（探索性）

| 回放集 | V12 · 40% | V15 · 55% | V16 · 60% |
|---|---:|---:|---:|
| 90 个开发提示词，1,619 条 | 1,115 | 1,118 | 1,119 |
| 60 个预留提示词，1,080 条 | 756 | 756 | 758 |
| 全部 150 个提示词，2,699 条 | 1,862 | 1,865 | **1,869** |

回放用的是三个读者的代理组合加完整分类器（55% 逻辑回归 + 45% 三种子 LightGBM）。reader 折号由已有预测反推、缺少独立训练记录，预留提示词也参与过多轮候选探索，因此这些数字只是本地证据，不等于独立验证，也不代表公榜预期。

## 使用须知

- 赛题仍在进行（提交截止 2027-01-13），本仓库默认私有。公开或分享前请先确认赛事分享规则与上游作者授权。
- 代码大量继承公开 Notebook，来源与致谢保留在 Notebook 最后一个 markdown 单元格及 `docs/HANDOVER.md`。
- 竞赛数据（`train.csv` / `test.csv`）不在仓库内，需从 Kaggle 赛事页面获取，遵循其 CC BY-SA 4.0 许可。
