# modules —— 从 Notebook 拆出的模块

这里的 17 个 `.py` 文件，是把 `notebook/name-that-llm-w14-v16-glm-coverage-60.ipynb` 中所有 `%%writefile` 单元格逐字导出后得到的副本，**只为方便阅读、检索和 code review**，不参与实际执行。

实际运行时，Notebook 会在 `/kaggle/working`（或 `/kaggle/temp/v1`）下重新写一遍这些文件再调用，所以两处若出现差异，**以 Notebook 为准**。

| 文件 | 行数 | 作用 |
|---|---:|---|
| `infer.py` | 643 | 读者集成主入口：加载 6 个读者（Qwen3-14B/8B、Llama-3.1-8B 多折 LoRA、Qwen2.5-14B、DeBERTa-v3-large），并调度 native（Qwen3-Embedding-8B 多深度）、GSQ3 蒸馏头、分组嵌入与 Sinkhorn 配比校准，输出 18 类 logits |
| `comp_stack.py` | 934 | 早期 stacking 集成（风格词法、词向量、LoRA 公开权重等多路融合）。本版 `COMP_SEC = 0.0` 已整体关闭，代码保留供回溯 |
| `gauss.py` | 129 | 18 类的高斯/概率校准与 mass-preserving 投影（含 WPCA、协方差收缩） |
| `pipe.py` | 104 | 设备间并行、分块与前向流水线工具（`pipelined`、`spans_devices`） |
| `atlas_infer.py` | 294 | Atlas / Apex 头部推理：从 safetensors 加载风格头，按温度集合做 readout |
| `native_q8.py` | 285 | Qwen3-Embedding-8B 多深度 native 通路：按 3/6/9/12/18/24/30/36 层抽特征 |
| `ntl660_readout.py` | 140 | prefit core 读出头：SVC4、TF-IDF、distortion 三路投票 |
| `gsq_infer_model.py` | 182 | GSQ3 蒸馏头的模型定义（Qwen3.5 结构改造） |
| `gsq_infer_layers.py` | 74 | GSQ 权重解包 Triton kernel |
| `gsq_infer.py` | 152 | GSQ 推理入口（读 parquet、写 logits） |
| `gsq_stage.py` | 86 | GSQ 资产准备与子进程调度、超时控制 |
| `delta_turing.py` | 81 | Triangular chunk gated delta rule 的自定义实现（GSQ 结构依赖） |
| `adapter.py` | 40 | LoRA/adapter 权重加载与完整性校验 |
| `qwen_groups.py` | 90 | 分组嵌入：用 Qwen3-Embedding 做同族样本聚类 |
| `prefix_variant_stage.py` | 386 | **V1 主逻辑**：双 GLM 似然 → PB115 特征 → LR + LightGBM → 混合校准（`--hybrid-alpha`、`--max-cover`） |
| `prefix_decisions.py` | 18 | V1 相关的判决规则：`fable_return`、`sibling_agreement` |
| `pngy_residual.py` | 78 | 质量守恒的 sibling log-ratio 残差修正，作用在融合后的 logits 上 |

> 注意：`prefix_variant_stage.py` 在本仓库中是 Notebook 单元格 29 的版本；运行时单元格 31 会用内嵌 base64 payload 里的同名文件覆盖它（并校验 sha256）。要改 V1 逻辑，改的是单元格 29 与 payload 之间的对应关系，详见 `docs/HANDOVER.md` 第 7 节。
