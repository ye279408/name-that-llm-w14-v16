# 赛题说明 · Name That LLM

> 本文是 Kaggle 赛事页面的中文整理，便于离线查阅。规则以官方页面为准：
> <https://www.kaggle.com/competitions/name-that-llm>
> 整理时间：2026-12-07

## 一句话任务

给定一段 40–250 词的英文段落，判断它由 18 个前沿语言模型中的哪一个生成（authorship attribution，作者归属）。

## 概述

18 个大模型来自 6 家实验室，生成内容涵盖代码讲解与创意写作。随着合成文本充斥网络与训练集，判断「这段话到底出自哪个模型」成为审计训练数据、检测基准污染的关键能力。

难点在于：常规 AI 检测器只区分「人写 / 机写」，而要指认具体来源模型，在提示词未见过、段落长度随机变化、无法依赖词数或主题关键词的情况下非常困难。不过每家实验室的训练数据与后训练策略都会在词汇、措辞、标点习惯上留下指纹。

赛事由 Kaggle 主办，训练集 2,699 条、覆盖 150 个提示词，隐藏测试集约 4,000 条段落，主题包括哲学、物理、数学、生物、计算机科学与创意散文。

## 时间线（UTC）

| 日期 | 事件 |
|---|---|
| 2026-10-14 | 开赛 |
| 2027-01-06 | 报名截止（须在此之前接受规则）/ 组队合并截止 |
| 2027-01-13 | 最终提交截止 |

## 评价指标：Balanced Accuracy

对 18 个候选模型分别计算该类别的召回率（该模型段落中预测正确的比例），再取平均：

```
Balanced Accuracy = (1/K) * Σ_k  |{ i : y_i = k 且 ŷ_i = k }| / |{ i : y_i = k }|
```

其中 K = 18，y_i 为真实作者，ŷ_i 为预测。各类别样本数不相等，且公榜/私榜的模型配比不同，balanced accuracy 让每个模型权重相同——这意味着长尾模型不能放弃。

## 18 个合法标签

| 厂商 | 模型名 |
|---|---|
| OpenAI | `gpt-5.5` |
| OpenAI | `gpt-5.6-luna` |
| OpenAI | `gpt-5.6-sol` |
| OpenAI | `gpt-5.6-terra` |
| OpenAI | `gpt-6-astra` |
| Google | `gemini-3.1-pro-preview` |
| Google | `gemini-3.6-flash` |
| Google | `gemini-3.7-flash` |
| Google | `gemini-3.8-flash` |
| Anthropic | `claude-fable-5` |
| Anthropic | `claude-opus-4-6` |
| Anthropic | `claude-opus-4-8` |
| Anthropic | `claude-opus-5` |
| Anthropic | `claude-sonnet-5` |
| Qwen | `qwen3.8-max` |
| ZAI | `glm-5.3` |
| ZAI | `glm-5.3-flash` |
| Moonshot AI | `kimi-k3` |

## 数据

数据集为 18 个模型对多主题提示词的真实补全，仅做了轻度格式清理（例如去掉包住整段文本的 `**加粗**`）。

`train.csv`（2,699 条 / 150 个提示词）

| 列 | 类型 | 说明 |
|---|---|---|
| `id` | str | 段落唯一匿名标识 |
| `prompt_id` | str | 所答提示词的匿名标识 |
| `text` | str | 生成的英文段落 |
| `model` | str | 真实模型名（18 个之一） |

`test.csv`

| 列 | 类型 | 说明 |
|---|---|---|
| `id` | str | 段落唯一匿名标识 |
| `text` | str | 待分类的无标注段落 |

交互会话时 `test.csv` 只有 3 行示例，保证代码能端到端跑通；提交评分时会替换为完整隐藏测试集（约 4,000 条），且测试段落的提示词不出现在 `train.csv` 中。

`sample_submission.parquet`：两列 `id`、`model`，给出正确格式示例。

许可：CC BY-SA 4.0。

## 提交格式

Code Competition：Notebook 从 `/kaggle/input/competitions/name-that-llm/test.csv` 读取测试集，向工作目录写出 `submission.parquet`。

```
id,model
a1b2c3d4e5f6,gpt-6-astra
b2c3d4e5f6a7,claude-opus-5
c3d4e5f6a7b8,gemini-3.8-flash
```

最小示例：

```python
import pandas as pd

test = pd.read_csv('/kaggle/input/competitions/name-that-llm/test.csv')
submission = pd.DataFrame({'id': test['id'], 'model': predictions})
submission.to_parquet('submission.parquet', index=False)
```

判废条件：缺少 `id` 或 `model` 列、含空值、`id` 重复、出现 18 个标签之外的值。

## 代码竞赛硬性要求

| 项 | 限制 |
|---|---|
| CPU / GPU Notebook 运行时长 | ≤ 9 小时 |
| 联网 | 禁用 |
| 外部数据 | 允许自由且公开可获取的数据，含预训练模型 |
| 提交文件名 | 必须为 `submission.parquet` |

## 奖金

共 50,000 美元，1–10 名各 5,000 美元。

## 参赛规模（整理时）

18,001 名参赛者 / 8,112 名参与者 / 7,354 支队伍 / 110,693 次提交。

## 引用

```
Yao Yan, Martyna Plomecka, and Ashley Oldacre.
Name That LLM. https://www.kaggle.com/competitions/name-that-llm, 2026. Kaggle.
```
