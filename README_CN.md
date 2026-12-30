# world-lit-nanochat（文豪活字工坊）

**一个从零预训练的 110M 中文文学风格小模型 · Chinese Literary Style Model（研究用途开放权重 / Open Weights）**

[English Documentation](./README.md) · [GitHub 代码仓库](https://github.com/l123z456k789-png/world-lit-nanochat) · [Hugging Face 权重仓库](https://huggingface.co/baibai007/world-lit-nanochat) · [权重非商用许可](./LICENSE-WEIGHTS) · [代码 MIT 许可](./LICENSE)

---

## 项目亮点

- **从零预训练 `mid_01b` 架构**：`110.10M` 总参数 / `84.93M` 纯 Transformer 主干（`L12-H12-D768`，`vocab_size=16,384` 中文 BPE，含 48 个结构化控制标签 `<|流派|><|作家|><|体裁|>`）。关闭 `value_embeds` 查表层省下 **`75.50M`** 参数，单张 **RTX 5060 8GB** 约 **3.3 小时** 跑完 **3.0 epoch**（`255,590,400` tokens）。
- **100% 纯离线本地工坊（「文豪活字工坊」`app/`）**：基于 Python 标准库 `ThreadingHTTPServer + SSE`，零第三方 Web 框架、零 CDN、零外网请求。顶部内置纯前端 **`中文 / EN`** 一键语言切换、浏览器原生「右键原地翻译」精准适配（英文界面仅原地翻译中文正文不误伤 UI）以及每张卡片纯离线 **`✨ 复制润色/译文Prompt`**（`✨ Copy for AI`）按钮，断网环境 100% 可用。
  - **自由续写（`单人执笔`）**：支持 10 大流派 × 30 位作家（+ `<|群星|>`）× 3 种体裁（叙事/对白/描写），可解锁**跨界混搭**。
  - **同题大乱斗（`Style Arena`）**：同一引子多位文豪同台飙戏。
  - **进化时光机（`Evolution Time Machine`）**：一键回放 `0% → 25% → 50% → 75% → 100%` 五阶段蜕变。
  - **文风鸡尾酒（`Style Mixer`）**：2–5 位文豪实时 N-Way Logit 概率融合，鼠标悬停可透视**逐字归属占比与 Top-5 候选词**。
- **双后训练路线 + 原生 `.safetensors` 推理**：内置 DPO v2 反刷屏对齐（`dpo_v2_best`）与短篇完结版 SFT（`closer_best`），推理引擎原生支持纯 BF16 `.safetensors`，同时向下兼容旧 `.pt` 权重。

---

## 权重下载（Open Weights · 7 份纯 BF16 `.safetensors`）

代码仓库**不包含**任何模型权重、原始书籍或训练语料。7 份权重托管在 Hugging Face：

| 平台 | 地址 |
|---|---|
| **Hugging Face** | [https://huggingface.co/baibai007/world-lit-nanochat](https://huggingface.co/baibai007/world-lit-nanochat) |

| 文件 | 定位与推荐用法 | Step | `val_bpb` | 体积 (BF16) |
|---|---|---:|---:|---:|
| `dpo_v2_best.safetensors` | **默认推荐（自由续写 / 鸡尾酒 / 跨界）** | 7,849 | `1.3676` | 210.01 MB |
| `closer_best.safetensors` | **短篇完结版**（自然收束，推荐 `320 tok`） | 8,241 | `1.4597` | 210.01 MB |
| `milestones/milestone_00pct.safetensors` | 进化时光机 · 0% 随机初始化 | 1 | `N/A` | 210.01 MB |
| `milestones/milestone_25pct.safetensors` | 进化时光机 · 25% 词汇与招式涌现 | 1,950 | `1.5372` | 210.01 MB |
| `milestones/milestone_50pct.safetensors` | 进化时光机 · 50% 文风分化成型 | 3,900 | `1.4301` | 210.01 MB |
| `milestones/milestone_75pct.safetensors` | 进化时光机 · 75% 句式与人物稳定 | 5,850 | `1.3855` | 210.01 MB |
| `milestones/milestone_100pct.safetensors` | 进化时光机 · 100% 预训练完成体（与 `best_val.pt` 比特一致） | 7,800 | `1.3675` | 210.01 MB |

> 5 份里程碑从 FP32（各 `420.03 MB`）转为纯 BF16 `.safetensors`（各 `210.01 MB`），总上传体积从 `2,520.21 MB` 降至 `1,470.07 MB`（瘦身 **1.03 GB**）；经实机加载校验，在探针集上贪婪输出与原 `.pt` 权重一致（greedy outputs matched on our probe set）。

---

## 快速上手（纯离线启动）

```bash
git clone https://github.com/l123z456k789-png/world-lit-nanochat.git
cd world-lit-nanochat
python -m venv .venv
# 激活虚拟环境后：
pip install -r requirements.txt

# 一键下载 7 份纯 BF16 .safetensors 权重到 ./model_hub
# （若环境仍是旧版 huggingface_hub，可使用等效命令：huggingface-cli download baibai007/world-lit-nanochat --local-dir model_hub）
hf download baibai007/world-lit-nanochat --local-dir model_hub

# 启动文豪活字工坊并加载 ./model_hub：
python app/server.py --ckpt-dir model_hub --open-browser
```

Windows 用户也可直接双击 `3_离线开玩_文豪工坊.bat`（自动查找本地 `.venv\Scripts\python.exe`，也可通过 `set PYTHON_EXE=路径` 覆盖）。

### 玩法小贴士

- **自由续写 vs 短篇完结**：日常长续写或混音请用 **`dpo_v2_best.safetensors`**（默认 `180 tok`）；想体验一口气讲完并自然 `<|eos|>` 收束的微小说，切换 **`closer_best.safetensors`** 并把长度拉到 **`320 tok`**。
- **文风鸡尾酒推荐配方**：
  - *武侠硬科幻*：金庸 50% + 刘慈欣 50%
  - *冷峻怪谈*：古龙 45% + 洛夫克拉夫特 55%
  - *京沪荒诞*：张爱玲 40% + 王小波 35% + 卡夫卡 25%
- **自备语料训练说明**：本仓库不包含任何受版权保护书籍或语料。如需自行复现训练，请准备用户自备的合法合规纯文本/EPUB 语料目录后再运行清洗与分词脚本。

---

## 实测指标与严格口径

### 1. 数据清洗与防泄漏切分

- **切分口径**：先按书/章节边界 **`98% / 2%`** 切分训练集与验证集，**仅对训练集**做单作家封顶与小体量作家温和上采样，并用 **SHA-256 强制断言 `train ∩ val == 0`**。
- **坦诚说明**：验证集与训练集属于同作家/同书库不同章节切分，因此 `val_bpb` 反映的是同分布文学建模能力。
- **规模统计**（来自真实清洗报告）：清洗后 `117,230` 块（`107,196,535` 汉字）；平衡后训练集 `112,687` 块（`85,186,645` tokens，`1.4552` 字/tok），验证集 `1,914` 块（`1,462,185` tokens，`1.4535` 字/tok）。

### 2. DPO v2 反复读对比评测

评测集：[`eval/probes.json`](./eval/probes.json)（**14 条固定探针**，`seed=42`，`max_new_tokens=160`，`T=0.78`）：

| 采样设置 | 权重 | 4-gram 重复率 ↓ | 单实词最高频次均值 ↓ | Distinct-3 ↑ | Distinct-4 ↑ | `val_bpb` |
|---|---|---:|---:|---:|---:|---:|
| 裸采样 (`rep=1.00, freq=0.00, ngram=0`) | `best_val` | 30.26% | 18.64 | 0.6475 | 0.6974 | 1.3675 |
| 裸采样 (`rep=1.00, freq=0.00, ngram=0`) | `dpo_best` | 24.55% | 12.71 | 0.6954 | 0.7545 | 1.3676 |
| 裸采样 (`rep=1.00, freq=0.00, ngram=0`) | **`dpo_v2_best`** | **22.67%** | 13.64 | **0.7105** | **0.7733** | 1.3676 |
| 传统防复读 (`rep=1.24, freq=0.00, ngram=4`) | `best_val` | 1.04% | 4.00 | 0.9672 | 0.9896 | 1.3675 |
| 传统防复读 (`rep=1.24, freq=0.00, ngram=4`) | **`dpo_v2_best`** | **0.46%** | **3.21** | **0.9847** | **0.9954** | 1.3676 |
| 工坊默认 (`rep=1.24, freq=0.30, ngram=4`) | `best_val` | 0.31% | 3.21 | 0.9828 | 0.9969 | 1.3675 |
| 工坊默认 (`rep=1.24, freq=0.30, ngram=4`) | **`dpo_v2_best`** | **0.20%** | **2.86** | **0.9898** | **0.9980** | 1.3676 |

### 3. 短篇完结版对比评测

评测集：[`eval/probes.json`](./eval/probes.json)（**14 条固定探针**，`max_new_tokens=320, rep=1.24, freq=0.30, ngram=4, T=0.78, top_k=40, top_p=0.90, seed=42, stop_on_eos=True`）：

| 指标 | `dpo_v2_best` | `closer_best` |
|---|---:|---:|
| 自然 `<\|eos\|>` 完结率 ↑ | 3 / 14 (`21.4%`) | **8 / 14 (`57.1%`)** |
| 规范句末标点闭合率 ↑ | 3 / 14 (`21.4%`) | **8 / 14 (`57.1%`)** |
| 平均生成长度（最短~最长） | 285.5 (105~320) | 221.8 (48~320) |
| 底座 `main_val_bpb` | **1.3676** | 1.4597 |

---

## 双许可拆分与免责声明

本项目严格拆分**源码**与**模型权重**许可：

- **源代码、评测脚本、离线网页与文档**：沿用上游 `karpathy/nanochat` 的 [MIT License](./LICENSE)——MIT **仅覆盖代码与文档**（详见 [`NOTICE`](./NOTICE)）。
- **模型权重与里程碑快照（Open Weights）**：**不适用 MIT**，适用独立的 [研究用途非商用开放权重许可](./LICENSE-WEIGHTS)（`LICENSE-WEIGHTS`）。

> 模型权重仅限学术研究与技术演示，严禁商用（不是我小气，是我怕被起诉）。
>
> Model weights are released as Open Weights for academic research and technical demonstration only — strictly non-commercial (not because I'm stingy; I just really don't want to get sued).

> **在世作家免责声明**：模型生成的全部内容均为统计语言模型对文本风格特征的模拟，不代表任何在世作家本人立场、观点或作品（All generated outputs are purely statistical stylistic simulations and do not represent the views, voice, or works of any living author）。
