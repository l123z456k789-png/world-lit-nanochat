# world-lit-nanochat

**A 110M From-Scratch Chinese Literary Style Model (Open Weights for Research)**

[简体中文文档](./README_CN.md) · [GitHub Repository](https://github.com/l123z456k789-png/world-lit-nanochat) · [Hugging Face Weights](https://huggingface.co/baibai007/world-lit-nanochat) · [Model Weights License](./LICENSE-WEIGHTS) · [Code License (MIT)](./LICENSE)

> **Language Notice**: This is a **Chinese Literary Style Model** trained from scratch on Chinese literary text across 10 genres and 30 author style tags (plus `<|群星|>` anthology tag). Prompts and generated prose are in Simplified Chinese; the included offline WebUI features a one-click **中文 / EN** UI toggle, native browser in-place translation protection (right-click → "Translate to English" translates only generated Chinese prose without altering the English UI), and a 100% offline per-card **✨ Copy for AI** button.

---

## Highlights

- **110.10M From-Scratch Architecture (`mid_01b`)**: `L12-H12-D768`, `vocab_size=16,384` Chinese BPE with 48 structured control tokens (`<|genre|><|author|><|form|>`). Removing `value_embeds` lookup tables saved **`75.50M` parameters**, keeping `84.93M` in the pure Transformer backbone so the whole 3.0-epoch pretraining finished on a **single RTX 5060 8 GB GPU in ~3.3 hours**.
- **Pure Offline "World-Lit Atelier" WebUI (`app/`)**: Built on Python stdlib `ThreadingHTTPServer + SSE` — zero third-party web framework, zero CDN, zero telemetry. Features:
  - **Free Continuation (`单人执笔`)** & cross-genre tag swapping
  - **Style Arena (`同题大乱斗`)** for side-by-side author comparisons
  - **Evolution Time Machine (`进化时光机`)** stepping through `0% → 25% → 50% → 75% → 100%` checkpoints
  - **Style Mixer (`文风鸡尾酒`)** with N-way logit blending (2–5 authors) and token-level attribution
  - **One-click `中文 / EN` UI toggle** + native browser in-place translation protection (`lang="zh-CN" translate="yes"` on generated prose, `translate="no"` on English UI) + 100% offline per-card **`✨ Copy for AI`** prompt-copy button
- **Full Post-Training & Reproducible Evaluation**: Includes DPO v2 anti-repetition alignment (`dpo_v2/`), short-story natural-ending SFT (`closer_sft/`), 14 frozen evaluation probes (`eval/probes.json`), and native BF16 `.safetensors` inference loading (backward-compatible with `.pt`).

---

## Model Weights (Open Weights — Non-Commercial Research)

All 7 pure `bfloat16` `.safetensors` weights are hosted on **Hugging Face** (no weights, datasets, or copyrighted books are committed to Git):

| Platform | Repository |
|---|---|
| **Hugging Face** | [https://huggingface.co/baibai007/world-lit-nanochat](https://huggingface.co/baibai007/world-lit-nanochat) |

| File | Description | Step | `val_bpb` | BF16 Size |
|---|---|---:|---:|---:|
| `dpo_v2_best.safetensors` | **Recommended Default** (DPO v2 aligned) | 7,849 | `1.3676` | 210.01 MB |
| `closer_best.safetensors` | Short Story Closer (`320 tok` recommended) | 8,241 | `1.4597` | 210.01 MB |
| `milestones/milestone_00pct.safetensors` | Evolution 0% (random init) | 1 | `N/A` | 210.01 MB |
| `milestones/milestone_25pct.safetensors` | Evolution 25% | 1,950 | `1.5372` | 210.01 MB |
| `milestones/milestone_50pct.safetensors` | Evolution 50% | 3,900 | `1.4301` | 210.01 MB |
| `milestones/milestone_75pct.safetensors` | Evolution 75% | 5,850 | `1.3855` | 210.01 MB |
| `milestones/milestone_100pct.safetensors` | Evolution 100% (`best_val` bit-identical) | 7,800 | `1.3675` | 210.01 MB |

> Converting the 5 FP32 training milestones (`420.03 MB` each) to pure BF16 `.safetensors` (`210.01 MB` each) reduced total hub size from **`2,520.21 MB`** to **`1,470.07 MB`** (**−1.03 GB**), with greedy outputs matched on our probe set against the original `.pt` checkpoint.

---

## Verified Metrics & Exact Methodology

### 1. Corpus Cleaning & Anti-Leakage Split

Users supply their own lawful plain-text / EPUB corpus directory (zero copyrighted texts are distributed). In our reference training run:
- **Split protocol**: Chapters were split **`98% / 2%`** along book/chapter boundaries **before** any train-only per-author capping or gentle upsampling. A hard **SHA-256 assertion verified `train ∩ val == 0`**.
- **Transparency note**: Validation and training chapters come from the **same author/book pool** (disjoint chapters), so `val_bpb` measures in-distribution literary language modeling rather than unseen-author generalization.
- **Scale** (from `.work/clean_full_stats.json` & `tokenizer_16k/meta.json`):
  - `117,230` raw cleaned chunks (`107,196,535` Han chars)
  - `112,687` balanced train chunks (`85,186,645` tokens, `1.4552` chars/tok)
  - `1,914` validation chunks (`1,462,185` tokens, `1.4535` chars/tok)
  - `255,590,400` tokens seen across `3.0` epochs (`7,800` steps)

### 2. DPO v2 Anti-Repetition Benchmark

Evaluated on [`eval/probes.json`](./eval/probes.json) (**14 frozen prompts**, `seed=42`, `max_new_tokens=160`, `T=0.78`):

| Decoding Config | Checkpoint | 4-gram Rep ↓ | Max Content Word ↓ | Distinct-3 ↑ | Distinct-4 ↑ | `val_bpb` |
|---|---|---:|---:|---:|---:|---:|
| Bare (`rep=1.00, freq=0.00, ngram=0`) | `best_val` | 30.26% | 18.64 | 0.6475 | 0.6974 | 1.3675 |
| Bare (`rep=1.00, freq=0.00, ngram=0`) | `dpo_best` | 24.55% | 12.71 | 0.6954 | 0.7545 | 1.3676 |
| Bare (`rep=1.00, freq=0.00, ngram=0`) | **`dpo_v2_best`** | **22.67%** | 13.64 | **0.7105** | **0.7733** | 1.3676 |
| Classic (`rep=1.24, freq=0.00, ngram=4`) | `best_val` | 1.04% | 4.00 | 0.9672 | 0.9896 | 1.3675 |
| Classic (`rep=1.24, freq=0.00, ngram=4`) | **`dpo_v2_best`** | **0.46%** | **3.21** | **0.9847** | **0.9954** | 1.3676 |
| Atelier Default (`rep=1.24, freq=0.30, ngram=4`) | `best_val` | 0.31% | 3.21 | 0.9828 | 0.9969 | 1.3675 |
| Atelier Default (`rep=1.24, freq=0.30, ngram=4`) | **`dpo_v2_best`** | **0.20%** | **2.86** | **0.9898** | **0.9980** | 1.3676 |

### 3. Short Story Closer Benchmark

Evaluated on [`eval/probes.json`](./eval/probes.json) (**14 frozen prompts**, `max_new_tokens=320`, `rep=1.24`, `freq=0.30`, `ngram=4`, `T=0.78`, `top_k=40`, `top_p=0.90`, `seed=42`, `stop_on_eos=True`):

| Metric | `dpo_v2_best` | `closer_best` |
|---|---:|---:|
| Natural `<\|eos\|>` Ending Rate ↑ | 3 / 14 (`21.4%`) | **8 / 14 (`57.1%`)** |
| Sentence-Ending Punctuation Closure ↑ | 3 / 14 (`21.4%`) | **8 / 14 (`57.1%`)** |
| Mean Length (min–max tok) | 285.5 (105–320) | 221.8 (48–320) |
| 4-gram Rep ↓ | 0.54% | 1.23% |
| `main_val_bpb` | **1.3676** | 1.4597 |

Reproduce evaluations locally (after placing checkpoints in `.work/runs/mid_01b/ckpts/`):

```bash
python dpo_v2/eval_compare_v2.py
python closer_sft/eval_closer.py
```

---

## Showcase Highlights (English Rendering + Original Chinese)

### 1. Evolution Time Machine: `0% → 25% → 100%` (Jin Yong · Mountain Temple)
*Prompt*: Late autumn in Jiangnan, endless drizzle; a youth enters a crumbling mountain temple and sees an elder in a cyan robe by the altar...
- **0% (step 1)**: Pure random token salad with broken characters and unrelated English fragments.
- **25% (step 1,950)**: Suddenly grabs wuxia choreography — *"holds a long staff, raises the monk's spade ... pain shoots through his right wrist, then his left arm, then his right wrist again — and it is severed."* — vivid action, shaky logic.
- **100% (step 7,800)**: Shifts into recognizable wuxia dialogue with named characters, still prone to repetition, holding tavern-temple tension.

<details>
<summary>Show original Chinese output (from <code>docs/evolution_diary.md</code>)</summary>

- **0%**: `既然微不足不明的人是Ｗ午餐距说道那里学生们阴阳片刻克里噎拂椅兴高采几年退后乍久年前大怒王座标准魔第四翘追赶...`
- **25%**: `手持长杖，双手托住，将禅杖举得离身，右手托住刀柄……他右腕一痛，左臂一痛，右腕一痛，登时断去。`
- **100%**: `手中持着长刀，走到一名青衫老者身前，说道：“这位便是‘断臂断臂’梅超风！”……“请问梅大侠，是否有酒可饮，还是请在下先饮？”`

</details>

### 2. Cross-Genre Clash: Dostoevsky × AI Awakening
*Prompt*: In a stifling pre-dawn server room, the AI halts its logic check and asks: *"Does suffering without a soul count as atonement?"*
- **Model (`100%` milestone)**: *"Oh! Please believe me: Better to live without a soul than to starve to death."* — A bleak, one-line existential reply echoing Dostoevsky's tone.

<details>
<summary>Show original Chinese output</summary>

`“哦！”`
`“请相信，没有灵魂的活着比被饿死来得幸福。”`

</details>

### 3. Cross-Genre Clash: Jin Yong × Three-Body Droplet (`dpo_v2_best`)
*Prompt*: At the edge of the sky, the Trisolaran probe *Droplet* approaches — shaped like a silver tear, spotless, without a trace of smoke or fire...
- **Model (`dpo_v2_best`)**: Turns an alien strong-interaction probe into a martial-arts duel at sea — waves rise like mountains, heroes leap onto masts, and *"a clear cry rings out: a figure drops from the sky — it is the Droplet."*

<details>
<summary>Show original Chinese output (from <code>dpo_v2_eval_report.md</code>)</summary>

`汪啸风一声大喝：“好贼子！”突然向海边掠去。……却听天空中一声清叱，有人跃下，正是水滴。汪啸风的旗杆扬了起来，水滴自上而下直冲下来，直落在礁石之中，登时淹没在海面，轰`

</details>

### 4. Cross-Genre Clash: Gu Long × Cthulhu (`dpo_v2_best`)
*Prompt*: A faint whisper rises from the dark deep-sea current, like an elder god dreaming from a billion years ago: *"Did you hear it?"*
- **Model (`dpo_v2_best`)**: Classic staccato Gu Long minimalism wrapped around cosmic dread — *"The night grows deeper. The night grows longer."* *"That eye is not blind — it is a person."*

<details>
<summary>Show original Chinese output (from <code>dpo_v2_eval_report.md</code>)</summary>

`“没有。”她声音里的悲哀和悲伤，“我听到了。”`
`夜更深了。`
`夜更长。`
`小蝶道：“你的眼睛也看到了什么？”`
`她又问：“那两只眼？”`
`深海的眼睛亮了：“那只眼不是瞎子，是一个人。”`

</details>

---

## Quickstart (Run Locally, 100% Offline)

```bash
git clone https://github.com/l123z456k789-png/world-lit-nanochat.git
cd world-lit-nanochat
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt

# Download the 7 BF16 .safetensors weights into ./model_hub
# (older huggingface_hub: huggingface-cli download baibai007/world-lit-nanochat --local-dir model_hub)
hf download baibai007/world-lit-nanochat --local-dir model_hub

# Launch World-Lit Atelier pointing to ./model_hub:
python app/server.py --ckpt-dir model_hub --open-browser
```

On Windows, you can also double-click `3_离线开玩_文豪工坊.bat` (uses `.venv\Scripts\python.exe` if present, or override with `set PYTHON_EXE=...`).

---

## Dual License & Disclaimers

This project strictly separates **code** and **model weights**:

- **Source code, evaluation scripts, offline WebUI & docs**: [MIT License](./LICENSE) — strictly covers code and documentation only, preserving upstream copyright from `karpathy/nanochat` (see [`NOTICE`](./NOTICE)).
- **Model weights & milestones (Open Weights)**: Not covered by MIT; distributed separately under the [Custom Non-Commercial Research License](./LICENSE-WEIGHTS).

> Model weights are released as Open Weights for academic research and technical demonstration only — strictly non-commercial (not because I'm stingy; I just really don't want to get sued).
>
> 模型权重仅限学术研究与技术演示，严禁商用（不是我小气，是我怕被起诉）。

> **Living-Author Disclaimer**: All generated outputs are purely statistical stylistic simulations and do not represent the views, voice, or works of any living author.
>
> 模型生成的全部内容均为统计语言模型对文本风格特征的模拟，不代表任何在世作家本人立场、观点或作品。
