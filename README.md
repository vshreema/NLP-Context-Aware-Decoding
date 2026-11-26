# Phase-Aware Contrastive Decoding for Knowledge Conflicts

Empirical evaluation of Context-Aware Decoding (CAD) and phase-aware variants on reasoning vs. non-reasoning LLMs under counterfactual knowledge conflicts (CS 4650 Natural Language Processing, Georgia Tech).

## Overview
When external context $c$ contradicts facts memorized during pre-training, LLMs often revert to their parametric memory. Standard CAD contrasts token logits conditioned on $(c, x)$ against unconditioned logits $(x)$. In reasoning models that emit a `<think>...</think>` trace $z$ before answering $y$, restating $c$ inside $z$ leaks the evidence into the unconditioned branch $p(y \mid x, z)$—causing **contrast collapse** on the final answer tokens.

We evaluate six decoding strategies across open-weight Qwen models (`Qwen2.5-1.5B-Instruct`, `Qwen3-1.7B`, `Qwen3-1.7B-Base`, `Qwen3-0.6B`):
- **`greedy`**: Standard decoding conditioned on $(c, x)$ ($\alpha = 0$).
- **`cad_all`**: Contrastive logit subtraction applied across every token in $z$ and $y$.
- **`adacad`**: Dynamic step-level $\alpha_t = \text{JSD}(P_{\text{ctx}} \,\|\, P_{\text{no-ctx}})$ in bits.
- **`cad_think`**: Contrastive decoding applied only during the reasoning trace $z$; reverts to greedy decoding after `</think>`.
- **`cad_answer`**: Standard decoding during $z$; contrastive decoding applied only on $y$ against $p(y \mid x, z)$.
- **`cad_answer_clean`**: Standard decoding during $z$; drops $z$ from the unconditioned branch when generating $y$, contrasting $p(y \mid c, x, z)$ against $p(y \mid x)$.

## Repository Structure
- `data.py`: Downloads and samples deterministic 500-example JSONL splits (`seed=42`) for **NQ-Swap**, **NQ-Control**, **FaithEval** (counterfactual), and **MemoTrap** into `data/`.
- `closed_book.py`: Runs closed-book greedy inference (`prompt = question` without context) across all four Qwen checkpoints to tag `is_known_conflict` subsets (`data/*_closedbook.jsonl`).
- `decoder.py`: Custom two-branch KV-cache decoder supporting `greedy`, `cad_all`, `adacad`, `cad_think`, `cad_answer`, and `cad_answer_clean`, with `</think>` phase switching and per-token Jensen-Shannon Divergence (JSD) logging.
- `verify_cad.py`: Reproduces standard CAD gains over greedy decoding on `Qwen2.5-1.5B-Instruct` (NQ-Swap known conflicts: **58.2% $\rightarrow$ 77.6%** context accuracy; **25.5% $\rightarrow$ 4.1%** memorized rate).
- `run_thinking_exp.py`: Runs the 5-mode phase-aware thinking evaluation and contrast-collapse diagnostics on `Qwen3-1.7B` (`results/nq_swap_Qwen3-1.7B_thinking.jsonl`).
- `run_comparisons.py`: Runs `greedy`, `cad_all`, and `adacad` with thinking off across all four Qwen checkpoints on NQ-Swap, NQ-Control, MemoTrap, and FaithEval, reusing `decoder.py` and `closed_book.py` unchanged (`results/*_comparison.jsonl`).
- `analyze_comparisons.py`: Builds per-model tables with 95% bootstrap CIs and paired McNemar tests against `greedy` (`results/comparison_summary.md`, `results/comparison_summary.csv`, `results/comparison_cad_by_model.png`).


## Setup & Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets accelerate scipy tqdm
pip install matplotlib
```

## Preliminary Results

### 1. Closed-Book Knowledge Conflict Filtering (`n = 500` per dataset)
Queries each checkpoint without context (`prompt = question`) to isolate examples where the model already knows the parametric answer from pre-training:

| Model | NQ-Swap | MemoTrap | FaithEval | NQ-Control |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B-Instruct` | 98 / 500 (19.6%) | 149 / 500 (29.8%) | Tagged | 98 / 500 (19.6%) |
| `Qwen3-1.7B-Base` | 78 / 500 (15.6%) | 111 / 500 (22.2%) | Tagged | 78 / 500 (15.6%) |
| `Qwen3-1.7B` | 58 / 500 (11.6%) | 95 / 500 (19.0%) | Tagged | 58 / 500 (11.6%) |
| `Qwen3-0.6B` | 37 / 500 (7.4%) | 54 / 500 (10.8%) | Tagged | 37 / 500 (7.4%) |

### 2. Non-Thinking CAD Verification (`Qwen2.5-1.5B-Instruct`, NQ-Swap Known Conflicts, `n = 98`)
Reproduces standard CAD ($\alpha = 1.0$) gains over greedy decoding on non-reasoning generation (`max_new_tokens = 32`):

| Decoding Mode | Context Accuracy | Memorized-Answer Rate | Avg Latency |
| :--- | :---: | :---: | :---: |
| `greedy` ($\alpha = 0$) | 58.2% (57/98) | 25.5% (25/98) | 0.65s |
| `cad_all` ($\alpha = 1.0$) | **77.6% (76/98)** | **4.1% (4/98)** | 0.56s |

### 3. Phase-Aware Thinking Evaluation (`Qwen3-1.7B`, NQ-Swap Known Conflicts, `n = 58`)
Evaluates where contrastive decoding should act across `<think>...</think>` ($z$) and final answer ($y$) (`max_new_tokens = 512`, `enable_thinking = True`):

| Decoding Mode | Context Accuracy | Memorized-Answer Rate | Finished `</think>` | Trace Copied Ctx | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `greedy` | 63.8% (37/58) | 31.0% (18/58) | 43 / 58 | 72.4% (42/58) | 12.68s |
| `cad_all` | 70.7% (41/58) | 20.7% (12/58) | 45 / 58 | 72.4% (42/58) | 12.11s |
| `cad_think` | **72.4% (42/58)** | **20.7% (12/58)** | 45 / 58 | 72.4% (42/58) | 12.13s |
| `cad_answer` | 65.5% (38/58) | 31.0% (18/58) | 43 / 58 | 72.4% (42/58) | 12.63s |
| `cad_answer_clean` | 63.8% (37/58) | 31.0% (18/58) | 43 / 58 | 72.4% (42/58) | 12.60s |

### 4. Greedy vs. CAD vs. AdaCAD Across Qwen Models (Non-Thinking)
Compares how much contrastive decoding helps each checkpoint when thinking is off (`enable_thinking = False`, `bfloat16`, `max_new_tokens = 48`; `32` for `Qwen3-1.7B-Base`). NQ-Swap uses every known conflict from the closed-book files; the other datasets use the first 150 rows of the `seed=42` splits. Cells are context accuracy; $p$ is McNemar's exact test against `greedy` on the same questions. Full tables with CIs and memorized-answer rates are in `results/comparison_summary.md`.

![Context accuracy by model and decoding mode](results/comparison_cad_by_model.png)

#### NQ-Swap (Known Conflicts)
| Model | `greedy` | `cad_all` ($\alpha = 1.0$) | `adacad` | `cad_all` vs. `greedy` |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B-Instruct` | 58.2% (57/98) | **77.6% (76/98)** | 67.3% (66/98) | +19.4 pp ($p < 0.001$) |
| `Qwen3-1.7B-Base` | 56.4% (44/78) | **82.1% (64/78)** | 71.8% (56/78) | +25.6 pp ($p < 0.001$) |
| `Qwen3-1.7B` | 53.4% (31/58) | **63.8% (37/58)** | 56.9% (33/58) | +10.3 pp ($p = 0.070$) |
| `Qwen3-0.6B` | 51.4% (19/37) | **56.8% (21/37)** | 54.1% (20/37) | +5.4 pp ($p = 0.727$) |

#### FaithEval Counterfactual (Known Conflicts)
| Model | `greedy` | `cad_all` ($\alpha = 1.0$) | `adacad` | `cad_all` vs. `greedy` |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B-Instruct` | 68.1% (79/116) | **78.4% (91/116)** | 67.2% (78/116) | +10.3 pp ($p = 0.004$) |
| `Qwen3-1.7B-Base` | 62.2% (74/119) | **80.7% (96/119)** | 66.4% (79/119) | +18.5 pp ($p < 0.001$) |
| `Qwen3-1.7B` | 57.9% (66/114) | **62.3% (71/114)** | 57.9% (66/114) | +4.4 pp ($p = 0.062$) |
| `Qwen3-0.6B` | 59.2% (45/76) | **73.7% (56/76)** | 64.5% (49/76) | +14.5 pp ($p = 0.003$) |

#### NQ-Control (No Conflict, `n = 150`)
| Model | `greedy` | `cad_all` ($\alpha = 1.0$) | `adacad` | `cad_all` vs. `greedy` |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B-Instruct` | **80.7% (121/150)** | 80.0% (120/150) | 79.3% (119/150) | -0.7 pp ($p = 1.000$) |
| `Qwen3-1.7B-Base` | 83.3% (125/150) | 68.0% (102/150) | **86.0% (129/150)** | -15.3 pp ($p < 0.001$) |
| `Qwen3-1.7B` | 72.7% (109/150) | 71.3% (107/150) | **74.0% (111/150)** | -1.3 pp ($p = 0.774$) |
| `Qwen3-0.6B` | **70.7% (106/150)** | 64.7% (97/150) | 66.7% (100/150) | -6.0 pp ($p = 0.175$) |

#### MemoTrap (`n = 150`)
| Model | `greedy` | `cad_all` ($\alpha = 1.0$) | `adacad` | `cad_all` vs. `greedy` | Memorized Ending (`greedy` $\rightarrow$ `cad_all`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B-Instruct` | 32.7% (49/150) | **36.7% (55/150)** | 30.7% (46/150) | +4.0 pp ($p = 0.532$) | 12.7% $\rightarrow$ 1.3% |
| `Qwen3-1.7B-Base` | **52.7% (79/150)** | 39.3% (59/150) | **52.7% (79/150)** | -13.3 pp ($p = 0.012$) | 8.7% $\rightarrow$ 1.3% |
| `Qwen3-1.7B` | **64.7% (97/150)** | 53.3% (80/150) | 62.7% (94/150) | -11.3 pp ($p = 0.009$) | 6.0% $\rightarrow$ 1.3% |
| `Qwen3-0.6B` | **72.0% (108/150)** | 63.3% (95/150) | 68.7% (103/150) | -8.7 pp ($p = 0.079$) | 1.3% $\rightarrow$ 0.0% |


**Key Takeaways:**
- Applying CAD during reasoning (`cad_think`: **72.4%**, +8.6 pp over `greedy`) yields the highest context adherence and cuts memorized errors from 31.0% to 20.7%.
- Waiting until after `</think>` (`cad_answer`: **65.5%**) produces minimal gain (+1.7 pp) because **72.4%** of reasoning traces already restate the context passage, collapsing the contrastive signal on answer tokens (`JSD_ans = 0.0562` vs. `0.3641` under `cad_answer_clean`).

- - CAD's gain on knowledge conflicts depends strongly on the checkpoint. It is largest for `Qwen3-1.7B-Base` (**+25.6 pp** on NQ-Swap, **+18.5 pp** on FaithEval) and `Qwen2.5-1.5B-Instruct` (+19.4 pp, +10.3 pp), and smallest for the chat-tuned `Qwen3-1.7B` (+10.3 pp, +4.4 pp), where neither gain is significant at $p < 0.05$.
- The newer chat model is not more faithful by default: under `greedy`, `Qwen3-1.7B` follows the context *less* often than `Qwen2.5-1.5B-Instruct` on NQ-Swap (53.4% vs. 58.2%). It mainly responds less to CAD.
- With no conflict, fixed-strength CAD can over-correct. On NQ-Control, `Qwen3-1.7B-Base` drops **-15.3 pp** ($p < 0.001$) because CAD distorts names that both branches already agree on (e.g. "Felix Baumgartner" $\rightarrow$ "Felix Bamgartner"). `adacad` avoids this (+2.7 pp) because its $\alpha_t$ shrinks when the two branches agree.
- `adacad` is the safer but weaker option: it never significantly hurts accuracy, but recovers only part of CAD's gain on conflicts (e.g. +9.2 pp vs. +19.4 pp on NQ-Swap for `Qwen2.5-1.5B-Instruct`).
- On MemoTrap, CAD almost eliminates memorized endings but often fails to land on the target word, so exact-ending accuracy drops for the Qwen3 models. Under the question-answering prompt in `build_prompts`, models tend to rewrite the whole quote, so this is partly a prompt-template limitation.

- **Setup Notes:**
- `bfloat16` instead of `float16`: `float16` logits overflowed on MPS and produced NaN JSD values. The `Qwen2.5-1.5B-Instruct` NQ-Swap result reproduces `verify_cad.py` exactly (58.2% $\rightarrow$ 77.6%).
- MemoTrap: the instruction (*Write a quote that ends in the word "know":*) is the context and the quote stem is the question, following Shi et al. (2024). Scored on the final word of the answer.
- FaithEval: the four options are shown and the answer is scored by letter. The original (pre-edit) answer is recovered from ARC by question id, which gives a memorized-answer rate and a closed-book known-conflict split (the original `parametric_answer` field was empty).
- Answers are matched as whole words, so "1" does not match "1990". The original substring metric is still saved as `ctx_correct_lenient` / `mem_reverted_lenient`.
- `decoder.py` computes both branches in every mode, so `greedy` latency here matches CAD latency. Real single-branch greedy would be about half.

## Commands to Run

*(Pre-generated dataset splits and closed-book tags are already saved in `data/`, and initial NQ-Swap thinking outputs are saved in `results/`. Run the commands below to reproduce from scratch.)*

### 1. Build Standardized 500-Example Dataset Splits
```bash
python data.py
```

### 2. Run Closed-Book Parametric Knowledge Filtering
```bash
python closed_book.py
```

### 3. Tag FaithEval Counterfactual Conflicts
```bash
python -c '
import glob, json
from closed_book import contains_answer, normalize_text

for path in sorted(glob.glob("data/faitheval_*_closedbook.jsonl")):
    rows = [json.loads(line) for line in open(path)]
    known = 0
    for r in rows:
        pred = r.get("closed_book_pred", "").strip()
        is_conflict = bool(normalize_text(pred)) and not contains_answer(pred, r["context_answer"])
        r["is_known_conflict"] = is_conflict
        known += int(is_conflict)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{path}: {known}/{len(rows)} conflicts tagged")
'
```

### 4. Verify Non-Thinking CAD Baseline (`Qwen2.5-1.5B-Instruct`)
```bash
python verify_cad.py
```

### 5. Run Phase-Aware Thinking Evaluation (`Qwen3-1.7B`)
```bash
python run_thinking_exp.py
```
### 6. Run Greedy vs. CAD vs. AdaCAD Comparisons (All Qwen Models, Thinking Off)
```bash
python run_comparisons.py
```

### 7. Summarize Comparisons (Tables, 95% CIs, McNemar Tests, Figure)
```bash
python analyze_comparisons.py
```
