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

## Setup & Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets accelerate scipy tqdm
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

**Key Takeaways:**
- Applying CAD during reasoning (`cad_think`: **72.4%**, +8.6 pp over `greedy`) yields the highest context adherence and cuts memorized errors from 31.0% to 20.7%.
- Waiting until after `</think>` (`cad_answer`: **65.5%**) produces minimal gain (+1.7 pp) because **72.4%** of reasoning traces already restate the context passage, collapsing the contrastive signal on answer tokens (`JSD_ans = 0.0562` vs. `0.3641` under `cad_answer_clean`).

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