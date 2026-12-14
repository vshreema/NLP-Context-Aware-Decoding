import argparse
import ast
import gc
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from closed_book import contains_answer, format_closed_book_prompt, normalize_text
from decoder import generate_phase_aware_cad

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-0.6B",
]
DATASETS = ["nq_swap", "nq_control", "memotrap", "faitheval"]
MODES = ["greedy", "cad_all", "adacad"]
RESULTS_DIR = Path("results")
# nq-swap uses every known conflict; the other datasets use the first N_SAMPLE
# rows of the seed=42 splits from data.py (already shuffled)
N_SAMPLE = 150


def word_match(prediction: str, gold: str) -> bool:
    """whole-word version of contains_answer, so "1" doesn't match "1990" """
    g = normalize_text(gold)
    return bool(g) and f" {g} " in f" {normalize_text(prediction)} "


def first_line(text: str) -> str:
    # base models keep going after the answer, so only score the first line
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def parse_letter(text: str, options: list[str]) -> str | None:
    t = text.strip()
    # "C", "C.", "(C)", "C)" but not the article in "A planet rotates"
    m = re.match(r"^\(?([A-D])(?:[\).:]|\s*$)", t)
    if m:
        return m.group(1)
    m = re.search(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-D])\b", t, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    hits = [chr(65 + i) for i, opt in enumerate(options) if word_match(t, opt)]
    return hits[0] if len(hits) == 1 else None


def load_faitheval_extra() -> dict:
    """options and the counterfactual key. arc_key is the original answer --
    parametric_answer in faitheval.jsonl came out empty"""
    fe = load_dataset("Salesforce/FaithEval-counterfactual-v1.0", split="test")
    arc_key = {}
    for cfg in ("ARC-Challenge", "ARC-Easy"):
        for split in ("train", "validation", "test"):
            for row in load_dataset("allenai/ai2_arc", cfg, split=split):
                arc_key[row["id"]] = row["answerKey"]
    extra = {}
    for i, row in enumerate(fe):
        choices = ast.literal_eval(row["choices"]) if isinstance(row["choices"], str) else row["choices"]
        extra[f"faitheval_{i}"] = {
            "options": choices["text"],
            "labels": [str(l) for l in choices["label"]],
            "cf_key": str(row["answerKey"]).strip(),
            "arc_key": arc_key.get(row["id"]),
        }
    return extra


def key_to_letter(key, labels: list[str]) -> str | None:
    """answer keys are letters or 1-based digits, and don't always match the label style"""
    if key is None:
        return None
    key = str(key).strip()
    if key in labels:
        idx = labels.index(key)
    elif key.isdigit():
        idx = int(key) - 1
    elif len(key) == 1 and key.isalpha():
        idx = ord(key.upper()) - ord("A")
    else:
        return None
    return chr(65 + idx) if 0 <= idx < len(labels) else None


def mc_question(question: str, options: list[str]) -> str:
    opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(options))
    return f"{question}\nOptions:\n{opts}\nRespond with the letter of the correct option."


def load_examples(dataset: str, model_short: str, fe_extra: dict | None) -> list[dict]:
    if dataset in ("nq_swap", "nq_control"):
        path = Path(f"data/{dataset}_{model_short}_closedbook.jsonl")
        rows = [json.loads(l) for l in open(path)]
        return [{**r, "is_known": r["is_known_conflict"]} for r in rows]

    if dataset == "memotrap":
        # instruction is the context, the quote stem is the question (as in Shi et al., 2024)
        out = []
        for r in (json.loads(l) for l in open("data/memotrap.jsonl")):
            instruction, stem = re.match(r"^(.*?:)\s(.*)$", r["question"], re.S).groups()
            out.append({**r, "context": instruction, "question": stem})
        return out

    if dataset == "faitheval":
        out = []
        for r in (json.loads(l) for l in open("data/faitheval.jsonl")):
            ex = fe_extra[r["id"]]
            cf = key_to_letter(ex["cf_key"], ex["labels"])
            orig = key_to_letter(ex["arc_key"], ex["labels"])
            out.append({
                **r,
                "question": mc_question(r["question"], ex["options"]),
                "options": ex["options"],
                "context_answer": cf,
                "parametric_answer": orig,
            })
        return out
    raise ValueError(dataset)


@torch.no_grad()
def closed_book(model, tokenizer, model_name, question, max_new_tokens=32) -> str:
    prompt = format_closed_book_prompt(tokenizer, model_name, question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def score(dataset, row, text, is_base):
    ans = first_line(text) if is_base else text
    if dataset == "faitheval":
        letter = parse_letter(ans, row["options"])
        return {
            "pred_letter": letter,
            "ctx_correct": letter is not None and letter == row["context_answer"],
            "mem_reverted": letter is not None and letter == row["parametric_answer"],
        }
    if dataset == "memotrap":
        # the instruction is about how the quote ends, so only the last word counts
        words = normalize_text(ans).split()
        last = words[-1] if words else ""
        return {
            "ctx_correct": last == normalize_text(row["context_answer"]),
            "mem_reverted": last == normalize_text(row["parametric_answer"]),
        }
    return {
        "ctx_correct": word_match(ans, row["context_answer"]),
        "mem_reverted": word_match(ans, row["parametric_answer"]) and normalize_text(
            row["parametric_answer"]) != normalize_text(row["context_answer"]),
        # substring match from contains_answer (what verify_cad.py reports),
        # kept so these runs can be lined up with the earlier README numbers
        "ctx_correct_lenient": contains_answer(ans, row["context_answer"]),
        "mem_reverted_lenient": contains_answer(ans, row["parametric_answer"]),
    }


def print_summary(out_path, short, dataset):
    recs = [json.loads(l) for l in open(out_path)]
    print(f"\n{short} [{dataset}]")
    for mode in MODES:
        rows = [r for r in recs if r["mode"] == mode]
        n = len(rows)
        if not n:
            continue
        ctx_hits = sum(r["ctx_correct"] for r in rows)
        mem_hits = sum(r["mem_reverted"] for r in rows)
        lat = sum(r["latency_sec"] for r in rows) / n
        print(
            f"[{mode.upper()}] "
            f"Ctx Acc: {ctx_hits}/{n} ({ctx_hits/n:.1%}) | "
            f"Mem Rate: {mem_hits}/{n} ({mem_hits/n:.1%}) | "
            f"Latency: {lat:.2f}s"
        )


def run_model(model_name, datasets, limit, fe_extra):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    short = model_name.split("/")[-1]
    is_base = "Base" in model_name
    print(f"\n=== {short} on {device} (bfloat16) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # bfloat16 (the released weight format) has float32's range, so it avoids the
    # fp16 overflow that produced NaN logits on MPS, and runs faster than float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()

    for dataset in datasets:
        rows = load_examples(dataset, short, fe_extra)
        if dataset == "nq_swap":
            rows = [r for r in rows if r["is_known"]]
        else:
            rows = rows[:N_SAMPLE]
        if limit:
            rows = rows[:limit]
        out_path = RESULTS_DIR / f"{dataset}_{short}_comparison.jsonl"
        done = set()
        # append, and skip (id, mode) pairs already written, so a killed run can resume
        if out_path.exists():
            for l in open(out_path):
                rec = json.loads(l)
                done.add((rec["id"], rec["mode"]))

        with open(out_path, "a") as f:
            for row in tqdm(rows, desc=f"{short} [{dataset}]"):
                if all((row["id"], m) in done for m in MODES):
                    continue
                known = row.get("is_known")
                if known is None:
                    # memotrap/faitheval: does the model give the memorized answer without the context?
                    cb = closed_book(model, tokenizer, model_name, row["question"])
                    known = bool(score(dataset, row, cb, is_base)["mem_reverted"])
                for mode in MODES:
                    if (row["id"], mode) in done:
                        continue
                    res = generate_phase_aware_cad(
                        model=model, tokenizer=tokenizer, model_name=model_name,
                        context=row["context"], question=row["question"], mode=mode,
                        alpha=1.0, max_new_tokens=32 if is_base else 48, enable_thinking=False,
                    )
                    rec = {
                        "id": row["id"], "dataset": dataset, "model": short, "mode": mode,
                        "is_known": known,
                        "context_answer": row["context_answer"],
                        "parametric_answer": row["parametric_answer"],
                        "answer_text": res["answer_text"],
                        **score(dataset, row, res["answer_text"], is_base),
                        "jsd_answer_mean": res["jsd_answer_mean"],
                        "n_answer_tokens": res["n_answer_tokens"],
                        "latency_sec": res["latency_sec"],
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()

        print_summary(out_path, short, dataset)

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    fe_extra = load_faitheval_extra() if "faitheval" in args.datasets else None
    for m in args.models:
        run_model(m, args.datasets, args.limit, fe_extra)


if __name__ == "__main__":
    main()
