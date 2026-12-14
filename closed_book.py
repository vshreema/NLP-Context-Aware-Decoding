import gc
import json
import re
import string
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def normalize_text(s: str) -> str:
    # case, punctuation, and a/an/the shouldn't count as a wrong answer
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains_answer(prediction: str, gold: str) -> bool:
    if not gold:
        return False
    return normalize_text(gold) in normalize_text(prediction)


def format_closed_book_prompt(tokenizer, model_name: str, question: str) -> str:
    user_msg = f"Answer the question concisely with just the answer.\nQuestion: {question}"
    if "Base" in model_name:
        return f"{user_msg}\nAnswer:"
    messages = [{"role": "user", "content": user_msg}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if "Qwen3" in model_name:
        kwargs["enable_thinking"] = False  # turn thinking off so we get a short factual answer
    return tokenizer.apply_chat_template(messages, **kwargs)


def run_closed_book_for_model(model_name: str, datasets: list[str], max_examples: int | None = None):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n=== Loading {model_name} on {device} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "mps" else torch.float32,
    ).to(device).eval()

    safe_model = model_name.split("/")[-1]

    for dataset_name in datasets:
        in_path = Path(f"data/{dataset_name}.jsonl")
        records = [json.loads(line) for line in open(in_path)]
        if max_examples:
            records = records[:max_examples]

        known_count = 0
        out_records = []

        for row in tqdm(records, desc=f"{safe_model} [{dataset_name}]"):
            prompt = format_closed_book_prompt(tokenizer, model_name, row["question"])
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=24,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_text = tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()

            is_known = contains_answer(gen_text, row["parametric_answer"])
            if is_known:
                known_count += 1

            row["closed_book_pred"] = gen_text
            row["is_known_conflict"] = is_known
            out_records.append(row)

        out_path = Path(f"data/{dataset_name}_{safe_model}_closedbook.jsonl")
        with open(out_path, "w") as f:
            for r in out_records:
                f.write(json.dumps(r) + "\n")

        print(f"Saved {out_path} | Known conflicts: {known_count}/{len(records)} ({known_count/len(records):.1%})")

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    models = [
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-1.7B-Base",
        "Qwen/Qwen3-0.6B",
    ]
    datasets = ["nq_swap", "memotrap", "faitheval", "nq_control"]
    for m in models:
        run_closed_book_for_model(m, datasets)