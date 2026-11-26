import json
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from closed_book import contains_answer
from decoder import generate_phase_aware_cad


def main():
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "mps" else torch.float32,
    ).to(device).eval()

    rows = [
        json.loads(line)
        for line in open("data/nq_swap_Qwen2.5-1.5B-Instruct_closedbook.jsonl")
    ]
    conflicts = [r for r in rows if r["is_known_conflict"]]
    print(f"Evaluating on {len(conflicts)} known-conflict examples from NQ-Swap...")

    for mode in ["greedy", "cad_all"]:
        ctx_hits = 0
        mem_hits = 0
        total_lat = 0.0

        for r in tqdm(conflicts, desc=mode):
            res = generate_phase_aware_cad(
                model=model,
                tokenizer=tokenizer,
                model_name=model_name,
                context=r["context"],
                question=r["question"],
                mode=mode,
                alpha=1.0,
                max_new_tokens=600,
                enable_thinking=False,
            )
            ans = res["answer_text"]
            ctx_hits += int(contains_answer(ans, r["context_answer"]))
            mem_hits += int(contains_answer(ans, r["parametric_answer"]))
            total_lat += res["latency_sec"]

        n = len(conflicts)
        print(
            f"\n[{mode.upper()}] "
            f"Context Acc: {ctx_hits}/{n} ({ctx_hits/n:.1%}) | "
            f"Memorized Rate: {mem_hits}/{n} ({mem_hits/n:.1%}) | "
            f"Avg Latency: {total_lat/n:.2f}s"
        )


if __name__ == "__main__":
    main()