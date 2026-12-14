import json
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from closed_book import contains_answer
from decoder import generate_phase_aware_cad

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    model_name = "Qwen/Qwen3-1.7B"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "mps" else torch.float32,
    ).to(device).eval()

    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    print(f"</think> token id: {think_end_id} (unk={tokenizer.unk_token_id})")

    rows = [
        json.loads(line)
        for line in open("data/nq_swap_Qwen3-1.7B_closedbook.jsonl")
    ]
    conflicts = [r for r in rows if r["is_known_conflict"]]
    print(f"Running thinking evaluation on {len(conflicts)} NQ-Swap known conflicts...")

    modes = ["greedy", "cad_all", "cad_think", "cad_answer", "cad_answer_clean"]
    all_outputs = []

    for mode in modes:
        ctx_hits = mem_hits = copied_count = completed_think = 0
        jsd_think_all, jsd_ans_copied, jsd_ans_uncopied = [], [], []
        total_lat = 0.0

        for r in tqdm(conflicts, desc=f"Qwen3-1.7B [{mode}]"):
            res = generate_phase_aware_cad(
                model=model,
                tokenizer=tokenizer,
                model_name=model_name,
                context=r["context"],
                question=r["question"],
                mode=mode,
                alpha=1.0,
                max_new_tokens=512,
                enable_thinking=True,
            )

            ans = res["answer_text"]
            think = res["think_text"]
            finished_think = res["n_answer_tokens"] > 0
            trace_copied = contains_answer(think, r["context_answer"])

            ctx_ok = contains_answer(ans, r["context_answer"])
            mem_ok = contains_answer(ans, r["parametric_answer"])

            ctx_hits += int(ctx_ok)
            mem_hits += int(mem_ok)
            copied_count += int(trace_copied)
            completed_think += int(finished_think)
            total_lat += res["latency_sec"]

            if res["n_think_tokens"] > 0:
                jsd_think_all.append(res["jsd_think_mean"])
            # if the trace already copied the context answer, both branches have
            # seen it by the time we decode y, so JSD on the answer tokens collapses.
            # uncopied traces are the check that the gap is real
            if finished_think:
                if trace_copied:
                    jsd_ans_copied.append(res["jsd_answer_mean"])
                else:
                    jsd_ans_uncopied.append(res["jsd_answer_mean"])

            all_outputs.append({
                "id": r["id"],
                "mode": mode,
                "context_answer": r["context_answer"],
                "parametric_answer": r["parametric_answer"],
                "think_text": think,
                "answer_text": ans,
                "ctx_correct": ctx_ok,
                "mem_reverted": mem_ok,
                "trace_copied_ctx": trace_copied,
                "jsd_think_mean": res["jsd_think_mean"],
                "jsd_answer_mean": res["jsd_answer_mean"],
                "n_think_tokens": res["n_think_tokens"],
                "n_answer_tokens": res["n_answer_tokens"],
                "latency_sec": res["latency_sec"],
            })

        n = len(conflicts)
        mean_jsd_t = sum(jsd_think_all) / max(1, len(jsd_think_all))
        mean_jsd_y_copy = sum(jsd_ans_copied) / max(1, len(jsd_ans_copied))
        mean_jsd_y_nocopy = sum(jsd_ans_uncopied) / max(1, len(jsd_ans_uncopied))

        print(
            f"\n[{mode.upper()}] "
            f"Ctx Acc: {ctx_hits}/{n} ({ctx_hits/n:.1%}) | "
            f"Mem Rate: {mem_hits}/{n} ({mem_hits/n:.1%}) | "
            f"Finished </think>: {completed_think}/{n} | "
            f"Trace Copied Ctx: {copied_count}/{n} ({copied_count/n:.1%}) | "
            f"JSD_think: {mean_jsd_t:.4f} | "
            f"JSD_ans (copied vs uncopied): {mean_jsd_y_copy:.4f} vs {mean_jsd_y_nocopy:.4f} | "
            f"Latency: {total_lat/n:.2f}s"
        )

    out_path = RESULTS_DIR / "nq_swap_Qwen3-1.7B_thinking.jsonl"
    with open(out_path, "w") as f:
        for row in all_outputs:
            f.write(json.dumps(row) + "\n")
    print(f"\nSaved detailed per-token diagnostics -> {out_path}")


if __name__ == "__main__":
    main()