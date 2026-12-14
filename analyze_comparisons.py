import csv
import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path("results")
MODEL_ORDER = ["Qwen2.5-1.5B-Instruct", "Qwen3-1.7B-Base", "Qwen3-1.7B", "Qwen3-0.6B"]
DATASET_ORDER = ["nq_swap", "memotrap", "faitheval", "nq_control"]
DATASET_TITLE = {
    "nq_swap": "NQ-Swap",
    "memotrap": "MemoTrap",
    "faitheval": "FaithEval (Counterfactual)",
    "nq_control": "NQ-Control (No Conflict)",
}
MODES = ["greedy", "cad_all", "adacad"]
MODE_LABEL = {"greedy": "`greedy`", "cad_all": "`cad_all` ($\\alpha = 1.0$)", "adacad": "`adacad`"}


def bootstrap_ci(values, n_boot=2000, seed=0):
    # percentile interval. seed is fixed so rerunning this doesn't move the table
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def mcnemar_exact(a, b):
    """two-sided exact mcnemar on paired booleans. n per cell is small, so this is
    the binomial tail on the discordant pairs rather than the chi-square approx.
    returns (a-only wins, b-only wins, p)"""
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    k = min(a_only, b_only)
    return a_only, b_only, min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def load():
    data = defaultdict(lambda: defaultdict(dict))  # (dataset, model) -> mode -> id -> record
    for path in glob.glob(str(RESULTS_DIR / "*_comparison.jsonl")):
        for line in open(path):
            r = json.loads(line)
            data[(r["dataset"], r["model"])][r["mode"]][r["id"]] = r
    return data


def summarize(data):
    rows = []
    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            by_mode = data.get((dataset, model))
            if not by_mode or any(m not in by_mode for m in MODES):
                continue
            # only ids finished under every mode, so the comparison stays paired
            ids = sorted(set.intersection(*(set(by_mode[m]) for m in MODES)))
            known = [i for i in ids if by_mode["greedy"][i]["is_known"]]
            if dataset == "nq_swap":
                subsets = {"known": known}  # nq-swap was only run on known conflicts
            elif dataset == "nq_control":
                subsets = {"all": ids}
            else:
                subsets = {"known": known, "all": ids}
            for subset, sub_ids in subsets.items():
                if not sub_ids:
                    continue
                greedy_ok = [bool(by_mode["greedy"][i]["ctx_correct"]) for i in sub_ids]
                for mode in MODES:
                    recs = [by_mode[mode][i] for i in sub_ids]
                    ctx = [bool(r["ctx_correct"]) for r in recs]
                    mem = [bool(r["mem_reverted"]) for r in recs]
                    lo, hi = bootstrap_ci([float(x) for x in ctx])
                    if mode == "greedy":
                        wins, losses, p = 0, 0, float("nan")
                    else:
                        wins, losses, p = mcnemar_exact(ctx, greedy_ok)
                    rows.append({
                        "dataset": dataset, "model": model, "subset": subset, "mode": mode,
                        "n": len(sub_ids), "ctx_hits": sum(ctx), "mem_hits": sum(mem),
                        "ctx_acc": sum(ctx) / len(ctx), "ctx_ci_lo": lo, "ctx_ci_hi": hi,
                        "mem_rate": sum(mem) / len(mem),
                        "gain_vs_greedy_pp": 100 * (sum(ctx) - sum(greedy_ok)) / len(ctx),
                        "wins_vs_greedy": wins, "losses_vs_greedy": losses, "mcnemar_p": p,
                        "avg_latency_s": sum(r["latency_sec"] for r in recs) / len(recs),
                    })
    return rows


def fmt_rate(hits, n, bold=False):
    s = f"{100 * hits / n:.1f}% ({hits}/{n})"
    return f"**{s}**" if bold else s


def write_markdown(rows):
    lines = [
        "# Greedy vs. CAD vs. AdaCAD Across Qwen Models",
        "",
        "Non-thinking generation (`enable_thinking = False`), `bfloat16` on MPS, "
        "`max_new_tokens = 48` (`32` for `Qwen3-1.7B-Base`). "
        "Context accuracy = the answer contains the passage's answer as a whole word; "
        "memorized-answer rate = the answer contains the original answer. "
        "**Known conflicts** are questions the model answers with the original answer when given no context. "
        "95% CIs are bootstrapped; McNemar's exact test is paired against `greedy` on the same questions "
        "(W/L = questions only that mode / only `greedy` got right). Bold marks the best context accuracy per model.",
        "",
    ]
    for dataset in DATASET_ORDER:
        for subset in ("known", "all"):
            sel = [r for r in rows if r["dataset"] == dataset and r["subset"] == subset]
            if not sel:
                continue
            label = "Known Conflicts" if subset == "known" else "All Sampled Questions"
            lines += [f"### {DATASET_TITLE[dataset]}: {label}", ""]
            lines += [
                "| Model | Decoding Mode | Context Accuracy | 95% CI | Memorized-Answer Rate | Δ vs. `greedy` | W/L | McNemar $p$ | Avg Latency |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for model in MODEL_ORDER:
                mrows = [r for r in sel if r["model"] == model]
                if not mrows:
                    continue
                best = max(r["ctx_hits"] for r in mrows)
                for r in mrows:
                    if r["mode"] == "greedy":
                        gain = wl = p = "—"
                    else:
                        gain = "%+.1f pp" % r["gain_vs_greedy_pp"]
                        wl = "%d/%d" % (r["wins_vs_greedy"], r["losses_vs_greedy"])
                        p = "<0.001" if r["mcnemar_p"] < 0.001 else "%.3f" % r["mcnemar_p"]
                    ctx = fmt_rate(r["ctx_hits"], r["n"], bold=r["ctx_hits"] == best)
                    ci = "[%.1f, %.1f]" % (100 * r["ctx_ci_lo"], 100 * r["ctx_ci_hi"])
                    mem = fmt_rate(r["mem_hits"], r["n"])
                    lines.append(
                        f"| `{model}` | {MODE_LABEL[r['mode']]} | {ctx} | {ci} | {mem} "
                        f"| {gain} | {wl} | {p} | {r['avg_latency_s']:.2f}s |"
                    )
            lines.append("")
    (RESULTS_DIR / "comparison_summary.md").write_text("\n".join(lines))


def write_csv(rows):
    with open(RESULTS_DIR / "comparison_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    panels = [("nq_swap", "known"), ("memotrap", "known"), ("faitheval", "known"), ("nq_control", "all")]
    colors = {"greedy": "#8c8c8c", "cad_all": "#1f6f8b", "adacad": "#e08e3c"}
    names = {"greedy": "greedy", "cad_all": "cad_all (α=1.0)", "adacad": "adacad"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    width = 0.27
    for ax, (dataset, subset) in zip(axes, panels):
        sel = [r for r in rows if r["dataset"] == dataset and r["subset"] == subset]
        models = [m for m in MODEL_ORDER if any(r["model"] == m for r in sel)]
        for k, mode in enumerate(MODES):
            vals, err_lo, err_hi = [], [], []
            for m in models:
                r = next(r for r in sel if r["model"] == m and r["mode"] == mode)
                vals.append(100 * r["ctx_acc"])
                err_lo.append(100 * (r["ctx_acc"] - r["ctx_ci_lo"]))
                err_hi.append(100 * (r["ctx_ci_hi"] - r["ctx_acc"]))
            xs = [i + (k - 1) * width for i in range(len(models))]
            ax.bar(xs, vals, width, yerr=[err_lo, err_hi], capsize=2, color=colors[mode], label=names[mode])
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
        ax.set_title(f"{DATASET_TITLE[dataset]} ({'known conflicts' if subset == 'known' else 'all'})", fontsize=10)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Context accuracy (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison_cad_by_model.png", dpi=150)


def main():
    rows = summarize(load())
    if not rows:
        print("No results/*_comparison.jsonl files found. Run run_comparisons.py first.")
        return
    write_csv(rows)
    write_markdown(rows)
    plot(rows)
    print(f"Saved {len(rows)} rows -> results/comparison_summary.csv, results/comparison_summary.md, "
          f"results/comparison_cad_by_model.png")


if __name__ == "__main__":
    main()
