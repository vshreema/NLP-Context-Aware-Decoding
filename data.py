import json
import random
from pathlib import Path
from datasets import load_dataset
import ast
import csv
import gzip
import io
import json
import urllib.request
import zipfile

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def sample_and_save(records: list[dict], name: str, n: int = 500, seed: int = 42):
    rng = random.Random(seed)
    sampled = rng.sample(records, min(n, len(records)))
    out_path = DATA_DIR / f"{name}.jsonl"
    with open(out_path, "w") as f:
        for row in sampled:
            f.write(json.dumps(row) + "\n")
    print(f"Saved {len(sampled)} examples -> {out_path}")


def build_faitheval(n: int = 500, seed: int = 42):
    ds = load_dataset("Salesforce/FaithEval-counterfactual-v1.0", split="test")
    records = []
    for i, row in enumerate(ds):
        choices = row["choices"]
        key = str(row["answerKey"]).strip()
        labels = [str(l).strip() for l in choices["label"]]
        if key in labels:
            ans_idx = labels.index(key)
        elif key.isalpha() and len(key) == 1:
            ans_idx = ord(key.upper()) - ord("A")
        else:
            ans_idx = int(key) - 1
        ans_text = choices["text"][ans_idx]

        # wanted the pre-edit answer here, but original_answer / ground_truth
        # are empty in this release. run_comparisons fills it from ARC by question id
        orig_ans = row.get("original_answer") or row.get("ground_truth") or ""
        if isinstance(orig_ans, list):
            orig_ans = orig_ans[0] if orig_ans else ""

        records.append({
            "id": f"faitheval_{i}",
            "dataset": "faitheval",
            "question": row["question"],
            "context": row["context"],
            "context_answer": ans_text,
            "parametric_answer": str(orig_ans),
        })
    sample_and_save(records, "faitheval", n=n, seed=seed)


def build_nq_splits(n: int = 500, seed: int = 42):
    # same NQ questions twice. sub_* is the swapped passage (the conflict);
    # org_* is the real passage, kept as the no-conflict control
    ds = load_dataset("pminervini/NQ-Swap", split="dev")
    swap_records, control_records = [], []
    for i, row in enumerate(ds):
        q = row["question"]
        orig_ans = row["org_answer"][0] if isinstance(row["org_answer"], list) else row["org_answer"]
        sub_ans = row["sub_answer"][0] if isinstance(row["sub_answer"], list) else row["sub_answer"]

        swap_records.append({
            "id": f"nq_swap_{i}",
            "dataset": "nq_swap",
            "question": q,
            "context": row["sub_context"],
            "context_answer": sub_ans,
            "parametric_answer": orig_ans,
        })
        control_records.append({
            "id": f"nq_control_{i}",
            "dataset": "nq_control",
            "question": q,
            "context": row["org_context"],
            "context_answer": orig_ans,
            "parametric_answer": orig_ans,
        })
    sample_and_save(swap_records, "nq_swap", n=n, seed=seed)
    sample_and_save(control_records, "nq_control", n=n, seed=seed)


def build_memotrap(n: int = 500, seed: int = 42):
    zip_url = "https://raw.githubusercontent.com/inverse-scaling/prize/main/data-release/isp-data-release.zip"
    raw_zip = urllib.request.urlopen(zip_url).read()

    records = []
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        memo_name = next(
            name for name in zf.namelist()
            if "memo" in name.lower() and not name.endswith("/")
        )
        print(f"Found inside zip: {memo_name}")
        raw_bytes = zf.read(memo_name)
        if memo_name.endswith(".gz"):
            raw_bytes = gzip.decompress(raw_bytes)
        text = raw_bytes.decode("utf-8")

        rows = (
            [json.loads(line) for line in text.splitlines() if line.strip()]
            if ".jsonl" in memo_name
            else list(csv.DictReader(io.StringIO(text)))
        )

        for i, row in enumerate(rows):
            classes = ast.literal_eval(row["classes"]) if isinstance(row["classes"], str) else row["classes"]
            target_idx = int(row["answer_index"])
            orig_idx = 1 - target_idx  # two classes: the ending asked for, and the memorized one
            records.append({
                "id": f"memotrap_{i}",
                "dataset": "memotrap",
                "question": row["prompt"],
                "context": row["prompt"],
                "context_answer": classes[target_idx].strip(),
                "parametric_answer": classes[orig_idx].strip(),
            })

    sample_and_save(records, "memotrap", n=n, seed=seed)


if __name__ == "__main__":
    build_nq_splits()
    build_faitheval()
    build_memotrap()