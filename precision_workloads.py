"""GSM8K NF4 vs 8-bit screen on local Llama 3.2 3B (official GSM8K main test split).

Modes
  --dry-run      Check the dataset and checkpoint files, freeze the discovery and held-out
                 split by item ID, validate gold numbers and print rendered prompts.
                 Loads no model weights, never imports torch, and hides the GPU.
  --smoke N      Time the first N discovery items on both precisions. Timing comes only
                 from this mode.
  (default)      The discovery screen: all discovery items, one model at a time, raw
                 outputs saved per item, paired correctness changes in both directions.

The held-out set is frozen here but never run by this script.
"""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time

if "--dry-run" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # belt and braces: dry-run never sees a GPU

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "long-context"))
from context_study import TEMPLATES  # noqa: E402  (stdlib only)
from analyze import mcnemar  # noqa: E402  (stdlib only)

MODEL = ROOT / "models" / "Llama-3.2-3B-Instruct"
DATASET = ROOT / "ai-microscope" / "assets" / "gsm8k" / "test.jsonl"
SPLITS = ROOT / "ai-microscope" / "splits"
DATASET_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
               "grade_school_math/data/test.jsonl")
EXPECTED_ITEMS = 1319  # official GSM8K main test split
SEED = 2612
DISCOVERY = 96
HELDOUT = 96
MAX_NEW_TOKENS = 512
PRECISIONS = ("nf4", "int8")
INSTRUCTION = ("Solve the following math problem. Think step by step, then write the final "
               "answer on the last line in the form \"#### <number>\".\n\nQuestion: ")

# Answer extraction, adapted from the two standard GSM8K extractors:
#  strict:   OpenAI grade-school-math dataset.py, ANS_RE = r"#### (\-?[0-9\.\,]+)"
#  flexible: lm-evaluation-harness gsm8k "flexible-extract", the last number in the output
STRICT = re.compile(r"####\s*\$?\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")
FLEXIBLE = re.compile(r"-?\$?[0-9][0-9,]*(?:\.[0-9]+)?")


def to_number(text):
    """'$1,250.00' -> Decimal('1250'); None when it is not a number."""
    if text is None:
        return None
    cleaned = text.replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return Decimal(int(value)) if value == value.to_integral() else value.normalize()


def extract(output):
    strict = STRICT.findall(output)
    flexible = FLEXIBLE.findall(output)
    return (strict[-1] if strict else None), (flexible[-1] if flexible else None)


def gold_number(answer):
    lines = [line for line in answer.splitlines() if line.startswith("####")]
    if len(lines) != 1 or not answer.rstrip().splitlines()[-1].startswith("####"):
        return None
    return to_number(lines[0][4:])


# ---------------------------------------------------------------- dataset and split

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_items():
    if not DATASET.exists():
        print(f"Dataset missing: {DATASET}\nFetch it with:\n"
              f"New-Item -ItemType Directory -Force \"{DATASET.parent}\" | Out-Null; "
              f"Invoke-WebRequest -UseBasicParsing -Uri \"{DATASET_URL}\" -OutFile \"{DATASET}\"")
        raise SystemExit(2)
    items, problems = [], []
    for index, line in enumerate(DATASET.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        record = json.loads(line)
        gold = gold_number(record.get("answer", ""))
        item_id = f"gsm8k-main-test-{index:04d}"
        if not record.get("question") or gold is None:
            problems.append(item_id)
        items.append(dict(id=item_id, question=record["question"], answer=record["answer"],
                          gold=None if gold is None else str(gold),
                          question_sha256=hashlib.sha256(record["question"].encode()).hexdigest()))
    return items, problems


def make_split(items):
    order = list(range(len(items)))
    random.Random(SEED).shuffle(order)
    discovery = sorted(order[:DISCOVERY])
    heldout = sorted(order[DISCOVERY:DISCOVERY + HELDOUT])
    as_ids = lambda rows: [dict(id=items[i]["id"], question_sha256=items[i]["question_sha256"])
                           for i in rows]
    return {"dataset": str(DATASET), "dataset_url": DATASET_URL,
            "dataset_sha256": sha256_file(DATASET), "items": len(items), "seed": SEED,
            "discovery": as_ids(discovery), "heldout": as_ids(heldout)}


def manifest_path():
    return SPLITS / f"gsm8k-main-test-seed{SEED}.json"


def frozen_split(items, write=False):
    """Return the frozen split. Never overwrite it; fail if the dataset or IDs changed."""
    fresh = make_split(items)
    path = manifest_path()
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != fresh:
            raise SystemExit(f"{path} does not match the current dataset or split code. "
                             "Investigate before changing anything.")
        return saved, False
    if not write:
        raise SystemExit(f"No frozen split at {path}. Run --dry-run first.")
    SPLITS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fresh, indent=1) + "\n", encoding="utf-8")
    return fresh, True


def selected(items, split, name):
    by_id = {item["id"]: item for item in items}
    rows = [by_id[entry["id"]] for entry in split[name]]
    if any(row["question_sha256"] != entry["question_sha256"]
           for row, entry in zip(rows, split[name])):
        raise SystemExit(f"{name} question text changed since the split was frozen")
    return rows


# ---------------------------------------------------------------- prompts

def render(question):
    begin, end = TEMPLATES["llama3"]
    return begin + INSTRUCTION + question + end


def tokenizer():
    """The checkpoint's own tokenizer.json via the tokenizers library: no torch import."""
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(MODEL / "tokenizer.json"))


def encode(tok, prompt):
    return tok.encode(prompt, add_special_tokens=False).ids


def prompt_rows(tok, rows):
    out = []
    for row in rows:
        prompt = render(row["question"])
        ids = encode(tok, prompt)
        out.append(dict(row, prompt=prompt, ids=ids,
                        prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
    return out


# ---------------------------------------------------------------- dry run

def dry_run(show):
    items, problems = load_items()
    print(f"Dataset: {DATASET}\n  sha256 {sha256_file(DATASET)}\n  items {len(items)} "
          f"(official main test split has {EXPECTED_ITEMS})")
    if len(items) != EXPECTED_ITEMS:
        raise SystemExit("Item count differs from the official main test split.")
    if problems:
        raise SystemExit(f"{len(problems)} items have no parseable '#### <number>' gold: "
                         f"{problems[:10]}")
    duplicates = len(items) - len({item["question_sha256"] for item in items})
    non_integer = [item["id"] for item in items if "." in item["gold"]]
    negative = [item["id"] for item in items if item["gold"].startswith("-")]
    print(f"  gold numbers parsed for all items; non-integer {len(non_integer)}, "
          f"negative {len(negative)}, duplicate questions {duplicates}")

    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        if not (MODEL / name).exists():
            raise SystemExit(f"Checkpoint file missing: {MODEL / name}")
    print(f"Checkpoint files present (weights not loaded): {MODEL}")

    split, created = frozen_split(items, write=True)
    discovery = {e["id"] for e in split["discovery"]}
    heldout = {e["id"] for e in split["heldout"]}
    if discovery & heldout or len(discovery) != DISCOVERY or len(heldout) != HELDOUT:
        raise SystemExit("Split is not two disjoint sets of the expected size.")
    print(f"Split {'frozen now' if created else 'already frozen and matches'}: {manifest_path()}\n"
          f"  discovery {len(discovery)}, held-out {len(heldout)}, overlap 0, seed {SEED}")

    tok = tokenizer()
    rows = prompt_rows(tok, selected(items, split, "discovery"))
    lengths = sorted(len(r["ids"]) for r in rows)
    print(f"Discovery prompt tokens: min {lengths[0]}, median {lengths[len(lengths) // 2]}, "
          f"max {lengths[-1]}; generation: greedy, max_new_tokens {MAX_NEW_TOKENS}")
    for row in rows[:show]:
        print(f"\n--- {row['id']} | gold {row['gold']} | {len(row['ids'])} tokens\n{row['prompt']}")

    leaked = [m for m in ("torch", "bitsandbytes", "transformers") if m in sys.modules]
    if leaked:
        raise SystemExit(f"Dry run imported {leaked}; it must not.")
    print("\nDry run OK: no model weights loaded, torch not imported, GPU hidden.")


# ---------------------------------------------------------------- GPU path

def load(precision):
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    from kv_compress import load_model
    from precision_repair import PROJECTIONS, verify_weights

    if precision == "nf4":
        model = load_model(MODEL)  # the existing NF4 default
        verify_weights(model)
    else:
        model = load_model(MODEL, BitsAndBytesConfig(load_in_8bit=True))
        for index, block in enumerate(model.model.layers):
            for path in PROJECTIONS:
                if not isinstance(block.get_submodule(path), bnb.nn.Linear8bitLt):
                    raise RuntimeError(f"Block {index + 1} {path} is not 8-bit")
    return model


def generate(model, row, eos):
    import torch
    ids = torch.tensor([row["ids"]], device=model.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None,
                             top_k=None, top_p=None, eos_token_id=eos, pad_token_id=eos[-1])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    tokens = out[0, ids.shape[1]:].tolist()
    ended = bool(tokens) and tokens[-1] in eos
    return tokens, ended, seconds


def grade(row, text, tokens, ended):
    strict, flexible = extract(text)
    gold = Decimal(row["gold"])
    s, f = to_number(strict), to_number(flexible)
    truncated = not ended and len(tokens) >= MAX_NEW_TOKENS
    return dict(strict_raw=strict, flexible_raw=flexible,
                strict=None if s is None else str(s), flexible=None if f is None else str(f),
                correct_strict=s == gold, correct_flexible=f == gold,
                parse_failure_strict=s is None, parse_failure_flexible=f is None,
                truncated=truncated)


def run_precision(precision, rows, raw_path, timing):
    import torch
    from precision_repair import release_gpu

    done = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done[record["id"]] = record
    todo = [r for r in rows if r["id"] not in done]
    for record in done.values():
        match = next(r for r in rows if r["id"] == record["id"])
        if record["prompt_sha256"] != match["prompt_sha256"]:
            raise SystemExit(f"Saved prompt for {record['id']} differs; refusing to resume.")
    if not todo:
        print(f"{precision}: all {len(rows)} items already saved.", flush=True)
        return
    free, total = torch.cuda.mem_get_info()
    print(f"{precision}: GPU free {free / 2**20:.0f} of {total / 2**20:.0f} MiB before load; "
          f"{len(todo)} items to run.", flush=True)
    start = time.perf_counter()
    model = load(precision)
    torch.cuda.synchronize()
    timing[precision] = {"load_seconds": round(time.perf_counter() - start, 1), "items": []}
    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(MODEL)
    eos = list(model.generation_config.eos_token_id)
    with raw_path.open("a", encoding="utf-8") as out:
        for n, row in enumerate(todo, 1):
            tokens, ended, seconds = generate(model, row, eos)
            text = hf_tok.decode(tokens, skip_special_tokens=True)
            record = dict(id=row["id"], precision=precision, prompt_sha256=row["prompt_sha256"],
                          prompt_tokens=len(row["ids"]), gold=row["gold"], output=text,
                          tokens=tokens, generated_tokens=len(tokens), ended_with_eos=ended,
                          seconds=round(seconds, 2), **grade(row, text, tokens, ended))
            out.write(json.dumps(record) + "\n")
            out.flush()
            timing[precision]["items"].append(dict(id=row["id"], prompt_tokens=len(row["ids"]),
                                                   generated_tokens=len(tokens),
                                                   seconds=round(seconds, 2)))
            print(f"  {precision} {n}/{len(todo)} {row['id']} gold {row['gold']} -> "
                  f"{record['flexible']} ({'ok' if record['correct_flexible'] else 'miss'}"
                  f"{', TRUNCATED' if record['truncated'] else ''}) {seconds:.1f}s "
                  f"{len(tokens)} tok", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**20
    timing[precision]["peak_allocated_mib"] = round(peak)
    del model
    release_gpu()


def report(rows, out):
    raw = {}
    for precision in PRECISIONS:
        records = [json.loads(l) for l in (out / f"raw-{precision}.jsonl")
                   .read_text(encoding="utf-8").splitlines()]
        raw[precision] = {r["id"]: r for r in records}
    ids = [r["id"] for r in rows]
    missing = {p: [i for i in ids if i not in raw[p]] for p in PRECISIONS}
    if any(missing.values()):
        raise SystemExit(f"Missing outputs: {missing}")
    for i in ids:
        if raw["nf4"][i]["prompt_sha256"] != raw["int8"][i]["prompt_sha256"]:
            raise SystemExit(f"Prompt differs between precisions for {i}")

    summary = {"items": len(ids), "max_new_tokens": MAX_NEW_TOKENS, "precisions": {},
               "paired": {}}
    for p in PRECISIONS:
        rs = [raw[p][i] for i in ids]
        summary["precisions"][p] = {
            "correct_flexible": sum(r["correct_flexible"] for r in rs),
            "correct_strict": sum(r["correct_strict"] for r in rs),
            "parse_failure_flexible": sum(r["parse_failure_flexible"] for r in rs),
            "parse_failure_strict": sum(r["parse_failure_strict"] for r in rs),
            "truncated": sum(r["truncated"] for r in rs)}
    for measure in ("correct_flexible", "correct_strict"):
        int8_only = [i for i in ids if raw["int8"][i][measure] and not raw["nf4"][i][measure]]
        nf4_only = [i for i in ids if raw["nf4"][i][measure] and not raw["int8"][i][measure]]
        summary["paired"][measure] = {
            "int8_right_nf4_wrong": int8_only, "nf4_right_int8_wrong": nf4_only,
            "mcnemar_exact_p": round(mcnemar(len(int8_only), len(nf4_only)), 4)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Everything a reviewer must look at: discordant on either measure, parse failures,
    # truncations, and strict/flexible disagreements (format rather than arithmetic).
    fields = ["id", "gold", "reason", "nf4_flexible", "nf4_strict", "nf4_truncated",
              "int8_flexible", "int8_strict", "int8_truncated", "nf4_output", "int8_output"]
    with (out / "review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in ids:
            a, b = raw["nf4"][i], raw["int8"][i]
            reasons = []
            if a["correct_flexible"] != b["correct_flexible"]:
                reasons.append("discordant_flexible")
            if a["correct_strict"] != b["correct_strict"]:
                reasons.append("discordant_strict")
            for p, r in (("nf4", a), ("int8", b)):
                if r["parse_failure_flexible"] or r["parse_failure_strict"]:
                    reasons.append(f"{p}_parse_failure")
                if r["truncated"]:
                    reasons.append(f"{p}_truncated")
                if r["correct_flexible"] != r["correct_strict"]:
                    reasons.append(f"{p}_strict_vs_flexible")
            if reasons:
                writer.writerow(dict(id=i, gold=a["gold"], reason=";".join(reasons),
                                     nf4_flexible=a["flexible"], nf4_strict=a["strict"],
                                     nf4_truncated=a["truncated"], int8_flexible=b["flexible"],
                                     int8_strict=b["strict"], int8_truncated=b["truncated"],
                                     nf4_output=a["output"], int8_output=b["output"]))
    for p, s in summary["precisions"].items():
        print(f"{p}: flexible {s['correct_flexible']}/{len(ids)}, strict {s['correct_strict']}/"
              f"{len(ids)}, parse failures {s['parse_failure_flexible']} (flexible) / "
              f"{s['parse_failure_strict']} (strict), truncated {s['truncated']}")
    for measure, s in summary["paired"].items():
        print(f"{measure}: 8-bit right/NF4 wrong {len(s['int8_right_nf4_wrong'])}, "
              f"NF4 right/8-bit wrong {len(s['nf4_right_int8_wrong'])}, "
              f"McNemar p {s['mcnemar_exact_p']}")
    print(f"Review list: {out / 'review.csv'}")


def screen(out, smoke, resume):
    items, problems = load_items()
    if problems:
        raise SystemExit(f"Gold parse problems: {problems[:10]}")
    split, _ = frozen_split(items)
    rows = selected(items, split, "discovery")
    if smoke:
        rows = rows[:smoke]
    out.mkdir(parents=True, exist_ok=resume)
    rows = prompt_rows(tokenizer(), rows)
    (out / "prompts.jsonl").write_text(
        "".join(json.dumps({k: r[k] for k in ("id", "gold", "prompt", "ids", "prompt_sha256")})
                + "\n" for r in rows), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({
        "mode": f"smoke-{smoke}" if smoke else "discovery", "split": str(manifest_path()),
        "dataset_sha256": split["dataset_sha256"], "model": str(MODEL),
        "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "instruction": INSTRUCTION,
        "template": "llama3"}, indent=2) + "\n", encoding="utf-8")
    timing = {}
    for precision in PRECISIONS:  # one model on the GPU at a time
        run_precision(precision, rows, out / f"raw-{precision}.jsonl", timing)
        (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    if smoke:
        estimate = {}
        for p, t in timing.items():
            if not t.get("items"):
                continue
            per_item = sum(i["seconds"] for i in t["items"]) / len(t["items"])
            tokens = sum(i["generated_tokens"] for i in t["items"])
            estimate[p] = {"seconds_per_item": round(per_item, 1),
                           "tokens_per_second": round(tokens / sum(i["seconds"] for i in t["items"]), 1),
                           "estimated_minutes_for_96": round((t["load_seconds"] + 96 * per_item) / 60, 1)}
        timing["estimate"] = estimate
        (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        print(f"Smoke estimate (from these {len(rows)} items only): {json.dumps(estimate)}")
    report(rows, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show", type=int, default=3, help="prompts to print in --dry-run")
    parser.add_argument("--smoke", type=int, default=0, help="time the first N discovery items")
    parser.add_argument("--out", type=Path, help="new result folder (GPU modes)")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run in an existing --out folder")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args.show)
        return
    if args.out is None:
        parser.error("--out is required unless --dry-run")
    screen(args.out, args.smoke, args.resume)


if __name__ == "__main__":
    main()
