"""Screen labeled answers for NF4 regressions and test a one-block weight repair."""

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import bitsandbytes as bnb
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "long-context"))
from context_study import TEMPLATES, retrieval_questions, score
from kv_compress import load_model

MODEL = ROOT / "models" / "Llama-3.2-3B-Instruct"
DATASET = ROOT / "long-context" / "assets" / "squad-dev-v1.1.json"
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def prompts(tokenizer, count=12):
    articles = json.loads(DATASET.read_text(encoding="utf-8"))["data"]
    selected, _ = retrieval_questions(articles, 48)
    begin, end = TEMPLATES["llama3"]
    rows = []
    for case, (_, paragraph, qa) in enumerate(selected[:count]):
        prompt = (begin + "Read the Wikipedia passage below.\n\n" + paragraph["context"] +
                  "\n\nAnswer with the shortest exact phrase from the passage. Write only the answer.\nQuestion: " +
                  qa["question"] + end)
        rows.append(dict(case=case, squad_id=qa["id"], question=qa["question"], prompt=prompt,
                         ids=tokenizer.encode(prompt, add_special_tokens=False),
                         gold=[item["text"] for item in qa["answers"]]))
    return rows


@torch.inference_mode()
def evaluate(model, tokenizer, cases):
    results = []
    for case in cases:
        ids = torch.tensor([case["ids"]], device=model.device)
        generated = model.generate(ids, attention_mask=torch.ones_like(ids),
                                   max_new_tokens=24, do_sample=False, temperature=None,
                                   top_k=None, top_p=None, pad_token_id=tokenizer.eos_token_id)
        tokens = generated[0, ids.shape[1]:].tolist()
        answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        results.append(dict(case=case["case"], answer=answer, tokens=tokens, **score(answer, case["gold"])))
    return results


def first_divergence(nf4, int8):
    for index, (bad, good) in enumerate(zip(nf4, int8)):
        if bad != good:
            return int8[:index], bad, good
    raise RuntimeError("Different scores without a divergent generated token")


@torch.inference_mode()
def capture_donors(model, ids, blocks):
    donors = {}

    def capture(block):
        def hook(_module, _inputs, output):
            donors[block] = output[:, -1, :].detach().cpu()
        return hook

    handles = [model.model.layers[block].register_forward_hook(capture(block)) for block in blocks]
    try:
        model(input_ids=torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    if len(donors) != len(blocks):
        raise RuntimeError("Missing donor activations")
    return donors


@torch.inference_mode()
def scan(model, ids, bad, good, donors):
    input_ids = torch.tensor([ids], device=model.device)

    def margin():
        logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return (logits[good] - logits[bad]).item()

    baseline = margin()
    rows = []
    for index, donor in donors.items():
        def patch(_module, _inputs, output):
            patched = output.clone()
            patched[:, -1, :] = donor.to(device=output.device, dtype=output.dtype)
            return patched

        handle = model.model.layers[index].register_forward_hook(patch)
        try:
            rows.append(dict(block=index + 1, margin=margin(), original_margin=baseline))
        finally:
            handle.remove()
    return rows


def mixed_config(index):
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.bfloat16,
                              llm_int8_skip_modules=["lm_head", rf"^model\.layers\.{index}(?:\.|$)"])


def verify_weights(model, promoted=None):
    """Verify the precision actually loaded, and count the promoted projection bytes."""
    promoted_bytes = 0
    for index, block in enumerate(model.model.layers):
        for path in PROJECTIONS:
            module = block.get_submodule(path)
            if index == promoted:
                if type(module) is not torch.nn.Linear or module.weight.dtype != torch.bfloat16:
                    raise RuntimeError(f"Block {index + 1} projection {path} is not ordinary bf16")
                promoted_bytes += module.weight.numel() * module.weight.element_size()
            elif not isinstance(module, bnb.nn.Linear4bit):
                raise RuntimeError(f"Block {index + 1} projection {path} is not 4-bit")
    return promoted_bytes


def release_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    # Reset the inference allocation limit before the next weight load.
    torch.cuda.set_per_process_memory_fraction(1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--screen-all", action="store_true",
                        help="score the original 48 questions without attempting a repair")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "precision-repair.json"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    cases = prompts(tokenizer, 48 if args.screen_all else 12)
    count = len(cases)
    report = {"cases": cases}
    start = time.perf_counter()

    def save():
        report["elapsed_seconds"] = round(time.perf_counter() - start, 1)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Scoring NF4 on {count} prompts.", flush=True)
    model = load_model(MODEL)
    verify_weights(model)
    report["nf4"] = nf4 = evaluate(model, tokenizer, cases)
    save()
    del model
    release_gpu()

    print("Scoring 8-bit on the same prompts.", flush=True)
    model = load_model(MODEL, BitsAndBytesConfig(load_in_8bit=True))
    if not all(isinstance(block.self_attn.q_proj, bnb.nn.Linear8bitLt) for block in model.model.layers):
        raise RuntimeError("8-bit reference did not load 8-bit attention projections")
    report["int8"] = int8 = evaluate(model, tokenizer, cases)
    regressions = [i for i in range(len(cases)) if int8[i]["contains"] and not nf4[i]["contains"]]
    report["regression_cases"] = regressions
    report["reverse_cases"] = [i for i in range(count) if nf4[i]["contains"] and not int8[i]["contains"]]
    save()
    print(f"NF4 contains {sum(r['contains'] for r in nf4)}/{count}; "
          f"8-bit {sum(r['contains'] for r in int8)}/{count}; regression cases: {regressions}; "
          f"reverse cases: {report['reverse_cases']}", flush=True)
    if args.screen_all or not regressions:
        return

    index = regressions[0]
    case = cases[index]
    print(f"Case {index}, gold={case['gold']!r}, NF4={nf4[index]['answer']!r}, "
          f"8-bit={int8[index]['answer']!r}", flush=True)
    prefix, bad, good = first_divergence(nf4[index]["tokens"], int8[index]["tokens"])
    context = case["ids"] + prefix
    last = len(model.model.layers) - 1
    donors = capture_donors(model, context, range(0, last, 4))
    del model
    release_gpu()

    model = load_model(MODEL)
    report["scan"] = scan(model, context, bad, good, donors)
    winner = max(report["scan"], key=lambda row: row["margin"])
    candidate = winner["block"] - 1
    report["repair_case"] = case["case"]
    report["divergence"] = dict(shared_generated_tokens=len(prefix), nf4_token=bad, int8_token=good)
    save()
    del model
    release_gpu()

    repaired = {}
    report["repairs"] = repaired
    for label, block in (("candidate", candidate), ("last_block", last)):
        print(f"Testing {label} block {block + 1} in bf16.", flush=True)
        model = load_model(MODEL, mixed_config(block))
        weight_bytes = verify_weights(model, block)
        repaired[label] = dict(block=block + 1, promoted_weight_bytes=weight_bytes,
                               results=evaluate(model, tokenizer, cases))
        save()
        del model
        release_gpu()

    if repaired["candidate"]["promoted_weight_bytes"] != repaired["last_block"]["promoted_weight_bytes"]:
        raise RuntimeError("One-block variants have unequal promoted weight storage")
    for label, variant in repaired.items():
        results = variant["results"]
        new_misses = [r["case"] for r, base in zip(results, nf4) if base["contains"] and not r["contains"]]
        variant.update(target_correct=results[index]["contains"], new_misses=new_misses)
        print(f"{label}: target answer={results[index]['answer']!r}; "
              f"contains={results[index]['contains']}; new misses={new_misses}", flush=True)
    save()


if __name__ == "__main__":
    main()
