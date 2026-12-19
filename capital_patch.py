"""Trace where a single activation swap changes a capital-city prediction."""

import argparse
import csv
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "long-context"))
from kv_compress import load_model

ORIGINAL_PAIR = (("France", "Paris"), ("Italy", "Rome"))
ADDITIONAL_PAIRS = (
    (("Germany", "Berlin"), ("Poland", "Warsaw")),
    (("Japan", "Tokyo"), ("China", "Beijing")),
    (("Portugal", "Lisbon"), ("Spain", "Madrid")),
)


@torch.inference_mode()
def measure(tokenizer, model, source, recipient, template):
    source_country, source_city = source
    recipient_country, recipient_city = recipient
    source_tokens, recipient_tokens = [
        tokenizer.encode(template.format(country=country)) for country in (source_country, recipient_country)
    ]
    changes = [i for i, (a, b) in enumerate(zip(source_tokens, recipient_tokens)) if a != b]
    if len(source_tokens) != len(recipient_tokens) or len(changes) != 1 or changes[0] == len(source_tokens) - 1:
        raise ValueError("Expected aligned prompts differing in one nonfinal token")
    cities = [tokenizer.encode(" " + city, add_special_tokens=False) for city in (source_city, recipient_city)]
    if any(len(city) != 1 for city in cities):
        raise ValueError("Expected single-token city answers")
    source_city_id, recipient_city_id = (city[0] for city in cities)
    positions = {"country": changes[0], "last": len(source_tokens) - 1}
    layers = model.model.layers
    source_ids, recipient_ids = [
        torch.tensor([ids], device=model.device) for ids in (source_tokens, recipient_tokens)
    ]
    captured = {}

    def margin(ids):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        difference = logits[source_city_id] - logits[recipient_city_id]
        return difference.item(), tokenizer.decode([logits.argmax().item()])

    def capture(index):
        def hook(_module, _inputs, output):
            captured[index] = output[:, list(positions.values()), :].clone()
        return hook

    handles = [layer.register_forward_hook(capture(index)) for index, layer in enumerate(layers)]
    try:
        clean, clean_top = margin(source_ids)
    finally:
        for handle in handles:
            handle.remove()

    base, base_top = margin(recipient_ids)
    print(f"{source_country} baseline: top={clean_top!r}, {source_city} minus {recipient_city}={clean:.2f}", flush=True)
    print(f"{recipient_country} baseline: top={base_top!r}, {source_city} minus {recipient_city}={base:.2f}", flush=True)
    if not (clean > 0 > base and clean_top.strip() == source_city and base_top.strip() == recipient_city):
        raise ValueError("Baseline did not predict both expected capital tokens")

    rows = []
    for index, layer in enumerate(layers):
        for column, (label, position) in enumerate(positions.items()):
            donor = captured[index][:, column, :]

            def patch(_module, _inputs, output):
                patched = output.clone()
                patched[:, position, :] = donor
                return patched

            handle = layer.register_forward_hook(patch)
            try:
                score, top = margin(recipient_ids)
            finally:
                handle.remove()
            rows.append(dict(template=template, source_country=source_country, recipient_country=recipient_country,
                             source_city=source_city, recipient_city=recipient_city,
                             block=index + 1, position=label, top_token=top,
                             logit_margin=score, recipient_baseline=base, source_baseline=clean,
                             recovered_fraction=(score - base) / (clean - base)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for patch.csv")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--more-pairs", action="store_true", help="run three additional country pairs")
    mode.add_argument("--reworded", action="store_true", help="run all four pairs with alternate wording")
    args = parser.parse_args()
    model_path = ROOT / "models" / "Llama-3.2-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = load_model(model_path)
    rows = []
    pairs = ADDITIONAL_PAIRS if args.more_pairs else (ORIGINAL_PAIR,)
    template = "The capital of {country} is"
    if args.reworded:
        pairs = (ORIGINAL_PAIR, *ADDITIONAL_PAIRS)
        template = "In {country}, the capital city is"
    for source, recipient in pairs:
        try:
            pair_rows = measure(tokenizer, model, source, recipient, template)
        except ValueError as error:
            if len(pairs) == 1:
                raise
            print(f"Skipped {source[0]} to {recipient[0]}: {error}", flush=True)
            continue
        rows.extend(pair_rows)
        for position in ("country", "last"):
            subset = [row for row in pair_rows if row["position"] == position]
            first = next((row["block"] for row in subset if row["top_token"].strip() == source[1]), None)
            best = max(subset, key=lambda row: row["recovered_fraction"])
            print(f"{source[0]} to {recipient[0]}, {position}: first {source[1]} at block {first}; "
                  f"strongest block {best['block']}, recovered {best['recovered_fraction']:.1%}", flush=True)
    if not rows:
        raise SystemExit("No pair passed the tokenization and baseline checks.")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "patch.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
