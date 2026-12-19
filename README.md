# ai-microscope

Small interpretability and quantization experiments on Llama 3.2 3B, run on a 6 GB laptop GPU.

Two questions:

1. Where inside the model does a factual answer get decided?
2. What does 4-bit (NF4) quantization change compared with 8-bit, on the same questions?

## Activation patching

`capital_patch.py` runs the model on "France ... capital" and on "Italy ... capital", then copies one block's activation from the first run into the second and checks whether the answer switches from Rome to Paris. It does this for every block, at the country token and at the final token.

Patching the country token switches the answer from block 1 onwards. Patching the final token only switches it from blocks 16 to 18. The pattern held for four country pairs and two prompt wordings (224 interventions).

| Pair | Country token | Final token (original / reworded prompt) |
|---|---:|---:|
| France to Italy | 1 | 16 / 18 |
| Germany to Poland | 1 | 16 / 17 |
| Japan to China | 1 | 16 / 18 |
| Portugal to Spain | 1 | 18 / 18 |

This is a known result (see ROME and Geva et al.). I reproduced it to have a working tool for the quantization work.

## NF4 vs int8

`precision_workloads.py` compares NF4 and int8 on GSM8K math problems, with the items split into a discovery set and a held-out set in advance. On a 24-item first pass:

| | Correct, lenient parsing | Correct, strict format |
|---|---:|---:|
| NF4 | 21/24 | 0/24 |
| int8 | 20/24 | 3/24 |

No real accuracy difference at this size (McNemar p = 1.0). The difference is in answer formatting, which matters if something downstream parses the output strictly.

`precision_repair.py` screens SQuAD answers for ones NF4 gets wrong and int8 gets right, then tests whether restoring a single block to higher precision fixes them.

## Running it

These scripts import helpers from [long-context](https://github.com/Gokul0912/long-context), so clone both into the same folder and put the model next to them:

```
long-context/
ai-microscope/
models/Llama-3.2-3B-Instruct/
```

```powershell
python -B capital_patch.py
python -B precision_workloads.py --dry-run    # checks data and splits, no GPU
python -B precision_workloads.py --smoke 24
python -B precision_repair.py
```

Needs `torch`, `transformers`, `bitsandbytes` and access to the Llama 3.2 3B Instruct checkpoint on Hugging Face.

## References

- Meng et al., Locating and Editing Factual Associations in GPT (ROME), 2022
- Geva et al., Dissecting Recall of Factual Associations, 2023
- Zhang and Nanda, Towards Best Practices of Activation Patching, 2024
- Dettmers et al., LLM.int8() (2022) and QLoRA (2023)

Code is MIT licensed. GSM8K is MIT licensed by OpenAI. Llama 3.2 is under Meta's community license.
