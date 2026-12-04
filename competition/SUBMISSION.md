# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@Droptops`
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

Work in progress: targeting Halo 1.3.0's official `mistral-small-4-data-processing-cpu16` reference row (`100,000` FineWeb-Edu rows, `mistralai/Mistral-Small-4-119B-2603` tokenizer, `HALO_DATASET_NUM_PROC=16`) to maximize end-to-end preparation throughput (tokenization, chat/text formatting, packing, and Arrow/Parquet serialization) while passing `compare.py run`'s strict `batch_digests` bit-exact equivalence and CPU-time fairness checks.

## Result

Work in progress (no scored runs yet; all result fields in `competition/submission.yaml` remain unset until `compare.py run` and `compare.py report` produce committed `result.json` outputs).

## How to reproduce

```bash
# Pending final compare.py measure command
```

Target hardware: 16 CPU cores (measured on 1× H200 host inside `public.ecr.aws/whitecircle/halo:hopper`).

## What it builds on

Nothing (pending final list).

## Limits

Work in progress.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
