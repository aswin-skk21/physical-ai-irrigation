# Irrigation continued pretraining

Run next-token training starting from an existing base checkpoint. This stage adapts the model to irrigation-domain text. It does not teach an irrigation decision policy. The script reports validation loss before and after the run and records model revision, corpus hashes and training settings alongside the checkpoint.

## Local base models

These are downloadable checkpoints for training on your own hardware.

| Base checkpoint | Role |
| --- | --- |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | Default first run. Small enough to keep the initial full-weight GPU experiment manageable. Apache 2.0. |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | Smaller alternative when iteration speed is the priority. Apache 2.0. |
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | Same-family larger comparison once the corpus and compute budget justify it. Apache 2.0. |
| [OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B) | Alternative when access to upstream training artifacts matters for research reproducibility. See the model card for resources and license. |

Use model weights and tokenizer in Transformers format. Pin the upstream checkpoint commit with `--revision`, or stage that snapshot on shared storage and use `--model /path/to/snapshot --local-files-only`. GPU availability and CUDA-compatible PyTorch depend on the cluster environment. The command defaults to eight optimizer steps for the smoke run. Enable `--bf16` on a compatible GPU.

## Smoke corpus

The checked-in Urbana corpus contains 38 simulated maize observations from 2018 and 2022 for training and 19 from 2023 for validation. It contains observation text and provenance groups. The 2024 test season, candidate outcomes, preferred actions, and preference pairs are excluded. The tiny corpus checks the mechanics and cannot establish meaningful domain adaptation.

Run from the repository root:

```bash
python -m scripts.pretrain_language_model \
  --train pretraining/urbana/train.jsonl \
  --validation pretraining/urbana/validation.jsonl --validate-only
```

On a cluster GPU node, install the cluster-approved CUDA build of PyTorch and then install the remaining requirements:

```bash
python -m pip install -r requirements-pretraining.txt
python -m scripts.pretrain_language_model \
  --train pretraining/urbana/train.jsonl \
  --validation pretraining/urbana/validation.jsonl \
  --model Qwen/Qwen3-0.6B-Base --output data/pretraining/urbana-smoke
```

To rebuild the checked-in corpus from a completed local pilot, run:

```bash
python -m scripts.export_urbana_pretraining \
  --pilot data/urbana-maize-pilot --output data/urbana-pretraining-export
```

For a research run, collect a larger licensed corpus of irrigation guidance, crop-model documentation, and representative simulator observations. Each JSONL record must contain a `group` identifying its source or season and a `text` document. Split by source or season before tokenization. Keep a held-out general-text set if you want to measure whether domain adaptation degrades general language modeling. Capture the cluster package versions with the run.
