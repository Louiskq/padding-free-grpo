"""Counts the real and padded tokens of the first batches the benchmark trains, in the trainer's order. Runs inside the
Halo image, on a CPU, after `compare.py data`. Rendering, tokenizing, ordering and padding are all Halo's own code.

Writes batches.json: per batch size, each batch's row lengths, its padded shape and the fingerprint that the
benchmark's recorder gives a batch, so the batches can be held to the ones a real run trained."""

import json
import os
from functools import partial
from pathlib import Path

import yaml
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.turn_markers import resolve_eos_token_ids
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler
from scripts.benchmarks.reference.recording import batch_digest
from scripts.training.grpo.offline import render_offline_grpo_row

ROW, SEQ, STEPS, BATCH_SIZES = "qwen3-4b-offline-grpo-1gpu", 6144, 100, (1, 8)


def main() -> None:
    config = yaml.safe_load(Path(f"scripts/benchmarks/reference/configs/{ROW}.yaml").read_text())
    model, revision = config["model_name_or_path"], config["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    data = Path(os.environ["REF_ROOT"], "data", ROW, f"s{SEQ}", "canonical.jsonl")
    groups = load_dataset("json", data_files=str(data), split="train")
    groups = groups.map(
        partial(render_offline_grpo_row, tokenizer=tokenizer, tools_field=None, reasoning_effort_field=None)
    )
    rows = groups.map(
        tokenize_offline_grpo_rows,
        batched=True,
        batch_size=32,
        with_indices=True,
        remove_columns=groups.column_names,
        fn_kwargs={
            "processing_class": tokenizer,
            "max_prompt_length": config["max_prompt_length"],
            "max_completion_length": SEQ,
            "advantage_method": "quantile_norm",
            "best_completion_emphasis": 0.0,
            "eos_token_ids": resolve_eos_token_ids(
                tokenizer,
                AutoConfig.from_pretrained(model, revision=revision),
                GenerationConfig.from_pretrained(model, revision=revision),
            ),
        },
    )
    order = list(MultiGroupSampler(rows["group_id"], rank=0, world_size=1, shuffle=True, seed=config["data_seed"]))
    collate = OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)
    result = {}
    for size in BATCH_SIZES:
        result[str(size)] = batches = []
        for step in range(STEPS):
            batch = collate([rows[i] for i in order[step * size : (step + 1) * size]])
            prompts, completions = batch["prompt_attention_mask"], batch["completion_attention_mask"]
            batches.append(
                {
                    "prompt_lengths": prompts.sum(1).tolist(),
                    "completion_lengths": completions.sum(1).tolist(),
                    "prompt_width": prompts.size(1),
                    "completion_width": completions.size(1),
                    "digest": batch_digest(batch),
                }
            )
    Path(os.environ["OUT"], "batches.json").write_text(json.dumps(result))
    print("wrote", {size: len(batches) for size, batches in result.items()})


if __name__ == "__main__":
    main()
