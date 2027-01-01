"""Which half of A to B moves the loss? Version A's code for 10 steps, with one setting changed at a time.
Launches share the GPU, so their speeds mean nothing. Runs inside the Halo image, from a checkout of version A."""

import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.benchmarks.reference.launching import launch_command, launch_env, render_config
from scripts.benchmarks.reference.rows import Point, load_rows

CHANGES = {"attention": "--attn_implementation=flash_attention_3", "scoring": "--use_chunked_grpo_logprobs=true"}
out, tree = Path(os.environ["OUT"]), Path.cwd()
row = load_rows()["qwen3-4b-offline-grpo-1gpu"]


def start(change: str, batch: int):
    run = out / f"{change}-x{batch}"
    run.mkdir()
    env = launch_env(Path(os.environ["REF_ROOT"]), row, Point(6144, batch), 10, run)
    config = run / "config.yaml"
    config.write_text(render_config((tree / row["config"]).read_text(), env))
    variables = os.environ | row["env"] | env | {"HF_DATASETS_CACHE": str(run / "datasets-cache")}
    command = launch_command(row, tree, config, [CHANGES[change]])
    log = (run / "launch.log").open("w")
    return run, subprocess.Popen(command, cwd=tree, env=variables, stdout=log, stderr=subprocess.STDOUT)


failed = False
# Two at a time: the full-logits runs may need more memory than the fp32 ones.
for batch in (8, 1):
    for run, process in [start(change, batch) for change in CHANGES]:
        code = process.wait()
        log = (run / "launch.log").read_text()
        print(run.name, "exit", code, [line.split(" - ")[-1] for line in log.splitlines() if "  Attention:" in line])
        if code:
            failed = True
            print(log[-2500:])
            continue
        losses = json.loads((run / "recording.json").read_text())["losses"]
        print("  losses", [round(x, 4) for x in losses], "mean", round(sum(losses) / len(losses), 4), flush=True)
sys.exit(failed)
