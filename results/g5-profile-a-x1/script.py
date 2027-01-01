"""Profiles training steps 7 to 9 of the benchmark row at batch size $BATCH (8 by default) with Halo's own profiler, outside the benchmark.
Runs inside the Halo image on a GPU, after `compare.py data`.

Two launches of the same steps, because recording costs CPU time:
  light  CPU operations and GPU kernels. Close to real timing, so the times come from this one.
  stack  also every Python call, so each kernel can be traced to attention, the MLP and so on. Slower on the CPU.
"""

import functools
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROW, SEQ, BATCH = "qwen3-4b-offline-grpo-1gpu", 6144, int(os.environ.get("BATCH", "8"))
SCRIPT = "scripts/training/grpo/offline.py"


def train(variant: str, config: str) -> None:
    from halo.callbacks import factory

    # enable_torch_profiler has no setting for these three, so they are fixed here rather than in Halo's code.
    factory.TorchProfilerCallback = functools.partial(
        factory.TorchProfilerCallback,
        with_stack=variant == "stack",
        profile_memory=False,
        export_memory_timeline=False,
        label=variant,
    )
    sys.argv = [SCRIPT, config]
    runpy.run_path(SCRIPT, run_name="__main__")


def main() -> None:
    from scripts.benchmarks.reference.launching import render_config

    out, template = Path(os.environ["OUT"]), Path(f"scripts/benchmarks/reference/configs/{ROW}.yaml").read_text()
    data = Path(os.environ["REF_ROOT"], "data", ROW, f"s{SEQ}", "canonical.jsonl")
    for variant in os.environ.get("VARIANTS", "light stack").split():
        run = out / variant
        run.mkdir()
        values = {"REF_SEQ": SEQ, "REF_BATCH": BATCH, "REF_STEPS": 10, "REF_DATA": data, "REF_OUTPUT_DIR": run / "output"}
        profiler = f"\nenable_torch_profiler: true\nprofiler_output_dir: {run}\nprofiler_wait: 5\nprofiler_warmup: 1\nprofiler_active: 3\n"
        config = run / "config.yaml"
        config.write_text(render_config(template, values) + profiler)
        with (run / "launch.log").open("w") as log:
            command = [sys.executable, __file__, variant, str(config)]
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{variant}: exit {code}, files {sorted(p.name for p in run.iterdir())}", flush=True)
        if code:
            raise SystemExit((run / "launch.log").read_text()[-3000:])


if __name__ == "__main__":
    train(*sys.argv[1:]) if len(sys.argv) > 1 else main()
