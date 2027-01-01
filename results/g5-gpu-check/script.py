"""The cheap GPU check before any timing. Runs inside the Halo image on one H200, from a checkout of version C.

  losses     versions B and C train 10 steps at both points through the benchmark's own recorder.
  isolation  version C's packed scorer on the first real batch of 8: does changing answer 0 move any other answer?

Launches share the GPU, so their speeds mean nothing and are not reported.
"""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROW = "qwen3-4b-offline-grpo-1gpu"
SCRIPT = "scripts/training/grpo/offline.py"
STEPS = 10
# Version A's first loss, the same in all 8 Gate 0 launches at each point.
BASE_STEP1 = {8: 0.114651, 1: 0.872188}


def isolation(config: str, result: str) -> None:
    import torch

    from halo.trainers.grpo import logprob_scoring as scoring

    original, build = scoring.LogprobScoringMixin._packed_logps, scoring.build_packed_rows

    def without_restarts(*args):
        rows = build(*args)
        positions = torch.arange(rows.position_ids.size(1), device=rows.position_ids.device).unsqueeze(0)
        return rows._replace(position_ids=positions, kwargs={})

    def check(self, model, ids, mask, width, entropy, head):
        def score(row_ids, row_mask=mask):
            with torch.no_grad(), self._scoring_with_row_spans(scoring.dense_row_spans(row_mask, width)):
                return original(self, model, row_ids, row_mask, width, False, head)[0].float()

        real = mask[:, -width:].bool()
        others = real.clone()
        others[0] = False
        changed = ids.clone()
        answer = changed[0, -width:]
        answer[real[0]] = answer[real[0]].flip(0)

        def gap(a, b, where):
            difference = (a - b).abs()[where]
            return {"max": difference.max().item(), "mean": difference.mean().item()}

        packed = score(ids)
        alone = torch.cat([score(ids[i : i + 1], mask[i : i + 1]) for i in range(ids.size(0))])
        report = {
            "attention": model.config._attn_implementation,
            "rows": ids.size(0),
            "answer_tokens": real.sum(1).tolist(),
            "tokens_changed_in_answer_0": int((changed != ids).sum()),
            "same_batch_twice": gap(packed, score(ids), real),
            "answer_0_changed__answer_0": gap(packed, score(changed), real & ~others),
            "answer_0_changed__other_answers": gap(packed, score(changed), others),
            "packed_vs_each_row_alone": gap(packed, alone, real),
        }
        scoring.build_packed_rows = without_restarts
        report["restarts_removed__other_answers"] = gap(score(ids), score(changed), others)
        Path(result).write_text(json.dumps(report, indent=1))
        sys.stdout.flush()
        os._exit(0)

    scoring.LogprobScoringMixin._packed_logps = check
    sys.argv = [SCRIPT, config]
    runpy.run_path(SCRIPT, run_name="__main__")


def main() -> None:
    from scripts.benchmarks.reference.launching import launch_command, launch_env, render_config
    from scripts.benchmarks.reference.rows import Point, load_rows

    out, root = Path(os.environ["OUT"]), Path(os.environ["REF_ROOT"])
    here, other = Path.cwd(), Path("/root/halo-b")
    subprocess.run(["git", "worktree", "add", "--detach", str(other), os.environ["COMMIT_B"]], check=True)
    row = load_rows()[ROW]
    template = (here / row["config"]).read_text()

    def start(name: str, tree: Path, batch: int, isolated: bool = False):
        run = out / name
        run.mkdir()
        env = launch_env(root, row, Point(6144, batch), STEPS, run)
        config = run / "config.yaml"
        config.write_text(render_config(template, env))
        command = launch_command(row, tree, config)
        if isolated:
            command = [sys.executable, __file__, str(config), str(run / "isolation.json")]
        variables = os.environ | row["env"] | env
        variables |= {"PYTHONPATH": str(tree), "HF_DATASETS_CACHE": str(run / "datasets-cache")}
        log = (run / "launch.log").open("w")
        return name, env, subprocess.Popen(command, cwd=tree, env=variables, stdout=log, stderr=subprocess.STDOUT)

    def finish(started) -> None:
        for name, env, process in started:
            code = process.wait()
            print(f"{name}: exit {code}", flush=True)
            if code:
                failed.append(name)
                print((out / name / "launch.log").read_text()[-2500:], flush=True)

    failed: list[str] = []
    # At most three at once: each needs about 32 GiB of the 141, and more while loading.
    finish([start("b-x8", other, 8), start("c-x8", here, 8), start("isolation", here, 8, isolated=True)])
    finish([start("b-x1", other, 1), start("c-x1", here, 1)])

    summary = {}
    for batch, base in BASE_STEP1.items():
        for side in "bc":
            files = list((out / f"{side}-x{batch}").glob("*.json"))
            if not files:
                continue
            losses = json.loads(files[0].read_text())["losses"]
            band = 0.01 * abs(base)
            summary[f"{side}-x{batch}"] = {
                "step1_loss": losses[0],
                "base": base,
                "off_by_percent": round(100 * (losses[0] - base) / base, 3),
                "within_1_percent": abs(losses[0] - base) <= band,
            }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if (report := out / "isolation" / "isolation.json").exists():
        print(report.read_text())
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    isolation(*sys.argv[1:]) if len(sys.argv) > 1 else main()
