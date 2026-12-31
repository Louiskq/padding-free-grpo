"""Splits the GPU time of a profile by part of the model and by phase of the step.

    python gate3/breakdown.py <light trace> <stack trace> <output json>

The "stack" trace says what each GPU job belongs to: the Python module running when the job was sent. A backward job has
no module, so it takes the module of the forward operation it undoes, which shares its sequence number. The "light" trace
says how long the job took. Both hold the same jobs in the same order, which is checked by name before they are paired.
"""

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

GPU = ("kernel", "gpu_memcpy", "gpu_memset")
MODULES = {
    "Qwen3Attention": "attention",
    "LigerSwiGLUMLP": "mlp",
    "Qwen3RotaryEmbedding": "other model work",
    "Embedding": "other model work",
}


def load(path: str) -> list[dict]:
    events = [e for e in json.load(gzip.open(path))["traceEvents"] if e.get("ph") == "X"]
    return sorted(events, key=lambda e: (e["ts"], -e["dur"]))


def gpu_jobs(events: list[dict]) -> list[dict]:
    return [e for e in events if e.get("cat") in GPU]


def stacks_at(events: list[dict], wanted: list[tuple[float, object]]) -> dict[object, list[dict]]:
    """For each ``(time, key)``, the events of one thread that are open at that time, outermost first."""
    result, open_events, i = {}, [], 0
    for time, key in sorted(wanted, key=lambda w: w[0]):
        while i < len(events) and events[i]["ts"] <= time:
            while open_events and open_events[-1]["ts"] + open_events[-1]["dur"] <= events[i]["ts"]:
                open_events.pop()
            open_events.append(events[i])
            i += 1
        result[key] = [e for e in open_events if e["ts"] + e["dur"] >= time]
    return result


def module_part(stack: list[dict]) -> str | None:
    names = [e["name"].removeprefix("nn.Module: ").rsplit("_", 1)[0] for e in stack if e["name"].startswith("nn.Module")]
    if not names:
        return None
    for name in names:
        if name in MODULES:
            return MODULES[name]
    # The only Linear outside attention and the MLP is the output layer.
    return "output layer" if names[-1] == "Linear" else "other model work"


def classify(events: list[dict]) -> list[tuple[str, str]]:
    """``(part, phase)`` of every GPU job, in GPU order."""
    threads = defaultdict(list)
    for e in events:
        if e.get("cat") in ("cpu_op", "python_function", "user_annotation"):
            threads[e["tid"]].append(e)
    main = next(e["tid"] for e in events if e["name"].startswith("ProfilerStep") and e["cat"] == "user_annotation")
    sent = {e["args"]["correlation"]: e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")}
    jobs = gpu_jobs(events)

    wanted = defaultdict(list)
    for index, job in enumerate(jobs):
        call = sent[job["args"]["correlation"]]
        wanted[call["tid"]].append((call["ts"], index))
    forward_ops = [e for e in threads[main] if e["cat"] == "cpu_op" and "Sequence number" in e.get("args", {})]
    op_stacks = stacks_at(threads[main], [(e["ts"], i) for i, e in enumerate(forward_ops)])
    # The innermost operation to use a number is the one the backward step undoes; numbers rise through the run.
    part_of_sequence = {e["args"]["Sequence number"]: outside_model(op_stacks[i]) for i, e in enumerate(forward_ops)}

    labels: list[tuple[str, str]] = [("", "")] * len(jobs)
    for thread, times in wanted.items():
        for index, stack in stacks_at(threads[thread], times).items():
            if thread == main:
                part = outside_model(stack)
                labels[index] = (part, part if part in ("optimizer", "gradient clipping") else "forward")
            elif part := module_part(stack):
                labels[index] = (part, "recomputation")
            else:
                numbers = [e["args"]["Sequence number"] for e in stack if "evaluate_function" in e["name"]]
                known = [part_of_sequence[n] for n in numbers if n in part_of_sequence]
                labels[index] = (known[-1] if known else "unlabelled", "backward")
    return labels


def outside_model(stack: list[dict]) -> str:
    if part := module_part(stack):
        return part
    names = " ".join(e["name"] for e in stack)
    if "Optimizer.step" in names:
        return "optimizer"
    if "clip_grad" in names or "get_total_norm" in names:
        return "gradient clipping"
    if "compute_loss" in names:
        return "log-probabilities and loss"
    return "other"


def busy_seconds(jobs: list[dict], start: float, end: float) -> float:
    busy, reached = 0.0, start
    for job in jobs:
        a, b = max(job["ts"], reached), min(job["ts"] + job["dur"], end)
        busy, reached = busy + max(0.0, b - a), max(reached, b)
    return busy / 1e6


def main() -> None:
    light, stack = load(sys.argv[1]), load(sys.argv[2])
    jobs, labels = gpu_jobs(light), classify(stack)
    if [j["name"] for j in jobs] != [j["name"] for j in gpu_jobs(stack)]:
        raise SystemExit("the two traces do not hold the same GPU jobs in the same order")
    table: Counter = Counter()
    for job, label in zip(jobs, labels, strict=True):
        table[label] += job["dur"] / 1e3
    total = sum(table.values())
    first, last = jobs[0]["ts"], max(j["ts"] + j["dur"] for j in jobs)
    result = {
        "gpu_ms_all_steps": total,
        "gpu_busy_share": busy_seconds(jobs, first, last) / ((last - first) / 1e6),
        "by_part": {},
        "by_phase": {},
        "by_part_and_phase_ms": {f"{part} | {phase}": round(ms, 2) for (part, phase), ms in table.most_common()},
    }
    for axis, key in enumerate(("by_part", "by_phase")):
        sums: Counter = Counter()
        for label, ms in table.items():
            sums[label[axis]] += ms / total
        result[key] = {name: round(share, 4) for name, share in sums.most_common()}
    Path(sys.argv[3]).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
