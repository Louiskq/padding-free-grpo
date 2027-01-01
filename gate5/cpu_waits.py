"""Who makes the CPU wait for the GPU? Counts cudaStreamSynchronize calls in a "stack" trace by the Python code that
made them, and lists the Python functions with the most calls that launch GPU jobs.

    python gate5/cpu_waits.py <stack trace>
"""

import gzip
import json
import sys
from collections import Counter, defaultdict

events = [e for e in json.load(gzip.open(sys.argv[1]))["traceEvents"] if e.get("ph") == "X"]
threads = defaultdict(list)
for event in events:
    if event.get("cat") in ("python_function", "cpu_op", "cuda_runtime"):
        threads[event["tid"]].append(event)
calls, spent, launches = Counter(), Counter(), Counter()
for thread in threads.values():
    opened = []
    for event in sorted(thread, key=lambda e: (e["ts"], -e["dur"])):
        while opened and opened[-1]["ts"] + opened[-1]["dur"] <= event["ts"]:
            opened.pop()
        if event["cat"] == "cuda_runtime":
            frames = [e["name"] for e in opened if e["cat"] == "python_function" and ".py(" in e["name"]]
            where = " < ".join(name.split("dist-packages/")[-1] for name in reversed(frames[-3:])) or "backward (C++)"
            if event["name"] == "cudaStreamSynchronize":
                calls[where] += 1
                spent[where] += event["dur"] / 1e3
            elif event["name"] == "cudaLaunchKernel":
                launches[where] += 1
        else:
            opened.append(event)
print(f"waits: {sum(calls.values())}, {sum(spent.values()):.0f} ms over the recording")
for where, count in calls.most_common(6):
    print(f"  {count:5} {spent[where]:7.1f} ms  {where}")
print(f"launches: {sum(launches.values())}")
for where, count in launches.most_common(8):
    print(f"  {count:5}  {where}")
