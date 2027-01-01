#!/usr/bin/env bash
# Measures packing alone (version B to version C) at 6144 tokens and batch 8 on one Modal H200: about 15 minutes, $1.50.
# Needs git, and the modal command line signed in to your own account (`pip install modal && modal setup`).
set -euo pipefail
cd "$(dirname "$0")"
BASE=61339153159e4bb621c1c86f11e5e403e6f1652c
TREE=fe36d7d179b7fbe98b9ea3f76cc879cebb678a19

if [ ! -d work/halo ]; then
  git clone --quiet --branch competition https://github.com/whitecircle/halo.git work/halo
  git -C work/halo checkout --quiet --detach "$BASE"
  git -C work/halo -c user.name=reproduce -c user.email=reproduce@localhost am --quiet "$PWD"/patches/*.patch
fi
# The code must be exactly the code that was measured.
[ "$(git -C work/halo rev-parse 'HEAD^{tree}')" = "$TREE" ] || { echo "the patched code is not the measured code" >&2; exit 1; }

NAME="reproduce-$(date +%Y%m%d-%H%M%S)"
RUN_TIMEOUT_MIN=35 modal run --detach runner/run_halo.py --name "$NAME" --gpu h200 --repo work/halo \
  --commit "$(git -C work/halo rev-parse HEAD)" \
  --cmd "python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base $(git -C work/halo rev-parse HEAD~2) --points 6144x8 --out \"\$OUT/compare\""
tail -n 5 "results/$NAME/job.log"
