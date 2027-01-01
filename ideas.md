# Ideas outside this project's scope

- **Skip activation recomputation.** It is 19% of the GPU's work at `6144x8` (`gate3/base_breakdown.json`), and version A
  peaks at 31.65 GiB on a 141 GB H200, so there is memory to spare.

- **Work out where each answer starts once per batch.** The transformers FlashAttention path does it again in every layer
  of the forward pass and of the recomputation. At batch 8 the GPU now waits for the CPU, so this may make C faster still.
  Found in the Gate 5 profiles, not tried.
