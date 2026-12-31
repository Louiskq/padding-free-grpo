# Ideas outside this project's scope

- **Skip activation recomputation.** It is 19% of the GPU's work at `6144x8` (`gate3/base_breakdown.json`), and version A
  peaks at 31.65 GiB on a 141 GB H200, so there is memory to spare.
