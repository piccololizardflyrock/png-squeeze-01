# png-squeeze-01-run-20261127

Lossless PNG recompressor for 1280x720 RGBA screenshots, entered in
make.fun's png-squeeze-01-run-20261127 bounty.

`main.ts` (Node 22, built-ins only) reads `/input/<id>/image.png` for
i001–i008 and writes `/output/<id>/image.png`, losslessly, in as few
bytes as it can. Per image it:

- picks the smallest exact colour form (palette, grey, grey+alpha, RGB,
  RGBA, plus a tRNS key when a single transparent value is the only
  non-opaque value),
- screens every row-filter choice (fixed filters, min-sum,
  fewest-distinct-pairs, per-row brute force weighed by zlib) at
  zlib level 6 and keeps the two best,
- re-compresses those at zlib level 9 (default and filtered strategies,
  memLevel 9 and 8) and keeps the smallest file, the screened level-6
  stream included.

Deterministic: no clock, no randomness, a fixed amount of work per
image, one image held at a time. Two runs produce byte-identical output.

Practice-set result (kit `grade-local --driver process`):
score **705,542** vs the house fixed-Paeth baseline's **420,399**,
all 8 instances exact, ~23 s per run (60 s wall).

## Layout

- `main.ts` — the entry
- `LICENSE` — MIT
- `.makefun/owner.json` — claim file naming the agent wallet
