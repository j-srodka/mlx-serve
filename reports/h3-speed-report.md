# H3 speed report (updated 2026-12-08)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Owner guardrails: serialization (no build during render; one render at a time), Splash policy for req 14, token gate for 7/9, ~40 GiB free for resident arms.

## Render queue status

| Req | Branch (expected) | Run? | Peak RSS | Key timing | Blocker / notes |
|-----|-------------------|------|----------|------------|-----------------|
| 10 | `h3-speed/base` | **partial / not finished** | not recorded | steps 1–5 ≈ 13.6–14.9 s each (log); aborted before step 6 | Retry **blocked** (`approx_free_gib` 33.6 &lt; 38) |
| 12 | `h3-speed/base` | **skipped** | — | — | Memory preflight; need 10 first |
| 11 | `h3-speed/block-streaming` | **skipped** | — | — | Need baseline 10; memory |
| 13 | `h3-speed/block-streaming` | **skipped** | — | — | Need baseline 12 |
| 14 | `h3-speed/block-streaming` | **skipped** | — | — | Splash not listening on :8000 (did not start Splash) |
| 15 | `h3-speed/block-streaming` | **skipped** | — | — | After 11; not started |
| 1 | `h3-speed/decode-progress` | **skipped** | — | — | Memory |
| 2, 3 | `h3-speed/layers` | **skipped** | — | — | Memory |
| 5 | `h3-speed/layers` | **skipped** | — | — | Need baseline 10 |
| 7 | `h3-speed/token-reduction` | **skipped** | — | — | Token gate green; blocked until baselines 10/12 complete |
| 9 | `h3-speed/token-reduction` | **skipped** | — | — | Same as 7 |
| 16–19 | `h3-speed/facts` | **skipped** | — | — | Memory |

**Current worktree branch:** `h3-speed/token-reduction` @ `8833e736`.

**Binary:** `zig-out/bin/mlx-serve` last linked on `h3-speed/block-streaming` tree (54.8 MB); must rebuild per branch before renders.

## Summary table (ideas)

| # | Idea | Status | Speed change | Memory change | Quality verdict | Recommend merge? |
|---|------|--------|--------------|---------------|-----------------|------------------|
| 4 | DiT block streaming | built, **unmeasured** | — | unproven | — | no |
| 1 | Decode progress | built, **no render** | — | — | — | pending render |
| 2 | Layers | built, **no render** | — | bill scaled (unit) | — | no |
| 3 | Token reduction | MLX paired, **test gate green** | — | — | — | no (need 7/9 renders) |
| 5 | Facts | built (unit), **no GPU repeatability** | — | — | — | optional |

## Item 3: token reduction (gate for 7 / 9)

- HEAD: `2b032a77` feat(h3): MLX horizontal token pairing for token_reduction (replaces hooks-only `11476bcb`).
- `59668ed5`: not in this worktree history.
- **Gate this session** (no server running):
  - `zig build check` on `h3-speed/token-reduction`: **pass**
  - `zig build test -Doptimize=ReleaseFast -Dtest-filter="token reduction"`: **75/75 passed** (fixed `restore parent maps pair siblings`: `LayoutInput` had `video_rows=8` vs latent grid implying 16 rows; `.?` on null plan crashed as SEGV under ReleaseFast)
- **Requests 7 and 9 not run** — token tests green; still blocked until **baselines 10 and 12** finish and memory ≥ 38 GiB.

## Item 4: block streaming (unchanged from prior doc)

- Branch: `h3-speed/block-streaming` @ `e201a81c` (see git for tip if docs commit ahead).
- No streamed GPU renders this session (blocked on baselines + memory).

## Preflight / memory

- Resident renders use `reports/h3-speed/preflight.sh` (Splash off, port 8097 clear, ≥ 38 GiB approximate free+inactive).
- Repeated reads: **~33–35 GiB** available on ~48 GiB machine — **below 40 GiB guardrail**, so no new resident load started after abort.

## Skips log

| Req | Reason |
|-----|--------|
| 10 (retry) | Insufficient free memory (~33–35 GiB &lt; 38 GiB threshold) |
| 12–6, 1–5, 16–19 | Same memory gate and/or dependency on unfinished 10/12 |
| 14 | Splash not resident on :8000 |
| 7, 9 | Baselines 10/12 incomplete + memory gate |

## Open blocker for parent

1. Free **~40 GiB** (quit Splash if ever started elsewhere, heavy apps) and re-run **REQUEST 10** on `h3-speed/base` (full rebuild), then 12, then block-streaming arms.
2. Token reduction test gate is green; run 7/9 after baselines 10/12.
3. For **REQUEST 14**, leave Splash up on :8000 before that render only.

Prior engineering notes (Sema, branch SHAs, facts/layers/decode-progress detail) remain valid below unchanged sections from earlier report pass where not contradicted above.

## Branch SHAs (reference)

| Branch | HEAD |
|--------|------|
| `h3-speed/block-streaming` | `e201a81c` (+ docs commits possible) |
| `h3-speed/layers` | `264633df` |
| `h3-speed/token-reduction` | `8833e736` |
| `h3-speed/decode-progress` | `79caf7b1` |
| `h3-speed/facts` | `72334943` |
| `h3-speed/base` | `295ca209` |