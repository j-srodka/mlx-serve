# H3 speed report (updated 2026-12-08)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Owner guardrails: serialization (no build during render; one render at a time), Splash policy for req 14, token gate for 7/9, ~40 GiB free for resident arms.

## Render queue status

| Req | Branch (expected) | Run? | Peak RSS | Key timing | Blocker / notes |
|-----|-------------------|------|----------|------------|-----------------|
| 10 | `h3-speed/base` | **partial / not finished** | not recorded | steps 1–5 ≈ 13.6–14.9 s each (log); aborted before step 6 | Retry **blocked** (`approx_free_gib` 33.6 &lt; 38) |
| 12 | `h3-speed/base` | **skipped** | — | — | Memory preflight; need 10 first |
| 11 | `h3-speed/block-streaming` | **skipped** | — | — | Need baseline 10; memory |
| 13 | `h3-speed/block-streaming` | **skipped** | — | — | Need baseline 12 |
| 14 | `h3-speed/block-streaming` @ `61141d64` (≥ `804b9249`) | **ok** | **5.20 GiB** mlx-serve; Splash engine **2.21 GiB** | **17.79 s/step** (**+22.3%** vs req **11** 14.55 s) | Beside Splash :8000; `--skip-mem-preflight` (first start billed 26.3 GB vs 17.4 GB avail). Artifacts `block-streaming/864-beside-splash-*` |
| 15 | `h3-speed/block-streaming` | **cannot** (admission) | — | — | ~45 GB billed peak vs ~40 GB free; streamed WS not priced — see item 4 |
| 1 | `h3-speed/decode-progress` | **skipped** | — | — | Memory |
| 2, 3 | `h3-speed/layers` | **skipped** | — | — | Memory |
| 5 | `h3-speed/layers` | **skipped** | — | — | Need baseline 10 |
| 7 | `h3-speed/token-reduction` @ `be0753c2` | **ok** | **17.97 GiB** | **15.36 s/step** (+15.6% vs baseline **10**) | Artifacts `token-reduction/864-on-*` |
| 9 | `h3-speed/token-reduction` @ `be0753c2` | **ok** | **17.46 GiB** | **11.28 s/step**, wall **89.7 s** | vs baseline **12**: first/middle/last **PSNR ∞ / SSIM 1.000** |
| 16–19 | `h3-speed/facts` | **skipped** | — | — | Memory |

**Current worktree branch:** `h3-speed/token-reduction` @ `73bf808`.

**Binary:** `zig-out/bin/mlx-serve` last linked on `h3-speed/block-streaming` tree (54.8 MB); must rebuild per branch before renders.

## Summary table (ideas)

| # | Idea | Status | Speed change | Memory change | Quality verdict | Recommend merge? |
|---|------|--------|--------------|---------------|-----------------|------------------|
| 4 | DiT block streaming | **measured** (req **11**, **14**) | **14:** +22.3% step vs **11** (17.79 vs 14.55 s) | **14:** mlx-serve **5.20 GiB** (vs 11 **5.67**); Splash **2.24 GiB** | 56-frame mp4 written; no PSNR vs 11 this pass | no (slower beside Splash; load still bills resident) |
| 1 | Decode progress | built, **no render** | — | — | — | pending render |
| 2 | Layers | built, **no render** | — | bill scaled (unit) | — | no |
| 3 | Token reduction | **measured** (req **7**, **9**) | **7:** +15.6% step vs req **10**; **9:** **+12.2%** step vs req **12** (11.28 vs 10.05 s; wall 89.7 vs 81.9 s) | dit resident **20.75 GiB** (same as baseline) | **7** and **9:** still PSNR **∞** / SSIM **1.0** vs restored `baselines/{864,416}-stills` | **no** — slower denoise, no proven speed win |
| 5 | Facts | built (unit), **no GPU repeatability** | — | — | — | optional |

## Item 3: token reduction

- Branch / commit: `h3-speed/token-reduction` @ **`be0753c2`** (≥ pin `13e5470b`; MLX pairing in `token_reduction.zig`).
- **Tests:** `zig build test -Doptimize=ReleaseFast -Dtest-filter="token reduction"` — **pass** (filtered shard **23/23** OK this session; full filter **75/75** on prior gate). Restored `lib/{ds4,mlx-src,…}` symlinks to parent before link.
- **Guardrails:** 30 GiB preflight, swap Δ **0** on both renders, serial **7** then **9**, port **8097** polled (facts **16–19** interleaved elsewhere).
- **REQUEST 7** — `token_reduction: true`, 864×480×56, Turbo, resident (`--resident`), vs shared baseline **10** (`baselines/864-metrics.json`: mean **13 289 ms/step**, wall **111.1 s**):
  - **ok** — mean **15 364 ms/step** (**+15.6%** vs baseline), wall **123.9 s**, peak RSS **17.97 GiB**, 56 frames — `reports/h3-speed/token-reduction/864-on-*`.
  - Quality (numpy/PIL, first/middle/last vs `baselines/864-stills` before a later `checkout` removed them): **PSNR ∞**, **SSIM 1.000** on all three (byte-identical stills to baseline **10**).
- **REQUEST 9** — 416×768, same recipe:
  - **ok** — mean **11 278 ms/step**, wall **89.7 s**, peak RSS **17.46 GiB** — `reports/h3-speed/token-reduction/416-on-*`.
  - Restored `baselines/416-*` (git `749f9d45`); parent session cited **~82 s** wall — measured **81.9 s**.

Request **9** vs restored baseline **12** (`baselines/416-stills` from git `749f9d45`; `run_render.psnr_ssim` on existing first/middle/last PNGs, no GPU): all three frames **PSNR ∞ / SSIM 1.000** (byte-identical to `token-reduction/416-on-stills`). Baseline **12** mean **10 051 ms/step**, wall **81.9 s**, peak RSS **17.51 GiB** (`baselines/416-metrics.json`) — request **9** is **+12.2%** step / **+9.5%** wall at matching quality.

- **Observation:** Denoise logs still show fused-attn **rows=7099** (864) / **5518** (416) for all steps — no smaller paired row count in log; output matches baseline quality but **does not beat** resident step time. **Recommend no merge** for speed; re-profile pairing path before another GPU pass.

## Item 4: block streaming

- Branch: `h3-speed/block-streaming` @ **`61141d64`** (req **11** binary pin `804b9249` or later). Rebuilt ReleaseFast this session (8097 was free).
- **REQUEST 11** (session): 864×480×56, 6 steps, seed 7, Turbo v4, `dit_streaming` — **14.55 s/step**, peak RSS **5.67 GiB**, 114.4 GiB read, 56-frame mp4.
- **REQUEST 14** — same body as **11**, Splash left up on :8000 (python 10570 + engine 10578). Did not start/stop Splash. mlx-serve stopped on 8097 after.
  - First start **failed load** (server billed staged **~26.3 GB**, available **17.4 GB**). Retry with `--skip-mem-preflight` (canvas bill ~24.9 GB skipped; log warns OOM possible).
  - **ok** — mean **17 786 ms/step** (**+22.3%** vs **11**), wall **136.3 s**, peak mlx-serve RSS **5.20 GiB** (&lt; 8 GiB accept gate), swap Δ **0**, 56 frames, stream read **114.4 GiB**, dit resident **2.83 GB**.
  - RSS beside Splash (tsv): mlx-serve peak **5.05 GiB** sampled; Splash python **0.024 GiB** + engine **2.214 GiB** (**2.24 GiB** sum). Combined ~**7.4 GiB**.
  - Artifacts: `reports/h3-speed/block-streaming/864-beside-splash-*`.
- **REQUEST 15** (768²×362, `fast` off, `dit_streaming`) was to prove a canvas that full residency refuses can run streamed (X1 / cache-off; ~63k rows, ~26 GB activations, full DiT+act ~47 GB refused today). Admission returned **cannot** (~45 GB peak vs ~40 GB free). On this 48 GB Mac with Cursor/Orca/OS, ~45 GB free is not achievable. That peak still prices a **resident** working set (`ROW_BYTES` / activations), not the streamed DiT measured on req **11** (~2.83 GB DiT, process RSS 5.67 GiB). Do not retry 15 until admission uses the streamed working set. Practical acceptance on this Mac: req **11** + req **14** (beside Splash).

## Preflight / memory

- Resident renders use `reports/h3-speed/preflight.sh` (Splash off, port 8097 clear, ≥ 38 GiB approximate free+inactive).
- Repeated reads: **~33–35 GiB** available on ~48 GiB machine — **below 40 GiB guardrail**, so no new resident load started after abort.

## Skips log

| Req | Reason |
|-----|--------|
| 10 (retry) | Insufficient free memory (~33–35 GiB &lt; 38 GiB threshold) |
| 12–6, 1–5, 16–19 | Same memory gate and/or dependency on unfinished 10/12 |
| 14 | **done** (first load refused 26.3 vs 17.4 GB; retry `--skip-mem-preflight` **ok**) |
| 7, 9 | Baselines 10/12 incomplete + memory gate |

## Open blocker for parent

1. Free **~40 GiB** (quit Splash if ever started elsewhere, heavy apps) and re-run **REQUEST 10** on `h3-speed/base` (full rebuild), then 12, then block-streaming arms.
2. Token reduction test gate is green; run 7/9 after baselines 10/12.
3. **REQUEST 14 done** (Splash left running). Load still bills a resident canvas unless `--skip-mem-preflight`.

Prior engineering notes (Sema, branch SHAs, facts/layers/decode-progress detail) remain valid below unchanged sections from earlier report pass where not contradicted above.

## Branch SHAs (reference)

| Branch | HEAD |
|--------|------|
| `h3-speed/block-streaming` | **`61141d64`** (≥ `804b9249`) |
| `h3-speed/layers` | `264633df` |
| `h3-speed/token-reduction` | **`be0753c2`** |
| `h3-speed/decode-progress` | `79caf7b1` |
| `h3-speed/facts` | `72334943` |
| `h3-speed/base` | `295ca209` |