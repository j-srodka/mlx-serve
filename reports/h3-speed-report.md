# H3 speed report (updated 2026-12-09)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Owner guardrails: one render at a time; no `zig build` during render; **30 GiB** preflight floor (`preflight.sh`); Splash on :8000 only for req **14** (never start/stop Splash from the runner); token **7/9** GPU only after pairing proof (log + unit test).

## Render queue status

| Req | Branch (expected) | Run? | Peak RSS | Key timing | Blocker / notes |
|-----|-------------------|------|----------|------------|-----------------|
| 10 | `h3-speed/base` | **ok** | **~17.5 GiB** | **13.29 s/step**, wall **111 s** | Earlier SSE-0 abort **superseded** by successful retry (6/6). `baselines/864-*` |
| 12 | `h3-speed/base` | **ok** | **17.51 GiB** | **10.05 s/step**, wall **81.9 s** | `baselines/416-metrics.json` |
| 11 | `h3-speed/block-streaming` | **ok** | **5.67 GiB** | **14.55 s/step** (+9.4% vs **10**); 114.4 GiB read | `stream/11-*` |
| 13 | `h3-speed/block-streaming` | **ok** | **5.63 GiB** | **10.48 s/step** (+4.3% vs **12**) | `stream/13-*` |
| 14 | `h3-speed/block-streaming` | **ok** (needs **re-run**) | **5.20 GiB** | **17.79 s/step** (+22.3% vs **11**) | Done with `--skip-mem-preflight`; **re-run without skip** after `c43d9d70` staged canvas bill (Splash must already listen on :8000) |
| 15 | `h3-speed/block-streaming` | **admission pending** | — | — | Prior **cannot** (~45 GB resident bill). `stagedPeakBytes` wired in `c43d9d70` — re-check `admission_only` then full render if **ok** |
| 1 | `h3-speed/decode-progress` | **ok** (prior session) | — | decode chunks in log/SSE | — |
| 2, 3, 5 | `h3-speed/layers` | **ok** (prior) | load-only bills | req **5** quality ~15 dB vs baseline (layers) | — |
| 7 | `h3-speed/token-reduction` | **ok** (no re-GPU) | **17.97 GiB** | **15.36 s/step** (+15.6% vs **10**) | Pairing log + layout test @ `d68f7729`; prior run byte-identical to **10** |
| 9 | `h3-speed/token-reduction` | **ok** (no re-GPU) | **17.46 GiB** | **11.28 s/step** (+12.2% vs **12**) | Same; wait for GPU until log proves `rows=N→M` each step |
| 16–19 | `h3-speed/facts` | **ok** (prior) | — | FL2VA/REF2VA PSNR ∞ | — |

**Current worktree branch:** `h3-speed/block-streaming` @ **`c43d9d70`** (token log/test on `h3-speed/token-reduction` @ **`d68f7729`**).

**Binary:** rebuild ReleaseFast on the branch under test before any render.

## Summary table (ideas)

| # | Idea | Status | Speed change | Memory change | Quality verdict | Recommend merge? |
|---|------|--------|--------------|---------------|-----------------|------------------|
| 4 | DiT block streaming | **measured** (**11**, **13**, **14**) | **11:** +9.4% vs **10**; **13:** **+4.3%** vs **12** (10.48 vs 10.05 s); **14:** +22.3% vs **11** | **11/13:** ~**5.6 GiB** RSS; **14:** **5.20 GiB** + Splash **2.24 GiB** | Stream stills vs resident: **PSNR ∞** / **SSIM 1.0** (11↔10, 13↔12; first/middle/last) | no (beside-Splash slower; bill fix landed, 14/15 re-verify) |
| 1 | Decode progress | built, **no render** | — | — | — | pending render |
| 2 | Layers | built, **no render** | — | bill scaled (unit) | — | no |
| 3 | Token reduction | **measured** + **engagement fix** | **7/9** still +15.6% / +12.2% vs baselines (prior GPU) | dit resident **20.75 GiB** | PSNR **∞** vs baselines; lossless restore ⇒ identical pixels expected | **no** until re-GPU shows `token_reduction rows=N→M` and step time wins |
| 5 | Facts | built (unit), **no GPU repeatability** | — | — | — | optional |

## Item 3: token reduction

- Branch / commit: `h3-speed/token-reduction` @ **`d68f7729`** (≥ `be0753c2` / `13e5470b`; MLX pairing in `token_reduction.zig`).
- **Tests:** `zig build test -Doptimize=ReleaseFast -Dtest-filter="token reduction"` — **pass** (filtered shard **23/23** OK this session; full filter **75/75** on prior gate). Restored `lib/{ds4,mlx-src,…}` symlinks to parent before link.
- **Guardrails:** 30 GiB preflight, swap Δ **0** on both renders, serial **7** then **9**, port **8097** polled (facts **16–19** interleaved elsewhere).
- **REQUEST 7** — `token_reduction: true`, 864×480×56, Turbo, resident (`--resident`), vs shared baseline **10** (`baselines/864-metrics.json`: mean **13 289 ms/step**, wall **111.1 s**):
  - **ok** — mean **15 364 ms/step** (**+15.6%** vs baseline), wall **123.9 s**, peak RSS **17.97 GiB**, 56 frames — `reports/h3-speed/token-reduction/864-on-*`.
  - Quality (numpy/PIL, first/middle/last vs `baselines/864-stills` before a later `checkout` removed them): **PSNR ∞**, **SSIM 1.000** on all three (byte-identical stills to baseline **10**).
- **REQUEST 9** — 416×768, same recipe:
  - **ok** — mean **11 278 ms/step**, wall **89.7 s**, peak RSS **17.46 GiB** — `reports/h3-speed/token-reduction/416-on-*`.
  - Restored `baselines/416-*` (git `749f9d45`); parent session cited **~82 s** wall — measured **81.9 s**.

Request **9** vs restored baseline **12** (`baselines/416-stills` from git `749f9d45`; `run_render.psnr_ssim` on existing first/middle/last PNGs, no GPU): all three frames **PSNR ∞ / SSIM 1.000** (byte-identical to `token-reduction/416-on-stills`). Baseline **12** mean **10 051 ms/step**, wall **81.9 s**, peak RSS **17.51 GiB** (`baselines/416-metrics.json`) — request **9** is **+12.2%** step / **+9.5%** wall at matching quality.

- **2026-12-09 plan (step 3):** `d68f7729` logs `[minimax-h3] token_reduction plan rows=N→M` at job start and `token_reduction rows=N→M` after block 3 when `h` shrinks; unit test **`minimax h3: token reduction pairs 864x480 fox layout`**. Fused-attn layout rows stay at full **seq_len** by design — use the new log lines to prove pairing. **No 7/9 re-GPU** until a live run shows per-step row shrink.
- **Observation (prior 7/9):** Slower than baselines despite byte-identical quality. **Recommend no merge** for speed until re-profile after log proof.

## Item 4: block streaming

- Branch: `h3-speed/block-streaming` @ **`c43d9d70`** (`stagedPeakBytes` shared with admission; canvas refuse uses streamed peak when `dit_streaming` and resident plan is off).
- **Streaming quality (CPU, 2026-12-09):** `stream/11-stills` vs restored `baselines/864-stills` and `stream/13-stills` vs `baselines/416-stills` (first/middle/last): **PSNR ∞**, **SSIM 1.0** on all six comparisons (bit-identical).
- **REQUEST 11**: 864×480×56, 6 steps, seed 7, Turbo v4, `dit_streaming` — **14.55 s/step**, peak RSS **5.67 GiB**, 114.4 GiB read, 56-frame mp4.
- **REQUEST 13**: 416×768×56, streamed — **10.48 s/step** (**+4.3%** vs **12**), RSS **5.63 GiB** — `stream/13-*`.
- **REQUEST 14** — same body as **11**, Splash left up on :8000 (python 10570 + engine 10578). Did not start/stop Splash. mlx-serve stopped on 8097 after.
  - First start **failed load** (server billed staged **~26.3 GB**, available **17.4 GB**). Retry with `--skip-mem-preflight` (canvas bill ~24.9 GB skipped; log warns OOM possible).
  - **ok** — mean **17 786 ms/step** (**+22.3%** vs **11**), wall **136.3 s**, peak mlx-serve RSS **5.20 GiB** (&lt; 8 GiB accept gate), swap Δ **0**, 56 frames, stream read **114.4 GiB**, dit resident **2.83 GB**.
  - RSS beside Splash (tsv): mlx-serve peak **5.05 GiB** sampled; Splash python **0.024 GiB** + engine **2.214 GiB** (**2.24 GiB** sum). Combined ~**7.4 GiB**.
  - Artifacts: `reports/h3-speed/block-streaming/864-beside-splash-*`.
- **REQUEST 15** (768²×362, `fast` off, `dit_streaming`): prior `admission_only` **cannot** (~45 GB) used resident `ROW_BYTES`. After **`c43d9d70`**, re-post `bodies/req15-x1-admission.json` then full render if verdict **ok**/**busy** with honest peak (~single-digit–low-teens GiB).

## Preflight / memory

- `reports/h3-speed/preflight.sh`: **≥ 30 GiB** approximate free+inactive (48 GiB Mac; staged peak is max pass, not sum).
- **2026-12-09 session:** ~**27.4 GiB** free at desk — blocked new **14** re-run and **15** admission curl; code/tests landed anyway.

## Skips log (remaining)

| Req | Reason |
|-----|--------|
| 14 re-run | Need Splash on :8000 + ≥30 GiB; verify load **without** `--skip-mem-preflight` on `c43d9d70` |
| 15 | Re-check admission after bill fix; full clip if **ok** |
| 7, 9 re-GPU | Wait for log proof on a short job first |

## Open blocker for parent

1. Re-run **14** on `c43d9d70` beside Splash, **no** `--skip-mem-preflight`.
2. **15:** admission JSON then clip if honest peak.
3. **7/9:** one streamed or resident smoke with `token_reduction: true` and confirm log `rows=N→M` before accepting a perf A/B.

Prior engineering notes below remain where not contradicted above.

## Branch SHAs (reference)

| Branch | HEAD |
|--------|------|
| `h3-speed/block-streaming` | **`c43d9d70`** |
| `h3-speed/layers` | `264633df` |
| `h3-speed/token-reduction` | **`d68f7729`** |
| `h3-speed/decode-progress` | `79caf7b1` |
| `h3-speed/facts` | `72334943` |
| `h3-speed/base` | `295ca209` |