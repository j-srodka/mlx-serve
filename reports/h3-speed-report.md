# H3 speed report (updated 2026-12-08)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Other ideas: see `reports/h3-speed-report.session.md`.

## Summary table

| # | Idea | Status | Speed change | Memory change | Quality verdict | Recommend merge? |
|---|------|--------|--------------|---------------|-----------------|------------------|
| 2 | Fewer layers (`layers` 50/45) | **measured** (req 2–3 load, 5 render) | layers **45** mean **13.93 s/step** vs baseline **10** **13.29 s** (**+4.8%**) | load-only DiT mlx-active **20.02→18.11 GiB** (50→45); render **18.83** vs **20.75 GiB** | vs baseline **864** mp4: ffmpeg **~15.2 dB** PSNR / **~0.55** SSIM (not visually lossless) | **no** until quality bar met; memory wins modest |
| 5 | Facts | **measured** (req 16–19) | — | peak RSS ~19–21 GiB @ 512²×22×2 | **bit-repeatable** FL2VA + REF2VA @ 512²×22×2 seed 11 (PSNR ∞); unlike h3c 37–40 dB run variance | **yes** (merge facts tests @ `72334943`); H3 Timeline may byte-compare golden runs |

## Item 2: fewer layers

- Branch / commit: `h3-speed/layers` @ **`72ba65aa`** (`zig build check -Doptimize=ReleaseFast` clean).
- Compile fixes: gate-sort shadowing (`DitGateScore`), `for` payload capture in `precomputeAdaln`, `geo` vs `geometry` import, `precomputeAdaln(ts, null, s)` in image plugin, `MLX_SERVE_H3_LOAD_ONLY` registered as **kill** env (not diag).
- **Req 2 / 3** (`MLX_SERVE_H3_LOAD_ONLY=1`, `MLX_SERVE_H3_RESIDENT=0`, FL2VA fox 864×480×56×6, no Turbo):
  - **50 layers:** `[minimax-h3] dit resident: 20.02 GB` — artifacts `reports/h3-speed/layers/2-{server.log,metrics.json}`.
  - **45 layers:** `[minimax-h3] dit resident: 18.11 GB` — `reports/h3-speed/layers/3-*`.
  - Staged TE peak in log **25.58 GB** both arms; runner `peak_rss_gib` under-reports on load-only exit (use log + metrics `dit_resident_gib`).
- **Req 5** (full render, Turbo, `layers: 45`, same seed/steps as baseline **10** / `baselines/864.mp4`):
  - **ok** — 56 frames, mean **13.93 s/step**, peak RSS **17.65 GiB**, dit resident **18.83 GB**, wall **115.1 s** — `reports/h3-speed/layers/5-{mp4,stills,metrics.json}`.
  - Quality vs baseline: ffmpeg video PSNR **~15.2 dB** (avg), SSIM **~0.55** (still pairs similar band).

## Item 5: facts (verify in our engine)

- Branch / commit: `h3-speed/facts` @ **`72334943`**; binary rebuilt ReleaseFast after restoring minimax_h3 sources at that SHA.
- Tests: unit additions in `72334943` (ladder, peaks, refs, keyframe crop) — **not re-run this session** (CPU); GPU arm below.
- **Repeatability GPU A/B** (same JSON twice per pack):
  - Recipe: **512×512**, **22** frames, **2** steps, **seed 11**, fox prompt, `stream: true`, no LoRA, `MLX_SERVE_H3_RESIDENT=0` (run_render default).
  - **16 / 17:** FL2VA pack, body `reports/h3-speed/bodies/req16-fl2va.json`.
  - **18 / 19:** REF2VA pack, `ref_images` from **`reports/h3-speed/facts/ref.png`** (512² crop from stream still), body `reports/h3-speed/bodies/req18-ref2va.json`.
  - Guardrails: 30 GiB preflight, swap +1.5 GiB abort, serial 16→17→18→19, port **8097** polled free.
- **Run / skip (requests 16–19):**

| Req | Pack | Result | Notes |
|-----|------|--------|-------|
| 16 | FL2VA | **run ok** | 22f, wall 23.3 s, RSS 18.85 GiB, swap Δ 0.13 GiB |
| 17 | FL2VA | **run ok** | 22f, wall 24.0 s, RSS 16.08 GiB |
| 18 | REF2VA | **run ok** | 22f, wall 36.1 s, RSS 14.61 GiB |
| 19 | REF2VA | **run ok** (2nd attempt) | 1st attempt **swap-abort** (Δ 2.46 GiB) after 16–18; retried after ~38 GiB free preflight — 22f, wall 25.0 s, RSS 21.31 GiB, swap Δ 0 |

- **PSNR pairs (ffmpeg video, run2 vs run1):**

| Pair | PSNR (average) | MP4 |
|------|----------------|-----|
| **16 vs 17** (FL2VA) | **∞** (byte-identical) | `reports/h3-speed/facts/{16,17}.mp4` |
| **18 vs 19** (REF2VA) | **∞** (byte-identical) | `reports/h3-speed/facts/{18,19}.mp4` |

  Cross-check: FL2VA MP4 ≠ REF2VA MP4 (refs change output); both partitions **repeat** on duplicate argv (contrast h3c non-repeat ~37–40 dB).
- Artifacts: logs/metrics/SSE under `reports/h3-speed/facts/`.
- Recommendation: merge facts test commit; document for H3 Timeline that same-seed API replays are stable enough for byte/golden compares at this shape.
- Other facts bullets (length ladder, peak formula, keyframe crop, audio ref guards): covered by `72334943` unit tests — not re-derived here.