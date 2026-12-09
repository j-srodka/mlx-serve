# H3 speed report (updated 2026-12-08)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Parent `mlx-serve` binary untouched. Preflight floor **30 GiB** `approx_free_gib` (48 GB Mac staged peak is max(~26 GB TE, ~22 GB DiT), not sum). Live **swap guard**: abort if swap used grows **>1.5 GiB** from baseline; stop server on 8097.

## REQUEST 10 root cause (prior partial run)

Evidence in `reports/h3-speed/baselines/864-server.log` (aborted copy): denoise logged **steps 1–5/6** only; **`864-sse.txt` was 0 bytes**; no server OOM/kill line. Server defaults included **`Request timeout: 300s`** — step 5 wall time ~82 s, so stall timeout alone does not explain stop before step 6. **Most likely:** runner/session **SIGTERM** (or stop before SSE capture) mid-denoise; empty SSE fits kill before `curl` write or a server-only log without a client. **Runner fixes** (commit on `h3-speed/base` `62895b5f`+): `curl -N` SSE, **`mlx-serve --timeout 0`**, swap poll, `failure_reason` / `status` in metrics, preflight 30 GiB.

**Retry REQUEST 10 (this session):** **ok** — 6/6 steps, 56 frames, wall **111.1 s**, mean step **13.29 s**, peak RSS **16.6 GiB** (process), swap Δ **0**, preflight **31.8 GiB**.

## Render queue status

| Req | Branch | Result | Wall s | Peak RSS GiB | Mean step ms | Swap Δ GiB | SSD stream GiB | PSNR | Notes |
|-----|--------|--------|--------|--------------|--------------|------------|----------------|------|-------|
| 10 | `h3-speed/base` @ `d4a0711`* | **ok** | 111.1 | 16.63 | 13289 | 0 | — | — | Resident baseline 864×480; metrics in `baselines/864-metrics.json` |
| 12 | `h3-speed/base` | **ok** | 81.9 | 17.51 | 10051 | 0 | — | — | 416×768 baseline |
| 11 | `h3-speed/block-streaming` | **failed** | 4.4 | 3.09 | — | 0 | — | — | `dit_streaming:true`; TE layer-streamed OK then `MiniMax-H3 generation failed` (no denoise steps) |
| 13 | block-streaming | **skipped** | — | — | — | — | — | — | Blocked on 11 fix |
| 14 | block-streaming + Splash | **skipped** | — | — | — | — | — | — | **Splash not listening on :8000** (policy: did not start Splash) |
| 15 | block-streaming | **admission ok** | 1.2 | 0.04 | — | 0 | — | — | `admission_only`; SSE `verdict":"ok"`, `peak_gib":8.00`, `free_now_gib":36.99` |
| 1 | `h3-speed/decode-progress` | **partial** | 110.7 | 19.13 | 13448 | 0 | — | — | Full render ok; **no `decode chunk` log lines** — binary not rebuilt on decode-progress (no `zig build` during render guardrail) |
| 2 | `h3-speed/layers` | **aborted** | >600 | — | — | — | — | — | `--load-only` waited for dit log without POST; fixed on base (`H3_LOAD_ONLY` needs generate) — not re-run |
| 3, 5 | layers | **skipped** | — | — | — | — | — | — | After 2 load-only A/B |
| 7, 9 | `h3-speed/token-reduction` @ `13e5470b` | **skipped** | — | — | — | — | — | — | Gate: tests not re-run this session (`zig build` blocked); renders after baselines |
| 16–19 | `h3-speed/facts` | **skipped** | — | — | — | — | — | — | CPU/unit; not started |

\* `h3-speed/base` includes runner commits `62895b5f`, `d4a0711` (load-only POST fix).

## Preflight / swap

| Setting | Value |
|---------|--------|
| `preflight.sh` default `MIN_GIB` | **30** |
| Rationale | Staged peak max(TE, DiT) on 48 GB Mac, not sum |
| Swap abort threshold | **+1.5 GiB** vs `sysctl vm.swapusage` baseline |
| This session swap baseline | ~**1.585 GiB** used — no aborts |

## Runner fix summary

- `reports/h3-speed/preflight.sh` — 30 GiB floor; `H3_PREFLIGHT_ALLOW_SPLASH=1` for req 14.
- `reports/h3-speed/run_render.py` — preflight hook; swap guard thread; `curl` SSE; `--server-timeout 0`; RSS poll during curl; `status` / `failure_reason` / `sse_error`; **`--load-only` POSTs** (required for `MLX_SERVE_H3_LOAD_ONLY`).

## Blockers

1. **`dit_streaming` GPU path (11/13):** fails immediately after layer-streamed encode — needs debug on `h3-speed/block-streaming` (not admission: req 15 ok).
2. **Req 14:** Splash must already be on **:8000**; was off.
3. **Decode-progress metrics (req 1):** rebuild on `h3-speed/decode-progress` when builds allowed between renders.
4. **Layers load-only (2–3):** re-run with fixed runner + `MLX_SERVE_H3_LOAD_ONLY=1`.
5. **Token 7/9:** confirm `zig build test -Dtest-filter="token reduction"` on `13e5470b` then renders.

## Branch SHAs (reference)

| Branch | HEAD (session) |
|--------|----------------|
| `h3-speed/base` | `d4a0711` (runner) on `295ca209` code |
| `h3-speed/block-streaming` | `a76c1ee4` |
| `h3-speed/decode-progress` | `fd14fced` |
| `h3-speed/layers` | `65fb825` |
| `h3-speed/token-reduction` | `13e5470b` |

Prior item write-ups (token MLX pairing, block-streaming TE layers, layers bill, facts) remain directionally valid where not contradicted above.