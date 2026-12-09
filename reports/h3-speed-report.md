# H3 speed report (updated 2026-12-09)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Owner guardrails: no parent merge/push; one GPU render at a time; Splash untouched; preflight floor **30 GiB** for resident/streamed arms in this session.

## Part 1 — token-reduction smoke (req 7)

| Field | Value |
|-------|--------|
| Branch | `h3-speed/token-reduction` @ `d68f7729` |
| Build | `zig build -Doptimize=ReleaseFast` (after `git submodule update --init` for missing libs; `lib/mlx` still symlinked to parent mlx build) |
| Preflight | `approx_free_gib=32.9` (≥ 30) |
| Body | `reports/h3-speed/bodies/req7.json` — 864×480×56, 6 steps, seed 7, Turbo v4, `token_reduction: true`, `--resident` |
| **Verdict** | **FAIL** (one GPU attempt; no retry) |

### Log lines (token_reduction gate)

```
[minimax-h3] token_reduction plan rows=7099->3784
[minimax-h3] token_reduction rows=7099->3784
```

Plan and step 0 show **M < N**, but only **one** step logged before failure — gate requires the line on **every** denoise step.

### Failure trace

```
[mlx] [broadcast_shapes] Shapes (3570,5376) and (6885,5376) cannot be broadcast. …/lib/mlxc-src/mlx/c/ops.cpp:31
[gen] job failed: MiniMax-H3 generation failed
```

Paired horizontal token layout (3784 rows) no longer matches tensor geometry still sized for 7099 rows on a subsequent op — broadcast failure, not quality regression. No PSNR run (job died on step 0).

### Metrics snapshot

Peak RSS ~15.9 GiB; wall ~10.5 s to failure. Artifacts: `reports/h3-speed/token-reduction/req7-*`.

---

## Part 2 — streaming review fixes

| Field | Value |
|-------|--------|
| Branch | `h3-speed/block-streaming-review` (from `h3-speed/base`, **src/** only from `block-streaming`; **no** `lib/` symlinks) |
| Review source | `streaming-review/review.md` findings 2–12 + pack refusals + finding 1 hygiene (base liblinks preserved) |
| `zig build check` | **pass** (after fixes) |
| Focused tests | `zig build test -Doptimize=ReleaseFast -Dtest-filter="dit stream\|te stream\|admission:"` → **23/23 OK** |
| Full `zig build test` | Started; long-running alongside other work — memory fell to ~28 GiB during suite (see req 11) |
| ReleaseFast binary | Rebuilt on review branch (base-pinned submodules + local `lib/mlx` symlink) |
| req 11 streamed | **skipped** — after rebuild, preflight `approx_free_gib=28.0–28.1` < 30 GiB (full test + OS pressure). First attempt before rank fix returned `400 text_encoder header unreadable` (TE header rank ≠ 2); **fixed** in `metaToSpec` to index all ranks. Re-run blocked on RAM, not code. |

### Review fixes landed (summary)

| # | Area | Fix |
|---|------|-----|
| 2 | `te_stream` test | `.skip_vision = true` on vision assertion |
| 3 | `dit_stream` | Read failures propagate (`DitStreamRead`); OOM on enqueue fails slot |
| 4 | `scanHeader` | All tensors indexed; TE `maxLayerBytes` per-layer sum; non-2D shapes for admission |
| 5 | `admission` | 6× slot bytes, bcast cache, TE embed + audio VAE in encode peak |
| 6 | `plugin`/`config` | `dit_streaming` bypasses resident; `billLoad` no longer maps `H3_RESIDENT=0` → streamed bill alone |
| 7 | `billRequest` | Non-zero streamed reserve from request JSON |
| 8 | `BlockStreamer.init` | Join workers on partial fail; `loadDitStreaming` defers plan |
| 9 | admission-only JSON | `formatJson` members only (no extra `{…}` wrap) |
| 10–12 | hygiene | Header scan arena; atomic `read_ns`; staged path uses `canvasBill().avail` |
| packs | refusals | VSA, two-time, non-affine block weights named when `dit_streaming` |

---

## Summary table (ideas)

| # | Idea | Status | Speed | Memory | Quality | Merge? |
|---|------|--------|-------|--------|---------|--------|
| 3 | Token reduction | **req 7 fail** — MLX pairing engages then broadcast OOM on rows 3570 vs 6885 | — | — | not measured | no |
| 4 | DiT block streaming | Review branch built; **req 11 not re-measured** (RAM) | prior ~11.9 s/step @ 864 | ~5.4 GiB RSS prior | prior stills = baseline | no |
| 1 | Decode progress | prior GPU ok @ 864 (queue) | ~1.06× baseline step | — | byte-identical stills | pending queue |
| 2 | Layers | prior 416 ok @ 1.43× step (queue) | 1.43× | lower RSS vs resident | byte-identical stills | no |
| 5 | Facts | prior 864 stills ok (queue) | slight step win in log | — | vs baseline stills | optional |

Fix ideas **1, 2, 5** in the old summary table incorrectly said “no render”; queue had prior **ok** runs — corrected above.

## Render queue (req 7 / 9 / 11)

| Req | Branch | This session |
|-----|--------|----------------|
| 7 | `token-reduction` | **fail** — see Part 1 |
| 9 | `token-reduction` | not run (7 failed; no second GPU budget) |
| 11 | `block-streaming-review` | **skipped** RAM < 30 GiB post-test; header scan fix landed |

## Open items

1. Fix token-reduction row geometry vs paired layout (7099→3784) so broadcast sees consistent shapes every step; re-run req 7 only.
2. Free ≥30 GiB and run req **11** on `h3-speed/block-streaming-review` ReleaseFast; compare stills to `reports/h3-speed/baselines/864-stills` (bit-identical bar).
3. Finish full `zig build test -Doptimize=ReleaseFast` when RAM allows; record total pass count in this file.