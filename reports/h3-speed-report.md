# H3 speed report (updated 2026-12-09)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Owner guardrails: no parent merge/push; one GPU render at a time; Splash untouched; preflight floor **30 GiB** for resident/streamed arms.

## Parked — token reduction (2026-12-09 round 3)

No further token-reduction renders or debugging this round.

**Proven:** pairing engages. Logs show `token_reduction plan rows=7099->3784` and `token_reduction rows=7099->3784` (M < N) on the 864×480 fox body.

**Break:** req 7 dies at block 4 entry with MLX `broadcast_shapes` `(3570,5376)` vs `(6885,5376)`. 6885 is the full video row count; 3570 is the pooled video row count (3784 reduced sequence minus the unpooled text/audio prefix). The WIP (fold the block-3 MLP gate before the pool, rebuild `row_mod` / modulation runs, gather reduced RoPE) does not clear it.

**Best guess:** a video-segment activation still sized from `PackedLayout`'s full video span (patch residual, or the next block's gate/norm add) is combined with the pooled hidden's video rows. The mismatch is video-only, not the full 7099-row sequence.

## Follow-up after cursor-next build (same day)

### Part 2 — req **11** (block-streaming-review binary)

| Field | Value |
|-------|--------|
| Branch (binary) | `h3-speed/block-streaming-review` @ `6d71f147` (built before render) |
| Preflight | `approx_free_gib=32.3` |
| Body | `reports/h3-speed/bodies/req11.json` — 864×480, `dit_streaming: true`, `MLX_SERVE_H3_RESIDENT=0` |
| **Verdict** | **OK** |

- Peak RSS **5.67 GiB**; mean step **~14.69 s** (6 steps); swap Δ **0**
- Log: `dit stream: 50 blocks, 0.38 GiB/slot x 3`; `114.40 GiB read`
- Stills `reports/h3-speed/stream/11-stills/{first,middle,last}.png` **byte-identical** to `reports/h3-speed/baselines/864-stills/` (SSE RGB hash matches prior streamed 864 run `b976b4dc…`)
- Artifacts: `reports/h3-speed/stream/11-*`

### Part 1 — req **7** (token-reduction, post-fix attempt)

Uncommitted WIP on `h3-speed/token-reduction` in `h3.zig`: fold block-3 MLP gate before pool; `modRunsReduced` + `buildRowModReduced`; gathered `buildReducedRope` (h3c-style).

| Attempt | Result |
|---------|--------|
| `d68f7729` (subagent) | Fail `(3570,5376)` vs `(6885,5376)` after first `rows=7099→3784` |
| WIP rebuild #1 | Fail: apply MLP pending + row_mod; rope slice axis bug |
| WIP rebuild #2 | Fail: same `(6885,5376)` vs `(3570,5376)` at block 4 entry (6885 = full `video_rows`; 3570 = reduced video only) |

**Verdict: still FAIL** — one retry this session; no PSNR. Needs layout/video-segment awareness after pairing (not only row_mod + rope). Tests: `zig build check` pass; filter `token reduction pairs` **23/23** (includes `modRunsReduced` bar).

---

## Part 1 — token-reduction smoke (original subagent run)

| Field | Value |
|-------|--------|
| Branch | `h3-speed/token-reduction` @ `d68f7729` |
| Preflight | `approx_free_gib=32.9` |
| Body | `reports/h3-speed/bodies/req7.json` — resident, `token_reduction: true` |
| **Verdict** | **FAIL** |

```
[minimax-h3] token_reduction plan rows=7099->3784
[minimax-h3] token_reduction rows=7099->3784
[mlx] [broadcast_shapes] Shapes (3570,5376) and (6885,5376) cannot be broadcast.
```

---

## Part 2 — streaming review branch

| Field | Value |
|-------|--------|
| Branch | `h3-speed/block-streaming-review` from `h3-speed/base`, src-only, no `lib/` symlinks |
| Commit | `6d71f147` |
| `zig build check` | pass |
| Focused admission/stream tests | **23/23** |
| Full `zig build test` | not completed in subagent window; focused filter green |

Review fixes 2–12 + pack refusals: see subagent table in git message / prior advisor doc.

---

## Summary table (ideas)

| # | Idea | Status | Speed | Memory | Quality | Merge? |
|---|------|--------|-------|--------|---------|--------|
| 3 | Token reduction | req **7 fail** (WIP geometry; 6885 vs 3570 rows) | — | — | — | no |
| 4 | DiT block streaming | review branch; **req 11 ok** ~14.7 s/step | ~1.1× prior stream | **5.67 GiB** RSS | stills = baseline | no |
| 1 | Decode progress | prior GPU ok @ 864 (queue) | ~1.06× | — | byte-identical | pending |
| 2 | Layers | prior 416 ok (queue) | 1.43× | lower RSS | byte-identical | no |
| 5 | Facts | prior 864 stills ok (queue) | slight win | — | vs baseline | optional |

## Render queue (7 / 9 / 11)

| Req | Branch | Status |
|-----|--------|--------|
| 7 | `token-reduction` | **fail** (see above) |
| 9 | `token-reduction` | not run |
| 11 | `block-streaming-review` | **ok** (this follow-up) |

## Open items

1. Token reduction: align **video-segment** tensors (6885-row) with pooled sequence (3784 / 3570 video) through block 4+; re-run req **7** once.
2. Optional: full `zig build test -Doptimize=ReleaseFast` on `block-streaming-review` when RAM idle; paste total pass count here.
3. Commit or cherry-pick review branch + token WIP per owner (no merge/push per plan).