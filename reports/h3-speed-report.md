# H3 speed report (updated 2026-12-08)

## Summary table

| # | Idea | Status | Speed change | Memory change | Quality verdict | Recommend merge? |
|---|------|--------|--------------|---------------|-----------------|------------------|
| 4 | DiT block streaming | built (gaps) | — | unproven | — | no |
| 1 | Decode-chunk progress | built | — | — | — | pending render |
| 2 | Fewer layers | partial | — | unproven | — | no |
| 3 | Token reduction | partial | — | — | — | no |
| 5 | Facts | built (tests) | — | — | — | optional |

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Base `h3-speed/base` @ `295ca209`.

## Item 4: stream DiT blocks

- Branch / commit: `h3-speed/block-streaming` @ `4bbf579f` (feature `df51bfb3`)
- What changed: `dit_stream.zig`, `admission.zig`, `h3.zig` (`loadDitStreaming`, `runBlocks` acquire/release), `plugin.zig` (`dit_streaming`, `admission_only`, w8a8 refusal), `sdk/weights/load.zig` skip callback
- Tests: `zig build check` **pass** on block-streaming after `4bbf579f`. `zig build test -Doptimize=ReleaseFast -Dtest-filter="dit stream"` **failed** (C++ expert-stream shim / kit step, not dit tests). In-file dit_stream tests **not verified green**.
- Renders: none (requests 10–15 need user yes)
- Numbers: none
- Quality: n/a
- Risks: no TE layer streaming yet; `@constCast` for streamer; `4bbf579f` includes worktree `lib/*` symlink churn — review before merge
- Recommendation: do not merge until TE streaming + parity + approved memory render
- H3 Timeline: document `dit_streaming` / `admission_only` JSON fields; show admission verdict
- Open questions: proceed with TE layer streaming next?

## Item 1: decode-chunk progress

- Branch / commit: `h3-speed/decode-progress` @ `79caf7b1`
- What changed: `vae.zig` `DecodeProgress`; `h3.zig` passes progress into decode
- Tests: unit test in `vae.zig` (event ordering plan); **not re-run** this session on branch
- Renders: request 1 not run
- Recommendation: merge candidate after one approved short render with progress lines
- H3 Timeline: "Finishing video…" from `Decoding video` steps (out of scope here)

## Item 2: fewer layers

- Branch / commit: `h3-speed/layers` @ `eac3efad`
- What changed: `geometry.zig` only (`activeDitBlocks`, refusals, tests)
- Tests: geometry tests **not run** this session
- Renders: 2–5 not run; load-only memory not measured
- Recommendation: do not merge — plugin/load path missing; report note: speed not memory win by itself
- Open questions: implement `layers` field + `MLX_SERVE_H3_LOAD_ONLY` next?

## Item 3: token reduction

- Branch / commit: `h3-speed/token-reduction` @ `5c6ae261`
- What changed: `token_reduction.zig` refusals + contract unit tests; **no** `runBlocks` forward
- Tests: **not run** (module not imported by test root)
- Renders: 7–9 not run
- Recommendation: do not merge

## Item 5: facts

- Branch / commit: `h3-speed/facts` @ `72334943`
- What changed: Keyframe comment; `temporalShape(240→243)`; `h3cPeakGib` comparison; audio ref guards
- Tests: **not run** this session on facts branch
- Renders: 16–19 not run (repeatability needs GPU)
- Recommendation: low-risk; run filtered tests then optional merge