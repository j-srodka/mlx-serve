# H3 speed report (updated 2026-12-08)

Worktree: `/Users/jsrodka/Github/mlx-serve-speed`. Base `h3-speed/base` @ `295ca209`. No GPU renders this session.

## Summary table

| # | Idea | Status | Speed change | Memory change | Quality verdict | Recommend merge? |
|---|------|--------|--------------|---------------|-----------------|------------------|
| 4 | DiT block streaming + TE layers | built | — | unproven | — | no |
| 1 | Decode-chunk progress | built | — | — | — | pending render |
| 2 | Fewer layers | built (wire) | — | bill scaled | — | no |
| 3 | Token reduction | MLX paired | — | — | unproven | no |
| 5 | Facts | built (tests) | — | — | — | optional |

## Tests (this session)

| Command | Result |
|---------|--------|
| `zig build check` on `h3-speed/block-streaming` | **pass** (Sema); final link/test shard still hits missing `mlx/c/private/array.h` in expert-stream C++ shim |
| `zig build check` on `h3-speed/layers` | **pass** (Sema); same kit/shim noise on `zig build test` link |
| `zig build check` on `h3-speed/token-reduction` | **pass** (Sema) |
| `zig build test -Doptimize=ReleaseFast -Dtest-filter="te stream"` | **35/35 passed** (filtered); kit WriteFile step failed afterward |
| `zig build test -Doptimize=ReleaseFast -Dtest-filter="token reduction"` | filtered tests run; kit step failed (same shim) |
| `dit stream` / `admission` in-file tests | compile via check; not re-counted green in isolation |

Parent repo untouched (no symlink test workaround).

## Item 4: stream DiT blocks + TE layers

- Branch: `h3-speed/block-streaming` @ **`e201a81c`**
- What changed (since `ea5845d`): `te_stream.zig` (layer skip filter, `maxLayerBytes`); TE `loadEmbedOnly` + per-layer load in `encodeItemsOpt` when `dit_streaming`; admission on every `dit_streaming` generate (`busy` / `cannot` before load); admission JSON unit test
- Memory: encode path no longer loads all 50 TE layers when streaming (one layer per forward); vision still loads tower when needed
- Gaps: no GPU peak proof; DiT block forward parity test still header/plan only
- Recommendation: memory render + in-file tests green on a machine with working kit MLX private headers

## Item 1: decode-chunk progress

- Branch: `h3-speed/decode-progress` @ **`79caf7b1`**
- Unchanged this session
- Recommendation: one short render with decode progress lines

## Item 2: fewer layers

- Branch: `h3-speed/layers` @ **`264633df`**
- What changed: `layers` JSON field; gate scores in `precomputeAdaln`; `block_mask` skip in `runBlocks` / `evalWeights`; dropped `BlockW` deinit; `ditBillForLayers`; `MLX_SERVE_H3_LOAD_ONLY` + `H3LoadOnly` early exit; geometry `activeDitBlocks` @ `eac3efad`
- Recommendation: load-only memory A/B before merge; quality A/B at 45 layers

## Item 3: token reduction

- Branch: `h3-speed/token-reduction` @ **(see commit below)**
- What changed: h3c-style CPU maps + MLX pool (after block 3) / delta restore (block 30 or 40); `PackedLayout.tokenReductionLayoutInput`; refusals for VSA, split, fast/bcast; unit tests on maps (no GPU render)
- Gaps: no denoise timing proof; ref2va-heavy layouts fail `planFromLayout` when video does not end the sequence; enter/leave skipped under row split/VSA (refused or disabled)
- Recommendation: quality/speed A/B at 864×480 and 416×768 before merge claim

## Item 5: facts

- Branch: `h3-speed/facts` @ **`72334943`**
- Unchanged this session

## Branch SHAs

| Branch | HEAD |
|--------|------|
| `h3-speed/block-streaming` | `e201a81c` |
| `h3-speed/layers` | `264633df` |
| `h3-speed/token-reduction` | `11476bcb` |
| `h3-speed/decode-progress` | `79caf7b1` |
| `h3-speed/facts` | `72334943` |