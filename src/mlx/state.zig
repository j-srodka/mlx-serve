//! MLX allocator cache limit

const std = @import("std");
const env = @import("../env.zig");
const mlx = @import("ffi.zig");
const log = @import("../sdk/util/log.zig");
const metrics = @import("../sdk/util/system.zig");
const ram = @import("../sdk/util/ram.zig");
const testing = std.testing;

/// The cap formula and its env override are pure and live in `sdk/util/ram.zig`: a plugin's `config.zig`
/// prices the same working set and may not reach MLX.
pub const mlxCacheLimitBytes = ram.mlxCacheLimitBytes;
pub const mlxCacheLimitFromEnv = ram.cacheLimitFromEnv;

/// Impure wrapper: apply the cap to the live MLX allocator. Called ONCE from
/// `main()`, above every subcommand branch — not per serve path, because a
/// hand-rolled per-path config is exactly how `runHeadlessServe` (the mode the
/// app always launches) came to silently eat the `--pld*` flags.
///
/// Never RAISES a tighter existing cap: `scheduler.runGenRequests` drops the pool
/// to 1 GB on small-RAM machines during media gen, and iOS boots at 384 MB.
pub fn applyMlxCacheLimit() void {
    const cap = mlxCacheLimitFromEnv(env.span(.MLX_SERVE_CACHE_LIMIT), metrics.getTotalMemBytes());
    if (cap == 0) return;
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(cap));
    if (prev < cap) {
        var tmp: usize = 0;
        _ = mlx.mlx_set_cache_limit(&tmp, prev);
        return;
    }
    log.info("[mem] MLX buffer-pool cap {d} MB (was {d} MB)\n", .{ cap >> 20, prev >> 20 });
}

/// v0.33 routes a large affine qmm to an int8 MMA path; pin to fp until the contract proves it.
/// Every production entry point (main, iOS) calls this so a new one cannot miss the pin.
/// The test process sets the variable unconditionally (it must win over an operator value).
pub fn applyMlxInt8Pin() void {
    if (env.get(.MLX_ENABLE_INT8_QMM) == null) env.set(.MLX_ENABLE_INT8_QMM, "0");
}

// ── tests ──

test "mlxCacheLimitBytes: RAM-proportional cap, 2 GB floor, 8 GB ceiling" {
    const GB: u64 = 1 << 30;
    // MLX's own default is min(1.5 x working_set, 0.95 x RAM) — ~121 GB on a
    // 128 GB Mac (`backend/metal/allocator.cpp`), i.e. it will not trim until
    // the machine is already dead. RAM/16 keeps the pool big enough for
    // step-to-step buffer reuse without letting it become the footprint.
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(128 * GB));
    try testing.expectEqual(4 * GB, mlxCacheLimitBytes(64 * GB));
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(32 * GB)); // 2 GB exactly
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(16 * GB)); // floor
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(8 * GB)); // floor
    // Ceiling holds above 128 GB (Mac Studio / M3 Ultra 512 GB).
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(512 * GB));
    // A failed `hw.memsize` read is 0 — never clamp on bad data.
    try testing.expectEqual(@as(u64, 0), mlxCacheLimitBytes(0));
}

test "mlxCacheLimitFromEnv: explicit bytes win, 0 disables, garbage falls through" {
    const GB: u64 = 1 << 30;
    // The A/B off-switch: MLX_SERVE_CACHE_LIMIT=0 leaves MLX's default in
    // place so the pre-#110 behavior stays reachable in a same-boot A/B.
    try testing.expectEqual(@as(u64, 0), mlxCacheLimitFromEnv("0", 128 * GB));
    try testing.expectEqual(@as(u64, 3 * GB), mlxCacheLimitFromEnv("3221225472", 128 * GB));
    // Unset or unparseable → the RAM-proportional default.
    try testing.expectEqual(8 * GB, mlxCacheLimitFromEnv(null, 128 * GB));
    try testing.expectEqual(8 * GB, mlxCacheLimitFromEnv("lots", 128 * GB));
    try testing.expectEqual(8 * GB, mlxCacheLimitFromEnv("", 128 * GB));
}

test "the test process runs under the server's MLX buffer-pool cap" {
    const cap = mlxCacheLimitFromEnv(env.span(.MLX_SERVE_CACHE_LIMIT), metrics.getTotalMemBytes());
    if (cap == 0) return error.SkipZigTest;
    var now: usize = 0;
    _ = mlx.mlx_set_cache_limit(&now, cap);
    defer _ = mlx.mlx_set_cache_limit(&now, now);
    try testing.expect(now <= cap);
}
