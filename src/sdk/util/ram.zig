//! MLX's reclaimable buffer-pool cap and the working set a streamed render holds outside its arrays.
//!
//! NO MLX: `build/plugins.zig` refuses a plugin `config.zig` that reaches the engine, and that config
//! prices the scheduler's reserve. The bill and the engine must agree on the same working set, so the
//! formula lives here, `mlx/state.zig` applies it, and both bills call it with the host's `ram_total`.

const std = @import("std");
const testing = std.testing;

const GB: u64 = 1 << 30;

/// PURE: the cap to put on MLX's reclaimable buffer pool for a box with `total_ram` bytes. 0 when the
/// RAM query failed — never clamp on bad data.
///
/// MLX's own default is `min(1.5 x working_set, 0.95 x RAM)` with a GC limit at `0.95 x working_set`
/// (`backend/metal/allocator.cpp`) — ~121 GB / ~91 GB on a 128 GB Mac, i.e. it does not trim until the
/// machine is already dead. Freed buffers are parked in that pool instead of going back to the OS, so
/// anything that frees never-repeating sizes in a loop (KV growth, decode transients) grows the process
/// footprint without moving `active_bytes` at all. Issue #110: 81.4 GB in Activity Monitor against
/// 19.6 GB in the panel.
///
/// RAM/16 is big enough for the step-to-step buffer reuse the pool exists for (8 GB on a 128 GB Mac) and
/// small enough that it can never be the footprint. The 2 GB floor keeps 8/16 GB machines from thrashing.
pub fn mlxCacheLimitBytes(total_ram: u64) u64 {
    if (total_ram == 0) return 0;
    return @max(2 * GB, @min(8 * GB, total_ram / 16));
}

/// PURE: resolve the cap from `MLX_SERVE_CACHE_LIMIT` (bytes) over the RAM-proportional default. `0`
/// means "leave MLX's default alone" — the same-boot A/B off-switch. Anything unparseable falls through
/// to the default rather than silently disabling the cap.
pub fn cacheLimitFromEnv(raw: ?[]const u8, total_ram: u64) u64 {
    if (raw) |v| {
        const trimmed = std.mem.trim(u8, v, " \t\r\n");
        if (std.fmt.parseInt(u64, trimmed, 10) catch null) |n| return n;
    }
    return mlxCacheLimitBytes(total_ram);
}

/// Host-side memory a streamed render holds that its arrays do not account for: the driver's own
/// allocations (command buffers, residency sets, the compiled-pipeline heap) on top of the process that
/// is already resident. Confirmed by measurement, not derived: across H3 streamed renders
/// (`footprint -p <pid> -f bytes`) the high-water sat this far above the summed array bill once the pool
/// cap was subtracted — 1.10 GiB on a plain render, 0.94 GiB with reference stills, 1.15 GiB with a
/// 107-frame reference video. 1.5 GiB is that measurement plus a quarter.
pub const STREAM_ALLOWANCE_BYTES: u64 = 3 * GB / 2;

/// PURE: the bytes a streamed render holds beyond its arrays — MLX's reclaimable pool plus the driver
/// allowance above. Billed on every pass of a streamed estimate.
///
/// The pool cap is a real high-water, not a worst case: MLX parks every freed buffer up to it, and this
/// process runs with that cap for its whole life (`applyMlxCacheLimit`). `MLX_SERVE_CACHE_LIMIT=0` is the
/// same-boot A/B off-switch that leaves MLX's own (0.95 x RAM) limit in place; it is billed at the
/// formula's cap anyway, because a debug lever is not a reason to reserve a machine's whole memory.
pub fn streamWorkingBytes(raw_cache_limit: ?[]const u8, total_ram: u64) u64 {
    const configured = cacheLimitFromEnv(raw_cache_limit, total_ram);
    const pool = if (configured == 0) mlxCacheLimitBytes(total_ram) else configured;
    return pool +| STREAM_ALLOWANCE_BYTES;
}

// ── tests ──

test "mlxCacheLimitBytes: RAM-proportional cap, 2 GB floor, 8 GB ceiling" {
    // MLX's own default is min(1.5 x working_set, 0.95 x RAM) — ~121 GB on a 128 GB Mac
    // (`backend/metal/allocator.cpp`), i.e. it will not trim until the machine is already dead.
    // RAM/16 keeps the pool big enough for step-to-step buffer reuse without letting it become the footprint.
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(128 * GB));
    try testing.expectEqual(4 * GB, mlxCacheLimitBytes(64 * GB));
    try testing.expectEqual(3 * GB, mlxCacheLimitBytes(48 * GB));
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(32 * GB)); // 2 GB exactly
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(16 * GB)); // floor
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(8 * GB)); // floor
    // Ceiling holds above 128 GB (Mac Studio / M3 Ultra 512 GB).
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(512 * GB));
    // A failed `hw.memsize` read is 0 — never clamp on bad data.
    try testing.expectEqual(@as(u64, 0), mlxCacheLimitBytes(0));
}

test "cacheLimitFromEnv: explicit bytes win, 0 disables, garbage falls through" {
    // The A/B off-switch: MLX_SERVE_CACHE_LIMIT=0 leaves MLX's default in place so the pre-#110 behavior
    // stays reachable in a same-boot A/B.
    try testing.expectEqual(@as(u64, 0), cacheLimitFromEnv("0", 128 * GB));
    try testing.expectEqual(@as(u64, 3 * GB), cacheLimitFromEnv("3221225472", 128 * GB));
    // Unset or unparseable → the RAM-proportional default.
    try testing.expectEqual(8 * GB, cacheLimitFromEnv(null, 128 * GB));
    try testing.expectEqual(8 * GB, cacheLimitFromEnv("lots", 128 * GB));
    try testing.expectEqual(8 * GB, cacheLimitFromEnv("", 128 * GB));
}

test "streamWorkingBytes: the pool cap plus the driver allowance, on a 48 GB box" {
    // 48 GiB / 16 = 3 GiB pool on the machine the H3 renders were measured on, plus 1.5 GiB driver.
    try testing.expectEqual(3 * GB + STREAM_ALLOWANCE_BYTES, streamWorkingBytes(null, 48 * GB));
    // A raised cap is billed as raised; a failed RAM read still bills the allowance only.
    try testing.expectEqual(1 * GB + STREAM_ALLOWANCE_BYTES, streamWorkingBytes("1073741824", 48 * GB));
    try testing.expectEqual(STREAM_ALLOWANCE_BYTES, streamWorkingBytes(null, 0));
    // The A/B off-switch keeps billing the formula's cap: a debug lever must not reserve 0.95 x RAM.
    try testing.expectEqual(3 * GB + STREAM_ALLOWANCE_BYTES, streamWorkingBytes("0", 48 * GB));
}
