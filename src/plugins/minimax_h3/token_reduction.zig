//! Opt-in horizontal token pairing after block 3 (h3c contract). Refusals,
//! CPU maps, and MLX pool/restore; `runBlocks` in h3.zig calls enter/leave.
//! Contract ported from janishar/helmstudio `runner_service/vendor/h3c/h3_dit.c`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");

const S = mlx.mlx_stream;
pub const baseline_none: u32 = std.math.maxInt(u32);

pub const LayoutInput = struct {
    seq_len: u32,
    video_target_start: u32,
    video_rows: u32,
    latent_t: u32,
    latent_h: u32,
    latent_w: u32,
};

pub const Plan = struct {
    video_target_start: u32,
    full_rows: u32,
    reduced_rows: u32,
    baseline_rows: u32,
    spatial_width: u32,
    pairs_first: []u32,
    pairs_second: []u32,
    baseline_for_reduced: []u32,
    parents: []u32,

    pub fn deinit(self: *Plan, allocator: std.mem.Allocator) void {
        allocator.free(self.pairs_first);
        allocator.free(self.pairs_second);
        allocator.free(self.baseline_for_reduced);
        allocator.free(self.parents);
        self.* = undefined;
    }
};

pub const State = struct {
    paired: bool = false,
    original: mlx.mlx_array = .{ .ctx = null },
    baseline: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *State) void {
        if (self.original.ctx != null) _ = mlx.mlx_array_free(self.original);
        if (self.baseline.ctx != null) _ = mlx.mlx_array_free(self.baseline);
        self.* = .{};
    }

    pub fn enterAfterBlock3(self: *State, h: *mlx.mlx_array, plan: *const Plan, a: std.mem.Allocator, s: S) !void {
        if (self.paired) return;
        self.original = try mlxContig(h.*, s);
        var reduced_parts: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (reduced_parts.items) |p| _ = mlx.mlx_array_free(p);
            reduced_parts.deinit(a);
        }
        var baseline_parts: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (baseline_parts.items) |p| _ = mlx.mlx_array_free(p);
            baseline_parts.deinit(a);
        }
        for (0..plan.reduced_rows) |ri| {
            const f = plan.pairs_first[ri];
            const se = plan.pairs_second[ri];
            const row: mlx.mlx_array = if (f == se) blk: {
                break :blk try mlxSliceRows(h.*, @intCast(f), @intCast(f + 1), s);
            } else blk: {
                const r0 = try mlxSliceRows(h.*, @intCast(f), @intCast(f + 1), s);
                defer _ = mlx.mlx_array_free(r0);
                const r1 = try mlxSliceRows(h.*, @intCast(se), @intCast(se + 1), s);
                defer _ = mlx.mlx_array_free(r1);
                const avg = try mlxRowAvg(r0, r1, s);
                // The baseline entry owns its own contiguous copy; `avg` is the reduced row and is
                // owned here until it lands in `reduced_parts`, so a failed append releases both.
                const base_row = mlxContig(avg, s) catch |e| {
                    _ = mlx.mlx_array_free(avg);
                    return e;
                };
                baseline_parts.append(a, base_row) catch |e| {
                    _ = mlx.mlx_array_free(base_row);
                    _ = mlx.mlx_array_free(avg);
                    return e;
                };
                break :blk avg;
            };
            reduced_parts.append(a, row) catch |e| {
                _ = mlx.mlx_array_free(row);
                return e;
            };
        }
        const new_h = try mlxConcat(reduced_parts.items, 0, s);
        _ = mlx.mlx_array_free(h.*);
        h.* = new_h;
        if (baseline_parts.items.len > 0) self.baseline = try mlxConcat(baseline_parts.items, 0, s);
        self.paired = true;
    }

    pub fn leaveBeforeRestore(self: *State, h: *mlx.mlx_array, plan: *const Plan, a: std.mem.Allocator, s: S) !void {
        if (!self.paired) return;
        var out_parts: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (out_parts.items) |p| _ = mlx.mlx_array_free(p);
            out_parts.deinit(a);
        }
        for (0..plan.full_rows) |row| {
            const parent = plan.parents[row];
            const pred = try mlxSliceRows(h.*, @intCast(parent), @intCast(parent + 1), s);
            defer _ = mlx.mlx_array_free(pred);
            const restored: mlx.mlx_array = if (row < plan.video_target_start) blk: {
                break :blk try mlxContig(pred, s);
            } else blk: {
                const bix = plan.baseline_for_reduced[parent];
                if (bix == baseline_none) break :blk try mlxContig(pred, s);
                const base_row = try mlxSliceRows(self.baseline, @intCast(bix), @intCast(bix + 1), s);
                defer _ = mlx.mlx_array_free(base_row);
                const orig_row = try mlxSliceRows(self.original, @intCast(row), @intCast(row + 1), s);
                defer _ = mlx.mlx_array_free(orig_row);
                // h3c: f32 (pred - baseline) + original, one bf16 store. Rounding the
                // delta first (257 → 256) shifts the restored pair.
                break :blk try mlxRestoreRow(orig_row, pred, base_row, s);
            };
            out_parts.append(a, restored) catch |e| {
                _ = mlx.mlx_array_free(restored);
                return e;
            };
        }
        const full = try mlxConcat(out_parts.items, 0, s);
        _ = mlx.mlx_array_free(h.*);
        h.* = full;
        self.deinit();
    }
};

/// The reduced domain restores before block 40, so a model needs MORE blocks than that; a
/// request cannot ask for a different depth (the body's `layers` never selects blocks).
pub const MIN_STACK_BLOCKS: u32 = 40;

pub fn tokenReductionRefusal(width: u32, height: u32, blocks: u32, fast: bool) ?[]const u8 {
    const tw = width / 32;
    const th = height / 32;
    if (tw == 8 and th == 8) return "token_reduction is refused at 256x256 (8x8 tokens)";
    if (blocks <= MIN_STACK_BLOCKS) return "token_reduction needs a model with more than 40 blocks";
    if (fast) return "token_reduction cannot be combined with fast: true";
    return null;
}

/// Odd target-video width leaves a singleton column (864→27, 416→13).
pub fn oddVideoTokenColumns(width: u32) bool {
    return (width / 32) % 2 == 1;
}

/// Restore before block 40 for the first ceil(steps/2) steps, then before block 30.
pub fn restoreBlockIndex(step: u32, steps: u32) u32 {
    const deep_steps = steps / 2 + steps % 2;
    return if (step < deep_steps) 40 else 30;
}

pub fn poolSources(video_target_start: u32, spatial_width: u32, reduced_row: u32) struct { first: u32, second: u32 } {
    if (reduced_row < video_target_start) return .{ .first = reduced_row, .second = reduced_row };
    const reduced_width = (spatial_width + 1) / 2;
    const local = reduced_row - video_target_start;
    const source = video_target_start + (local / reduced_width) * spatial_width + (local % reduced_width) * 2;
    const w_off = (source - video_target_start) % spatial_width;
    const second = source + if (w_off + 1 < spatial_width) @as(u32, 1) else 0;
    return .{ .first = source, .second = second };
}

pub fn reducedParent(video_target_start: u32, spatial_width: u32, full_row: u32) u32 {
    if (full_row < video_target_start) return full_row;
    const reduced_width = (spatial_width + 1) / 2;
    const local = full_row - video_target_start;
    return video_target_start + (local / spatial_width) * reduced_width + (local % spatial_width) / 2;
}

pub fn planFromLayout(allocator: std.mem.Allocator, in: LayoutInput) !?Plan {
    const patch_h: u32 = 2;
    const patch_w: u32 = 2;
    if (in.latent_h % patch_h != 0 or in.latent_w % patch_w != 0) return null;
    const spatial_height = in.latent_h / patch_h;
    const spatial_width = in.latent_w / patch_w;
    if (spatial_height == 0 or spatial_width == 0) return null;
    const expect_video = in.latent_t * spatial_height * spatial_width;
    if (expect_video != in.video_rows) return null;
    if (in.video_target_start + in.video_rows != in.seq_len) return null;

    const reduced_width = (spatial_width + 1) / 2;
    const reduced_video = in.latent_t * spatial_height * reduced_width;
    const reduced_rows = in.video_target_start + reduced_video;
    const baseline_rows = in.video_rows - reduced_video;

    var pairs_first = try allocator.alloc(u32, reduced_rows);
    errdefer allocator.free(pairs_first);
    var pairs_second = try allocator.alloc(u32, reduced_rows);
    errdefer allocator.free(pairs_second);
    var baseline_for_reduced = try allocator.alloc(u32, reduced_rows);
    errdefer allocator.free(baseline_for_reduced);
    var parents = try allocator.alloc(u32, in.seq_len);
    errdefer allocator.free(parents);

    var baseline_cursor: u32 = 0;
    for (0..reduced_rows) |ri| {
        const rr: u32 = @intCast(ri);
        const p = poolSources(in.video_target_start, spatial_width, rr);
        pairs_first[ri] = p.first;
        pairs_second[ri] = p.second;
        if (rr >= in.video_target_start and p.first != p.second) {
            baseline_for_reduced[ri] = baseline_cursor;
            baseline_cursor += 1;
        } else baseline_for_reduced[ri] = baseline_none;
    }
    if (baseline_cursor != baseline_rows) {
        allocator.free(pairs_first);
        allocator.free(pairs_second);
        allocator.free(baseline_for_reduced);
        allocator.free(parents);
        return null;
    }
    for (0..in.seq_len) |row| parents[row] = reducedParent(in.video_target_start, spatial_width, @intCast(row));

    return .{
        .video_target_start = in.video_target_start,
        .full_rows = in.seq_len,
        .reduced_rows = reduced_rows,
        .baseline_rows = baseline_rows,
        .spatial_width = spatial_width,
        .pairs_first = pairs_first,
        .pairs_second = pairs_second,
        .baseline_for_reduced = baseline_for_reduced,
        .parents = parents,
    };
}

fn mlxContig(x: mlx.mlx_array, s: S) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&o, x, false, s));
    return o;
}

fn mlxSliceRows(x: mlx.mlx_array, lo: c_int, hi: c_int, s: S) !mlx.mlx_array {
    const shp = mlx.getShape(x);
    var start = [_]c_int{ lo, 0 };
    var stop = [_]c_int{ hi, @intCast(shp[1]) };
    var step = [_]c_int{ 1, 1 };
    var o = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_slice(&o, x, &start, 2, &stop, 2, &step, 2, s));
    return mlxContig(o, s);
}

fn mlxConcat(arrs: []const mlx.mlx_array, axis: c_int, s: S) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (arrs) |a| _ = mlx.mlx_vector_array_append_value(vec, a);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, axis, s));
    return o;
}

fn mlxAdd(a: mlx.mlx_array, b: mlx.mlx_array, s: S) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&o, a, b, s));
    return o;
}

fn mlxSub(a: mlx.mlx_array, b: mlx.mlx_array, s: S) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_subtract(&o, a, b, s));
    return o;
}

fn mlxMulScalar(a: mlx.mlx_array, v: f32, s: S) !mlx.mlx_array {
    const c = mlx.mlx_array_new_float(v);
    defer _ = mlx.mlx_array_free(c);
    var cv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cv);
    try mlx.check(mlx.mlx_astype(&cv, c, mlx.mlx_array_dtype(a), s));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&o, a, cv, s));
    return o;
}

fn mlxRowAvg(a: mlx.mlx_array, b: mlx.mlx_array, s: S) !mlx.mlx_array {
    const sum = try mlxAdd(a, b, s);
    defer _ = mlx.mlx_array_free(sum);
    return mlxMulScalar(sum, 0.5, s);
}

fn mlxAs(x: mlx.mlx_array, dt: mlx.mlx_dtype, s: S) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, x, dt, s));
    return o;
}

/// `original + (prediction - baseline)` in f32, then one cast back to `orig`'s dtype.
fn mlxRestoreRow(orig: mlx.mlx_array, pred: mlx.mlx_array, base: mlx.mlx_array, s: S) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(orig);
    const o = try mlxAs(orig, .float32, s);
    defer _ = mlx.mlx_array_free(o);
    const p = try mlxAs(pred, .float32, s);
    defer _ = mlx.mlx_array_free(p);
    const b = try mlxAs(base, .float32, s);
    defer _ = mlx.mlx_array_free(b);
    const delta = try mlxSub(p, b, s);
    defer _ = mlx.mlx_array_free(delta);
    const sum = try mlxAdd(o, delta, s);
    defer _ = mlx.mlx_array_free(sum);
    return mlxAs(sum, dt, s);
}

const testing = std.testing;

test "token reduction refusal reads the CHECKPOINT's depth, not a body field" {
    try testing.expect(tokenReductionRefusal(256, 256, 50, false) != null);
    // A shallow model is refused with nothing in the request to say so.
    try testing.expect(tokenReductionRefusal(864, 480, 40, false) != null);
    try testing.expect(tokenReductionRefusal(864, 480, 4, false) != null);
    try testing.expectEqualStrings("token_reduction needs a model with more than 40 blocks", tokenReductionRefusal(864, 480, 1, false).?);
    try testing.expect(tokenReductionRefusal(864, 480, 50, false) == null);
    try testing.expect(tokenReductionRefusal(864, 480, 41, false) == null);
    try testing.expect(tokenReductionRefusal(864, 480, 50, true) != null);
}

test "token reduction odd width columns" {
    try testing.expect(oddVideoTokenColumns(864));
    try testing.expect(oddVideoTokenColumns(416));
    try testing.expect(!oddVideoTokenColumns(512));
}

test "token reduction restore block index splits even and odd schedules" {
    const cases = [_]struct { steps: u32, deep: u32 }{
        .{ .steps = 1, .deep = 1 },
        .{ .steps = 2, .deep = 1 },
        .{ .steps = 3, .deep = 2 },
        .{ .steps = 6, .deep = 3 },
        .{ .steps = 7, .deep = 4 },
        .{ .steps = 8, .deep = 4 },
        .{ .steps = 21, .deep = 11 },
        .{ .steps = 30, .deep = 15 },
        .{ .steps = 100, .deep = 50 },
    };
    for (cases) |case| {
        for (0..case.steps) |step| {
            const expected: u32 = if (step < case.deep) 40 else 30;
            try testing.expectEqual(expected, restoreBlockIndex(@intCast(step), case.steps));
        }
    }
}

test "token reduction restore block index preserves h3c at twenty steps" {
    for (0..20) |step| {
        const expected: u32 = if (step < 10) 40 else 30;
        try testing.expectEqual(expected, restoreBlockIndex(@intCast(step), 20));
    }
}

test "token reduction plan even width halves video rows" {
    const a = testing.allocator;
    const spatial_w: u32 = 16;
    const spatial_h: u32 = 8;
    const latent_t: u32 = 2;
    const video_rows = latent_t * spatial_h * spatial_w;
    const prefix: u32 = 100;
    const in: LayoutInput = .{
        .seq_len = prefix + video_rows,
        .video_target_start = prefix,
        .video_rows = video_rows,
        .latent_t = latent_t,
        .latent_h = spatial_h * 2,
        .latent_w = spatial_w * 2,
    };
    var plan = (try planFromLayout(a, in)).?;
    defer plan.deinit(a);
    const reduced_video = latent_t * spatial_h * (spatial_w / 2);
    try testing.expectEqual(prefix + reduced_video, plan.reduced_rows);
}

test "token reduction plan odd width keeps singleton column" {
    const a = testing.allocator;
    const spatial_w: u32 = 27;
    const spatial_h: u32 = 15;
    const latent_t: u32 = 17;
    const video_rows = latent_t * spatial_h * spatial_w;
    const prefix: u32 = 64;
    const in: LayoutInput = .{
        .seq_len = prefix + video_rows,
        .video_target_start = prefix,
        .video_rows = video_rows,
        .latent_t = latent_t,
        .latent_h = spatial_h * 2,
        .latent_w = spatial_w * 2,
    };
    var plan = (try planFromLayout(a, in)).?;
    defer plan.deinit(a);
    const last_pair = poolSources(prefix, spatial_w, plan.reduced_rows - 1);
    try testing.expectEqual(last_pair.first, last_pair.second);
}

test "token reduction restore parent maps pair siblings" {
    const a = testing.allocator;
    const vs: u32 = 10;
    const spatial_w: u32 = 4;
    const video_rows = 1 * 1 * spatial_w;
    const in: LayoutInput = .{
        .seq_len = vs + video_rows,
        .video_target_start = vs,
        .video_rows = video_rows,
        .latent_t = 1,
        .latent_h = 2,
        .latent_w = spatial_w * 2,
    };
    var plan = (try planFromLayout(a, in)).?;
    defer plan.deinit(a);
    try testing.expectEqual(plan.parents[vs + 0], vs + 0);
    try testing.expectEqual(plan.parents[vs + 1], vs + 0);
}

fn readF32(a: std.mem.Allocator, x: mlx.mlx_array, s: S) ![]f32 {
    const f = try mlxAs(x, .float32, s);
    defer _ = mlx.mlx_array_free(f);
    const c = try mlxContig(f, s);
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_array_eval(c));
    const n: usize = @intCast(mlx.mlx_array_size(c));
    const raw = mlx.mlx_array_data_float32(c) orelse return error.NoData;
    return a.dupe(f32, raw[0..n]);
}

fn gridValue(t: u32, y: u32, x: u32, k: u32) f32 {
    return @floatFromInt(10000 * t + 100 * y + x + k);
}

const Grid = struct { prefix: u32, latent_t: u32, spatial_h: u32, spatial_w: u32, kdim: u32 };

fn gridCoords(g: Grid, full_row: u32) struct { t: u32, y: u32, x: u32 } {
    const local = full_row - g.prefix;
    const frame = g.spatial_h * g.spatial_w;
    return .{ .t = local / frame, .y = (local % frame) / g.spatial_w, .x = local % g.spatial_w };
}

fn fillGrid(buf: []f32, g: Grid) void {
    for (0..g.prefix) |r| for (0..g.kdim) |k| {
        buf[r * g.kdim + k] = -1000 - @as(f32, @floatFromInt(r));
    };
    var row: u32 = g.prefix;
    for (0..g.latent_t) |t| for (0..g.spatial_h) |y| for (0..g.spatial_w) |x| {
        for (0..g.kdim) |k| buf[row * g.kdim + k] = gridValue(@intCast(t), @intCast(y), @intCast(x), @intCast(k));
        row += 1;
    };
}

fn expectGradientRoundTrip(g: Grid, mutate: bool) !void {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const video = g.latent_t * g.spatial_h * g.spatial_w;
    var plan = (try planFromLayout(a, .{
        .seq_len = g.prefix + video,
        .video_target_start = g.prefix,
        .video_rows = video,
        .latent_t = g.latent_t,
        .latent_h = g.spatial_h * 2,
        .latent_w = g.spatial_w * 2,
    })) orelse return error.TestExpectedError;
    defer plan.deinit(a);

    const n = plan.full_rows * g.kdim;
    const orig = try a.alloc(f32, n);
    defer a.free(orig);
    fillGrid(orig, g);
    var h = mlx.mlx_array_new_data(orig.ptr, &[_]c_int{ @intCast(plan.full_rows), @intCast(g.kdim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(h);
    var st: State = .{};
    defer st.deinit();
    try st.enterAfterBlock3(&h, &plan, a, s);

    const pooled = try readF32(a, h, s);
    defer a.free(pooled);
    try testing.expectEqual(plan.reduced_rows * g.kdim, @as(u32, @intCast(pooled.len)));
    const rw = (g.spatial_w + 1) / 2;
    const frame = g.spatial_h * g.spatial_w;
    for (0..g.prefix) |ri| for (0..g.kdim) |k| {
        try testing.expectApproxEqAbs(orig[ri * g.kdim + k], pooled[ri * g.kdim + k], 1e-4);
    };
    var seen: u32 = g.prefix;
    for (0..g.latent_t) |t| for (0..g.spatial_h) |y| for (0..rw) |px| {
        const even: u32 = @intCast(px * 2);
        const first = g.prefix + @as(u32, @intCast(t)) * frame + @as(u32, @intCast(y)) * g.spatial_w + even;
        const second = if (even + 1 < g.spatial_w) first + 1 else first;
        const c0 = gridCoords(g, first);
        const c1 = gridCoords(g, second);
        try testing.expectEqual(c0.t, c1.t);
        try testing.expectEqual(c0.y, c1.y);
        if (even + 1 < g.spatial_w) try testing.expectEqual(c0.x + 1, c1.x) else {
            try testing.expectEqual(first, second);
            try testing.expectEqual(g.spatial_w - 1, c0.x);
        }
        for (0..g.kdim) |k| {
            const got = pooled[seen * g.kdim + k];
            if (first == second) {
                try testing.expectApproxEqAbs(orig[first * g.kdim + k], got, 1e-4);
            } else {
                const avg = (orig[first * g.kdim + k] + orig[second * g.kdim + k]) * 0.5;
                try testing.expectApproxEqAbs(avg, got, 1e-4);
            }
        }
        seen += 1;
    };
    try testing.expectEqual(plan.reduced_rows, seen);

    var delta_host: []f32 = &.{};
    if (mutate) {
        delta_host = try a.alloc(f32, plan.reduced_rows * g.kdim);
        for (0..plan.reduced_rows) |ri| for (0..g.kdim) |k| {
            delta_host[ri * g.kdim + k] = @floatFromInt(ri + 1);
        };
        const d = mlx.mlx_array_new_data(delta_host.ptr, &[_]c_int{ @intCast(plan.reduced_rows), @intCast(g.kdim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(d);
        const summed = try mlxAdd(h, d, s);
        try mlx.check(mlx.mlx_array_eval(summed));
        _ = mlx.mlx_array_free(h);
        h = summed;
    }
    defer if (mutate) a.free(delta_host);

    try st.leaveBeforeRestore(&h, &plan, a, s);
    const back = try readF32(a, h, s);
    defer a.free(back);
    try testing.expectEqual(n, @as(u32, @intCast(back.len)));
    const rw_back = (g.spatial_w + 1) / 2;
    for (0..plan.full_rows) |row| {
        const parent: u32 = if (row < g.prefix) @intCast(row) else blk: {
            const local = @as(u32, @intCast(row)) - g.prefix;
            break :blk g.prefix + (local / g.spatial_w) * rw_back + (local % g.spatial_w) / 2;
        };
        const add: f32 = if (mutate) delta_host[parent * g.kdim] else 0;
        for (0..g.kdim) |k| try testing.expectApproxEqAbs(orig[row * g.kdim + k] + add, back[row * g.kdim + k], 1e-3);
    }
}

test "token reduction spatial gradient pools on its own axis and restores" {
    const small: Grid = .{ .prefix = 3, .latent_t = 2, .spatial_h = 2, .spatial_w = 3, .kdim = 2 };
    try expectGradientRoundTrip(small, false);
    const req7: Grid = .{ .prefix = 4, .latent_t = 17, .spatial_h = 15, .spatial_w = 27, .kdim = 1 };
    try expectGradientRoundTrip(req7, false);
}

test "token reduction restore adds each reduced row's own delta" {
    const small: Grid = .{ .prefix = 3, .latent_t = 2, .spatial_h = 2, .spatial_w = 3, .kdim = 2 };
    try expectGradientRoundTrip(small, true);
}

test "token reduction pool and restore leave the caller's array in place when a list insert fails" {
    // `enterAfterBlock3`/`leaveBeforeRestore` build their parts in allocator lists. A failed append
    // must not half-enter the state or hand back a freed array: the row handles are owned by the
    // scope until the list takes them, and `h.*` is replaced only once every append succeeded.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const prefix: u32 = 2;
    const spatial_w: u32 = 3;
    var plan = (try planFromLayout(testing.allocator, .{
        .seq_len = prefix + 3,
        .video_target_start = prefix,
        .video_rows = 3,
        .latent_t = 1,
        .latent_h = 2,
        .latent_w = spatial_w * 2,
    })) orelse return error.TestExpectedError;
    defer plan.deinit(testing.allocator);

    // Fail every allocator index in turn: each append point gets its turn to fail.
    var fails: usize = 0;
    var index: usize = 0;
    while (index < 24) : (index += 1) {
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = index });
        const fa = failing.allocator();
        var hbuf = [_]f32{ 1, 1, 3, 3, 10, 10, 20, 20, 30, 30 };
        var h = mlx.mlx_array_new_data(&hbuf, &[_]c_int{ 5, 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(h);
        var st: State = .{};
        defer st.deinit();
        if (st.enterAfterBlock3(&h, &plan, fa, s)) |_| continue else |_| {}
        fails += 1;
        // Nothing was entered, the input is untouched, and a retry on a good allocator works.
        try testing.expect(!st.paired);
        try testing.expectEqual(@as(c_int, 5), mlx.getShape(h)[0]);
        var retry: State = .{};
        defer retry.deinit();
        try retry.enterAfterBlock3(&h, &plan, testing.allocator, s);
        try testing.expectEqual(@as(u32, plan.reduced_rows), @as(u32, @intCast(mlx.getShape(h)[0])));
    }
    try testing.expect(fails > 0);
}

test "token reduction bf16 restore rounds the sum once" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var plan = (try planFromLayout(a, .{
        .seq_len = 2,
        .video_target_start = 0,
        .video_rows = 2,
        .latent_t = 1,
        .latent_h = 2,
        .latent_w = 4,
    })) orelse return error.TestExpectedError;
    defer plan.deinit(a);
    try testing.expectEqual(@as(u32, 1), plan.reduced_rows);

    var raw = [_]f32{ -256, 254 };
    const f32h = mlx.mlx_array_new_data(&raw, &[_]c_int{ 2, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(f32h);
    var h = try mlxAs(f32h, .bfloat16, s);
    defer _ = mlx.mlx_array_free(h);
    var st: State = .{};
    defer st.deinit();
    try st.enterAfterBlock3(&h, &plan, a, s);
    var pred = [_]f32{256};
    const pf = mlx.mlx_array_new_data(&pred, &[_]c_int{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(pf);
    const pb = try mlxAs(pf, .bfloat16, s);
    _ = mlx.mlx_array_free(h);
    h = pb;
    try st.leaveBeforeRestore(&h, &plan, a, s);
    const got = try readF32(a, h, s);
    defer a.free(got);
    try testing.expectEqual(@as(usize, 2), got.len);
    try testing.expectApproxEqAbs(@as(f32, 1), got[0], 0);
    try testing.expectApproxEqAbs(@as(f32, 512), got[1], 0);
}
