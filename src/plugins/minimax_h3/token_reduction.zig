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
                try baseline_parts.append(a, try mlxContig(avg, s));
                break :blk avg;
            };
            try reduced_parts.append(a, row);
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
                const delta = try mlxSub(pred, base_row, s);
                defer _ = mlx.mlx_array_free(delta);
                break :blk try mlxAdd(orig_row, delta, s);
            };
            try out_parts.append(a, restored);
        }
        const full = try mlxConcat(out_parts.items, 0, s);
        _ = mlx.mlx_array_free(h.*);
        h.* = full;
        self.deinit();
    }
};

pub fn tokenReductionRefusal(width: u32, height: u32, layers: ?u32, fast: bool) ?[]const u8 {
    const tw = width / 32;
    const th = height / 32;
    if (tw == 8 and th == 8) return "token_reduction is refused at 256x256 (8x8 tokens)";
    if (layers) |l| if (l <= 40) return "token_reduction with layers at or below 40 is refused";
    if (fast) return "token_reduction cannot be combined with fast: true";
    return null;
}

/// Odd target-video width leaves a singleton column (864→27, 416→13).
pub fn oddVideoTokenColumns(width: u32) bool {
    return (width / 32) % 2 == 1;
}

/// Restore timing: early restore before block 40 when step < 10.
pub fn restoreBlockIndex(step: u32, steps: u32) u32 {
    _ = steps;
    return if (step < 10) 40 else 30;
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

const testing = std.testing;

test "token reduction refusal at 256² and layers 40" {
    try testing.expect(tokenReductionRefusal(256, 256, null, false) != null);
    try testing.expect(tokenReductionRefusal(864, 480, 40, false) != null);
    try testing.expect(tokenReductionRefusal(864, 480, null, false) == null);
    try testing.expect(tokenReductionRefusal(864, 480, 45, false) == null);
}

test "token reduction odd width columns" {
    try testing.expect(oddVideoTokenColumns(864));
    try testing.expect(oddVideoTokenColumns(416));
    try testing.expect(!oddVideoTokenColumns(512));
}

test "token reduction restore block index" {
    try testing.expectEqual(@as(u32, 40), restoreBlockIndex(3, 6));
    try testing.expectEqual(@as(u32, 30), restoreBlockIndex(10, 30));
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