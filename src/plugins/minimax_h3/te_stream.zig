//! Text-encoder layer streaming when `dit_streaming`: one LM layer resident per forward.

const std = @import("std");
const dit_stream = @import("dit_stream.zig");
const testing = std.testing;

/// Max per-layer tensor bytes under `model.layers.N` (admission encode peak).
pub fn maxLayerBytes(idx: *const dit_stream.Index) u64 {
    var sums: [80]u64 = undefined;
    @memset(&sums, 0);
    var it = idx.tensors.iterator();
    while (it.next()) |e| {
        const li = layerIndexFromKey(e.key_ptr.*) orelse continue;
        if (li >= sums.len) continue;
        sums[li] += e.value_ptr.nbytes;
    }
    var max_layer: u64 = 0;
    for (sums) |n| max_layer = @max(max_layer, n);
    return max_layer;
}

/// Embedding and vision tensors outside `model.layers.*` (live during TE encode).
pub fn nonLayerBytes(idx: *const dit_stream.Index) u64 {
    var n: u64 = 0;
    var it = idx.tensors.iterator();
    while (it.next()) |e| {
        if (layerIndexFromKey(e.key_ptr.*) != null) continue;
        if (!std.mem.startsWith(u8, e.key_ptr.*, "model.")) continue;
        n += e.value_ptr.nbytes;
    }
    return n;
}

pub fn layerIndexFromKey(key: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, key, "model.layers.")) return null;
    const rest = key["model.layers.".len..];
    const dot = std.mem.indexOf(u8, rest, ".") orelse return null;
    return std.fmt.parseInt(u32, rest[0..dot], 10) catch null;
}

pub const Filter = struct {
    /// When set, only this LM layer is loaded; other `model.layers.*` are skipped.
    retain_layer: ?u32 = null,
    /// Drop Qwen3-VL vision weights when the presentation has no vision blocks.
    skip_vision: bool = false,

    pub fn skipKey(self: Filter, key: []const u8) bool {
        if (self.skip_vision and std.mem.startsWith(u8, key, "model.visual.")) return true;
        const li = layerIndexFromKey(key) orelse return false;
        if (self.retain_layer) |want| return li != want;
        return true;
    }
};

threadlocal var active: ?Filter = null;

pub fn setFilter(f: ?Filter) void {
    active = f;
}

pub fn loadSkipKey(key: []const u8) bool {
    const f = active orelse return false;
    return f.skipKey(key);
}

test "te stream: maxLayerBytes peaks on heavier layer" {
    const a = std.testing.allocator;
    var idx: dit_stream.Index = .{ .arena = std.heap.ArenaAllocator.init(a), .tensors = .empty };
    defer idx.deinit();
    const ar = idx.arena.allocator();
    try idx.tensors.put(ar, "model.layers.0.self_attn.q_proj.weight", .{ .shape = .{ 4, 4 }, .dtype = .bf16, .offset = 0, .nbytes = 32 });
    try idx.tensors.put(ar, "model.layers.1.self_attn.q_proj.weight", .{ .shape = .{ 4, 4 }, .dtype = .bf16, .offset = 0, .nbytes = 64 });
    try testing.expectEqual(@as(u64, 64), maxLayerBytes(&idx));
}

test "te stream: filter retains one layer" {
    var f: Filter = .{ .retain_layer = 2, .skip_vision = true };
    try std.testing.expect(f.skipKey("model.layers.1.foo"));
    try std.testing.expect(!f.skipKey("model.layers.2.foo"));
    try std.testing.expect(f.skipKey("model.visual.patch_embed.proj.weight"));
    f.skip_vision = false;
    try std.testing.expect(!f.skipKey("model.visual.patch_embed.proj.weight"));
}

test "te stream: maxLayerBytes sums all tensors per layer" {
    const a = std.testing.allocator;
    var idx: dit_stream.Index = .{ .arena = std.heap.ArenaAllocator.init(a), .tensors = .empty };
    defer idx.deinit();
    const ar = idx.arena.allocator();
    try idx.tensors.put(ar, "model.layers.0.a", .{ .shape = .{ 4, 4 }, .dtype = .bf16, .offset = 0, .nbytes = 10 });
    try idx.tensors.put(ar, "model.layers.2.tail", .{ .shape = .{ 4, 4 }, .dtype = .bf16, .offset = 0, .nbytes = 40 });
    try idx.tensors.put(ar, "model.layers.2.head", .{ .shape = .{ 4, 4 }, .dtype = .bf16, .offset = 0, .nbytes = 30 });
    try std.testing.expectEqual(@as(u64, 70), maxLayerBytes(&idx));
}