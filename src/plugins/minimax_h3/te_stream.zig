//! Text-encoder layer streaming when `dit_streaming`: one LM layer resident per forward.

const std = @import("std");
const dit_stream = @import("dit_stream.zig");
const testing = std.testing;

/// Sum of tensor bytes for one `model.layers.N` prefix (admission encode peak).
pub fn maxLayerBytes(idx: *const dit_stream.Index) u64 {
    var max_layer: u64 = 0;
    var cur: u64 = 0;
    var cur_layer: ?u32 = null;
    var it = idx.tensors.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (!std.mem.startsWith(u8, key, "model.layers.")) continue;
        const rest = key["model.layers.".len..];
        const dot = std.mem.indexOf(u8, rest, ".") orelse continue;
        const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch continue;
        if (cur_layer != layer) {
            max_layer = @max(max_layer, cur);
            cur = 0;
            cur_layer = layer;
        }
        cur += e.value_ptr.nbytes;
    }
    return @max(max_layer, cur);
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
    var f: Filter = .{ .retain_layer = 2 };
    try std.testing.expect(f.skipKey("model.layers.1.foo"));
    try std.testing.expect(!f.skipKey("model.layers.2.foo"));
    try std.testing.expect(f.skipKey("model.visual.patch_embed.proj.weight"));
    f.skip_vision = false;
    try std.testing.expect(!f.skipKey("model.visual.patch_embed.proj.weight"));
}