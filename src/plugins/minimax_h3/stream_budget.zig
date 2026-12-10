//! MLX-free, header-derived streaming phases shared by scheduler billing and admission.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const keys = @import("stream_keys.zig");

pub const gib: u64 = 1 << 30;
pub const max_unique_t = @import("geometry.zig").MAX_UNIQUE_T;

pub const Request = struct {
    num_layers: u32 = 50,
    hidden_size: u32 = 5376,
    steps: u32 = 30,
    rows: u64,
    width: u32,
    height: u32,
    frames: u32,
    lora_bytes: u64 = 0,
    bcast_row_bytes: u64 = 0,
    auxiliary_bytes: u64 = 0,
};

pub const Footprint = struct {
    dit_total_bytes: u64 = 0,
    non_block_bytes: u64 = 0,
    block_stream_bytes: u64 = 0,
    streamed_blocks: u64 = 0,
    adaln_bytes: u64 = 0,
    max_adaln_bytes: u64 = 0,
    te_layer_bytes: u64 = 0,
    te_embed_bytes: u64 = 0,
    video_vae_bytes: u64 = 0,
    audio_vae_bytes: u64 = 0,
};

pub const Estimate = struct {
    footprint: Footprint,
    encode_gib: f64,
    precompute_gib: f64,
    denoise_gib: f64,
    decode_gib: f64,
    peak_pass: []const u8,
    peak_gib: f64,
    peak_bytes: u64,
    reserve_bytes: u64,
};

/// Four unique timestep pairs per step; f32 tables cover LoRA-promoted outputs too.
fn tableBytes(r: Request) !u64 {
    const time_rows = try std.math.mul(u64, max_unique_t, r.steps);
    const columns = try std.math.mul(u64, 18 * @as(u64, r.num_layers) + 2, r.hidden_size);
    return std.math.mul(u64, try std.math.mul(u64, time_rows, columns), 4);
}

pub fn estimate(f: Footprint, r: Request) !Estimate {
    const gb: f64 = @floatFromInt(gib);
    const tables = try tableBytes(r);
    // Default pipeline: up to three slots, each with an MLX array and CPU staging copy.
    const slots = try std.math.mul(u64, 2 * @min(3, f.streamed_blocks), f.block_stream_bytes);
    const rest = try std.math.sub(u64, f.non_block_bytes, f.adaln_bytes);
    const shared = try std.math.add(u64, try std.math.add(u64, rest, slots), try std.math.add(u64, r.lora_bytes, tables));
    // TE and all its layer weights are freed before modulation precompute starts.
    const encode = (@as(f64, @floatFromInt(try std.math.add(u64, f.te_layer_bytes, f.te_embed_bytes))) / gb + 0.30) * 1.10;
    // Precompute evaluates and frees ONE block's AdaLN before touching the next.
    const precompute = (@as(f64, @floatFromInt(try std.math.add(u64, shared, f.max_adaln_bytes))) / gb + 0.30) * 1.10;
    const broadcast = try std.math.mul(u64, r.rows, r.bcast_row_bytes);
    const denoise = (@as(f64, @floatFromInt(try std.math.add(u64, shared, broadcast))) / gb + 0.185 * @as(f64, @floatFromInt(r.rows)) / 1000.0) * 1.10;
    // Both VAEs can coexist at audio decode; the full f32 RGB volume remains live.
    const pixels = try std.math.mul(u64, r.width, r.height);
    const rgb = try std.math.mul(u64, try std.math.mul(u64, pixels, r.frames), 12);
    const decode_weights = try std.math.add(u64, try std.math.add(u64, f.video_vae_bytes, f.audio_vae_bytes), rgb);
    const decode = (@as(f64, @floatFromInt(decode_weights)) / gb + 1.30 + 2.55 * @as(f64, @floatFromInt(pixels)) / 1e6) * 1.10;
    var peak = encode;
    var pass: []const u8 = "encode";
    for ([_]f64{ precompute, denoise, decode }, [_][]const u8{ "precompute", "denoise", "decode" }) |value, name| {
        if (value > peak) {
            peak = value;
            pass = name;
        }
    }
    const bytes_f = @ceil(peak * gb);
    if (!std.math.isFinite(bytes_f) or bytes_f >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return error.Overflow;
    const peak_bytes: u64 = @intFromFloat(bytes_f);
    return .{ .footprint = f, .encode_gib = encode, .precompute_gib = precompute, .denoise_gib = denoise, .decode_gib = decode, .peak_pass = pass, .peak_gib = peak, .peak_bytes = peak_bytes, .reserve_bytes = try std.math.add(u64, peak_bytes, r.auxiliary_bytes) };
}

fn header(a: std.mem.Allocator, dir: *const abi.PackDir, rel: []const u8) !std.json.ObjectMap {
    const buf = try a.alloc(u8, 4 << 20);
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(rel), buf.ptr, buf.len, &len).isOk() or len > buf.len) return error.StreamBudgetHeader;
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, buf[0..len], .{});
    if (parsed != .object) return error.StreamBudgetHeader;
    // Keep payload bounds with the map, validated below before trusting any size.
    var it = parsed.object.iterator();
    const file_size = dir.fileBytes(rel);
    const base = try std.math.add(u64, 8, len);
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
        _ = try tensorBytes(entry.value_ptr.*);
        const end = entry.value_ptr.object.get("data_offsets").?.array.items[1].integer;
        if (try std.math.add(u64, base, @intCast(end)) > file_size) return error.StreamBudgetHeader;
    }
    return parsed.object;
}

fn tensorBytes(v: std.json.Value) !u64 {
    if (v != .object) return error.StreamBudgetHeader;
    const offsets = v.object.get("data_offsets") orelse return error.StreamBudgetHeader;
    if (offsets != .array or offsets.array.items.len != 2) return error.StreamBudgetHeader;
    const lo = offsets.array.items[0];
    const hi = offsets.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) return error.StreamBudgetHeader;
    return @intCast(hi.integer - lo.integer);
}

fn adalnOwner(key: []const u8, layers: u32) ?usize {
    if (std.mem.startsWith(u8, key, "final_layer.adaln_proj.")) return layers;
    if (!std.mem.startsWith(u8, key, "blocks.")) return null;
    const rest = key["blocks.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const i = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    if (i >= layers or !std.mem.startsWith(u8, rest[dot + 1 ..], "adaln_proj.")) return null;
    return i;
}

pub fn teLayer(key: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, key, "model.layers.")) return null;
    const rest = key["model.layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(u32, rest[0..dot], 10) catch null;
}

pub fn fromPack(a: std.mem.Allocator, dir: *const abi.PackDir, r: Request) !Estimate {
    if (r.num_layers == 0 or r.num_layers > 512) return error.StreamBudgetHeader;
    var blocks: [512]u64 = @splat(0);
    var adaln: [513]u64 = @splat(0);
    var f: Footprint = .{ .video_vae_bytes = dir.fileBytes("video_vae.safetensors"), .audio_vae_bytes = dir.fileBytes("audio_vae.safetensors") };
    var dit = try header(a, dir, "transformer.safetensors");
    var it = dit.iterator();
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
        const n = try tensorBytes(entry.value_ptr.*);
        f.dit_total_bytes = try std.math.add(u64, f.dit_total_bytes, n);
        if (keys.parseBlockKey(entry.key_ptr.*)) |k| {
            if (k.block < r.num_layers and k.param != .bias) {
                blocks[k.block] = try std.math.add(u64, blocks[k.block], n);
                continue;
            }
        }
        f.non_block_bytes = try std.math.add(u64, f.non_block_bytes, n);
        if (adalnOwner(entry.key_ptr.*, r.num_layers)) |owner| {
            f.adaln_bytes = try std.math.add(u64, f.adaln_bytes, n);
            adaln[owner] = try std.math.add(u64, adaln[owner], n);
        }
    }
    for (blocks) |n| {
        f.block_stream_bytes = @max(f.block_stream_bytes, n);
        if (n > 0) f.streamed_blocks += 1;
    }
    for (adaln) |n| f.max_adaln_bytes = @max(f.max_adaln_bytes, n);
    var te = try header(a, dir, "text_encoder.safetensors");
    var layers: [512]u64 = @splat(0);
    var ti = te.iterator();
    while (ti.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
        const n = try tensorBytes(entry.value_ptr.*);
        if (teLayer(entry.key_ptr.*)) |li| {
            if (li >= layers.len) return error.StreamBudgetHeader;
            layers[li] = try std.math.add(u64, layers[li], n);
        } else if (std.mem.startsWith(u8, entry.key_ptr.*, "model.") and !std.mem.startsWith(u8, entry.key_ptr.*, "model.visual.")) {
            f.te_embed_bytes = try std.math.add(u64, f.te_embed_bytes, n);
        }
    }
    for (layers) |n| f.te_layer_bytes = @max(f.te_layer_bytes, n);
    return estimate(f, r);
}

test "admission: streamed header rejects invalid offsets and payload past EOF" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "{}", "{\"data_offsets\":[-1,1]}", "{\"data_offsets\":[2,1]}", "{\"data_offsets\":[0]}", "{\"data_offsets\":[0,\"1\"]}" }) |raw| {
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
        try std.testing.expectError(error.StreamBudgetHeader, tensorBytes(v));
    }
    const raw = "{\"x\":{\"data_offsets\":[0,1]}}";
    var bytes: [8 + raw.len]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], raw.len, .little);
    @memcpy(bytes[8..], raw);
    const fixture = @import("../../sdk/testing/fixture.zig");
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "transformer.safetensors", .bytes = &bytes }} };
    const dir = mem.packDir();
    try std.testing.expectError(error.StreamBudgetHeader, header(a, &dir, "transformer.safetensors"));
}

test "admission: streaming phases price one AdaLN at precompute and none at denoise" {
    const f: Footprint = .{ .non_block_bytes = 21 * gib, .adaln_bytes = 20 * gib, .max_adaln_bytes = gib, .te_layer_bytes = gib, .te_embed_bytes = gib, .block_stream_bytes = gib / 4, .streamed_blocks = 50 };
    const r: Request = .{ .rows = 1000, .width = 256, .height = 256, .frames = 5, .steps = 6 };
    const e = try estimate(f, r);
    try std.testing.expect(e.precompute_gib > e.denoise_gib);
    try std.testing.expect(e.peak_gib < 5);
    var more = f;
    more.non_block_bytes += 100 * gib;
    more.adaln_bytes += 100 * gib;
    try std.testing.expectEqual(e.peak_bytes, (try estimate(more, r)).peak_bytes);
    var bigger = r;
    bigger.steps = 100;
    try std.testing.expect((try estimate(f, bigger)).denoise_gib > e.denoise_gib);
    bigger = r;
    bigger.bcast_row_bytes = gib / 1000;
    try std.testing.expectApproxEqAbs(@as(f64, 1000 * (gib / 1000)) / gib * 1.10, (try estimate(f, bigger)).denoise_gib - e.denoise_gib, 1e-9);
    bigger = r;
    bigger.auxiliary_bytes = gib;
    try std.testing.expectEqual(e.peak_bytes + gib, (try estimate(f, bigger)).reserve_bytes);
    bigger.auxiliary_bytes = std.math.maxInt(u64);
    try std.testing.expectError(error.Overflow, estimate(f, bigger));
    bigger = r;
    bigger.width = std.math.maxInt(u32);
    bigger.height = std.math.maxInt(u32);
    bigger.frames = 56;
    try std.testing.expectError(error.Overflow, estimate(f, bigger));
}
