//! DiT streaming admission from checkpoint headers (no tensor bytes read).

const std = @import("std");
const dit_stream = @import("dit_stream.zig");
const te_stream = @import("te_stream.zig");

pub const Verdict = enum { ok, busy, cannot };

pub const Report = struct {
    verdict: Verdict,
    dit_total_gib: f64,
    block_stream_gib: f64,
    non_block_gib: f64,
    peak_pass: []const u8,
    peak_gib: f64,
    encode_gib: f64,
    denoise_gib: f64,
    decode_gib: f64,
    free_now_gib: f64,
    mac_can_give_gib: f64,
    message: []const u8,
};

const gib: u64 = 1024 * 1024 * 1024;

/// Peak working-set bytes for a streamed run (encode, denoise, decode — max stage, 10% margin).
pub fn stagedPeakBytes(
    a: std.mem.Allocator,
    dit_path: []const u8,
    num_layers: u32,
    rows: u32,
    width: u32,
    height: u32,
    frames: u32,
    te_header: *const dit_stream.Index,
    vae_file_bytes: u64,
    audio_vae_bytes: u64,
    lora_bytes: u64,
    bcast_row_bytes: u64,
    te_embed_bytes: u64,
) !u64 {
    const passes = try computePasses(a, dit_path, num_layers, rows, width, height, frames, te_header, vae_file_bytes, audio_vae_bytes, lora_bytes, bcast_row_bytes, te_embed_bytes);
    const peak_gib = @max(passes.encode_gib, @max(passes.denoise_gib, passes.decode_gib));
    return @intFromFloat(@ceil(peak_gib * @as(f64, @floatFromInt(gib))));
}

/// Header-derived passes and auxiliary work must fit inside the scheduler's published reserve.
pub fn checkReserve(peak_bytes: u64, auxiliary_bytes: u64, reserved_bytes: u64) !void {
    if (peak_bytes > reserved_bytes or auxiliary_bytes > reserved_bytes - peak_bytes)
        return error.StreamingReserveExceeded;
}

const Passes = struct {
    encode_gib: f64,
    denoise_gib: f64,
    decode_gib: f64,
};

fn computePasses(
    a: std.mem.Allocator,
    dit_path: []const u8,
    num_layers: u32,
    rows: u32,
    width: u32,
    height: u32,
    frames: u32,
    te_header: *const dit_stream.Index,
    vae_file_bytes: u64,
    audio_vae_bytes: u64,
    lora_bytes: u64,
    bcast_row_bytes: u64,
    te_embed_bytes: u64,
) !Passes {
    var dit_h = try dit_stream.scanHeader(a, dit_path);
    defer dit_h.deinit();
    var plan = try dit_stream.planStreamed(a, &dit_h, num_layers, .{ .pipeline = true });
    defer plan.deinit(a);

    const te_layer_bytes = te_stream.maxLayerBytes(te_header);
    const gib_f: f64 = @floatFromInt(gib);
    const encode_live = te_layer_bytes + te_embed_bytes + audio_vae_bytes + @as(u64, @intFromFloat(0.30 * gib_f));
    const encode_gib = @as(f64, @floatFromInt(encode_live)) / gib_f * 1.10;
    const slot_bytes = 6 * plan.block_stream_bytes; // three MLX slots + three CPU staging copies
    const bcast_cache = @as(u64, rows) * bcast_row_bytes;
    const denoise_weights = plan.non_block_bytes + slot_bytes + lora_bytes + bcast_cache;
    const denoise_gib = (@as(f64, @floatFromInt(denoise_weights)) / gib_f + 0.185 * @as(f64, @floatFromInt(rows)) / 1000.0) * 1.10;
    const mp = @as(f64, @floatFromInt(width * height)) / 1e6;
    const decode_work = 1.30 + 2.55 * mp;
    // RGB is f32, and the audio VAE stays loaded beside the video decoder.
    const rgb_bytes = @as(u64, frames) * width * height * 3 * 4;
    const decode_gib = ((@as(f64, @floatFromInt(vae_file_bytes + audio_vae_bytes + rgb_bytes)) / gib_f) + decode_work) * 1.10;
    return .{ .encode_gib = encode_gib, .denoise_gib = denoise_gib, .decode_gib = decode_gib };
}

/// Staged streaming peak: encode (text encoder max layer), denoise (non-block + 3 slots), decode (video VAE).
pub fn admit(
    a: std.mem.Allocator,
    dit_path: []const u8,
    num_layers: u32,
    rows: u32,
    width: u32,
    height: u32,
    frames: u32,
    te_header: *const dit_stream.Index,
    vae_file_bytes: u64,
    audio_vae_bytes: u64,
    lora_bytes: u64,
    bcast_row_bytes: u64,
    te_embed_bytes: u64,
    host_avail: u64,
    ram_bytes: u64,
) !Report {
    const passes = try computePasses(a, dit_path, num_layers, rows, width, height, frames, te_header, vae_file_bytes, audio_vae_bytes, lora_bytes, bcast_row_bytes, te_embed_bytes);
    const peak_pass, const peak_gib = if (passes.encode_gib >= passes.denoise_gib and passes.encode_gib >= passes.decode_gib)
        .{ "encode", passes.encode_gib }
    else if (passes.denoise_gib >= passes.decode_gib)
        .{ "denoise", passes.denoise_gib }
    else
        .{ "decode", passes.decode_gib };

    var dit_h = try dit_stream.scanHeader(a, dit_path);
    defer dit_h.deinit();
    var plan = try dit_stream.planStreamed(a, &dit_h, num_layers, .{ .pipeline = true });
    defer plan.deinit(a);

    const gib_f: f64 = @floatFromInt(gib);
    const ram_gib = @as(f64, @floatFromInt(ram_bytes)) / gib_f;
    const reserve = @max(6.0, ram_gib / 8.0);
    const can_give = ram_gib - reserve;
    const free_gib = @as(f64, @floatFromInt(host_avail)) / gib_f;

    const verdict: Verdict = if (peak_gib > can_give)
        .cannot
    else if (peak_gib > free_gib)
        .busy
    else
        .ok;

    const msg: []const u8 = switch (verdict) {
        .ok => "",
        .cannot => "This Mac cannot make this clip at the streamed memory budget; try a smaller canvas or shorter clip.",
        .busy => "This Mac can make this clip, but not enough memory is free right now; close other apps and try again.",
    };

    return .{
        .verdict = verdict,
        .dit_total_gib = @as(f64, @floatFromInt(plan.dit_total_bytes)) / gib_f,
        .block_stream_gib = @as(f64, @floatFromInt(plan.block_stream_bytes)) / gib_f,
        .non_block_gib = @as(f64, @floatFromInt(plan.non_block_bytes)) / gib_f,
        .peak_pass = peak_pass,
        .peak_gib = peak_gib,
        .encode_gib = passes.encode_gib,
        .denoise_gib = passes.denoise_gib,
        .decode_gib = passes.decode_gib,
        .free_now_gib = free_gib,
        .mac_can_give_gib = can_give,
        .message = msg,
    };
}

pub fn formatJson(a: std.mem.Allocator, r: Report) ![]u8 {
    // Members spliced into `{"type":"complete", …}`. A second `"type"` is a duplicate key.
    return std.fmt.allocPrint(a, "\"admission\":{{\"verdict\":\"{s}\",\"dit_total\":{d:.3},\"block_stream\":{d:.3},\"non_block\":{d:.3},\"passes\":{{\"encode\":{d:.3},\"denoise\":{d:.3},\"decode\":{d:.3}}},\"peak_pass\":\"{s}\",\"peak_gib\":{d:.2},\"free_now_gib\":{d:.2},\"mac_can_give_gib\":{d:.2},\"message\":\"{s}\"}}", .{
        @tagName(r.verdict),
        r.dit_total_gib,
        r.block_stream_gib,
        r.non_block_gib,
        r.encode_gib,
        r.denoise_gib,
        r.decode_gib,
        r.peak_pass,
        r.peak_gib,
        r.free_now_gib,
        r.mac_can_give_gib,
        r.message,
    });
}

test "admission: actual passes must fit the scheduler reserve including auxiliary memory" {
    const a = std.testing.allocator;
    const config = @import("config.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"blocks.0.norm1.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}
    ;
    var body: [8 + header.len + 2]u8 = @splat(0);
    std.mem.writeInt(u64, body[0..8], header.len, .little);
    @memcpy(body[8 .. 8 + header.len], header);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "dit.safetensors", .data = &body });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(std.testing.io, &buf);
    const path = try std.fmt.allocPrint(a, "{s}/dit.safetensors", .{buf[0..len]});
    defer a.free(path);
    var te: dit_stream.Index = .{ .arena = std.heap.ArenaAllocator.init(a), .tensors = .empty };
    defer te.deinit();

    const rows: u32 = @intCast(config.requestRows(2048, 2048, 5, 0));
    try std.testing.expectEqual(@as(u32, 8208), rows);
    const reserve = config.streamingReserveBytes(20 * gib, 30 * gib, 4 * gib, gib, 0, rows, 0, 0);
    const rep = try admit(a, path, 1, rows, 2048, 2048, 5, &te, 4 * gib, gib, 0, 0, 0, 64 * gib, 64 * gib);
    try std.testing.expectEqual(Verdict.ok, rep.verdict);
    try std.testing.expectEqualStrings("decode", rep.peak_pass);
    try std.testing.expectApproxEqAbs(@as(f64, 18.95283522), rep.decode_gib, 1e-8);
    const peak = try stagedPeakBytes(a, path, 1, rows, 2048, 2048, 5, &te, 4 * gib, gib, 0, 0, 0);
    try std.testing.expectApproxEqAbs(rep.peak_gib * gib, @as(f64, @floatFromInt(peak)), 1.0);
    try std.testing.expectError(error.StreamingReserveExceeded, checkReserve(peak, 0, reserve));

    const small_rows: u32 = @intCast(config.requestRows(864, 480, 56, 0));
    const small_reserve = config.streamingReserveBytes(20 * gib, 30 * gib, 4 * gib, gib, 0, small_rows, 0, 0);
    const small_peak = try stagedPeakBytes(a, path, 1, small_rows, 864, 480, 56, &te, 4 * gib, gib, 0, 0, 0);
    try checkReserve(small_peak, 0, small_reserve);
    try checkReserve(small_peak, small_reserve - small_peak, small_reserve);
    try std.testing.expectError(error.StreamingReserveExceeded, checkReserve(small_peak, small_reserve - small_peak + 1, small_reserve));
    try std.testing.expectError(error.StreamingReserveExceeded, checkReserve(std.math.maxInt(u64), 1, std.math.maxInt(u64)));
}

test "stagedPeakBytes: streamed activation term below ROW_BYTES canvas bill" {
    const config = @import("config.zig");
    const rows: u32 = 7099;
    const stream_act_gib = 0.185 * @as(f64, @floatFromInt(rows)) / 1000.0 * 1.10;
    const resident_act = config.activationBytes(rows, 0);
    const stream_act = @as(u64, @intFromFloat(stream_act_gib * @as(f64, @floatFromInt(gib))));
    try std.testing.expect(stream_act < resident_act);
    try std.testing.expect(stream_act < 2 * gib);
}

test "admission: formatJson is valid JSON members inside a complete envelope" {
    const a = std.testing.allocator;
    const members = try formatJson(a, .{
        .verdict = .ok,
        .dit_total_gib = 1.0,
        .block_stream_gib = 0.2,
        .non_block_gib = 0.5,
        .peak_pass = "denoise",
        .peak_gib = 10.0,
        .encode_gib = 1.25,
        .denoise_gib = 10.0,
        .decode_gib = 4.5,
        .free_now_gib = 20.0,
        .mac_can_give_gib = 30.0,
        .message = "",
    });
    defer a.free(members);
    const envelope = try std.fmt.allocPrint(a, "{{\"type\":\"complete\",{s}}}", .{members});
    defer a.free(envelope);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, envelope, .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value == .object);
}

test "admission: formatJson includes verdict and peak_pass" {
    const a = std.testing.allocator;
    const body = try formatJson(a, .{
        .verdict = .busy,
        .dit_total_gib = 1.5,
        .block_stream_gib = 0.2,
        .non_block_gib = 0.8,
        .peak_pass = "encode",
        .peak_gib = 12.3,
        .encode_gib = 12.3,
        .denoise_gib = 4,
        .decode_gib = 2,
        .free_now_gib = 8.0,
        .mac_can_give_gib = 20.0,
        .message = "busy now",
    });
    defer a.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"verdict\":\"busy\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"peak_pass\":\"encode\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"peak_gib\":12.30") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"encode\":12.300") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"denoise\":0") == null);
}
