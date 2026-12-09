//! DiT streaming admission from checkpoint headers (no tensor bytes read).

const std = @import("std");
const dit_stream = @import("dit_stream.zig");
const te_stream = @import("te_stream.zig");

const gib = 1024 * 1024 * 1024;

pub const Verdict = enum { ok, busy, cannot };

pub const Report = struct {
    verdict: Verdict,
    dit_total_gib: f64,
    block_stream_gib: f64,
    non_block_gib: f64,
    peak_pass: []const u8,
    peak_gib: f64,
    free_now_gib: f64,
    mac_can_give_gib: f64,
    message: []const u8,
};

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
    lora_bytes: u64,
    host_avail: u64,
    ram_bytes: u64,
) !Report {
    var dit_h = try dit_stream.scanHeader(a, dit_path);
    defer dit_h.deinit();
    var plan = try dit_stream.planStreamed(a, &dit_h, num_layers, .{ .pipeline = true });
    defer plan.deinit(a);

    const te_layer_bytes = te_stream.maxLayerBytes(te_header);
    const encode_gib = (@as(f64, @floatFromInt(te_layer_bytes)) + 0.30 * gib) / gib * 1.10;
    const slot_bytes = 3 * plan.block_stream_bytes;
    const denoise_weights = plan.non_block_bytes + slot_bytes + lora_bytes;
    const denoise_gib = (@as(f64, @floatFromInt(denoise_weights)) / gib + 0.185 * @as(f64, @floatFromInt(rows)) / 1000.0) * 1.10;
    const mp = @as(f64, @floatFromInt(width * height)) / 1e6;
    const decode_work = 1.30 + 2.55 * mp;
    const decode_gib = (@as(f64, @floatFromInt(vae_file_bytes)) / gib + decode_work + @as(f64, @floatFromInt(frames * width * height * 3)) / gib) * 1.10;

    const peak_pass, const peak_gib = if (encode_gib >= denoise_gib and encode_gib >= decode_gib)
        .{ "encode", encode_gib }
    else if (denoise_gib >= decode_gib)
        .{ "denoise", denoise_gib }
    else
        .{ "decode", decode_gib };

    const ram_gib = @as(f64, @floatFromInt(ram_bytes)) / gib;
    const reserve = @max(6.0, ram_gib / 8.0);
    const can_give = ram_gib - reserve;
    const free_gib = @as(f64, @floatFromInt(host_avail)) / gib;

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
        .dit_total_gib = @as(f64, @floatFromInt(plan.dit_total_bytes)) / gib,
        .block_stream_gib = @as(f64, @floatFromInt(plan.block_stream_bytes)) / gib,
        .non_block_gib = @as(f64, @floatFromInt(plan.non_block_bytes)) / gib,
        .peak_pass = peak_pass,
        .peak_gib = peak_gib,
        .free_now_gib = free_gib,
        .mac_can_give_gib = can_give,
        .message = msg,
    };
}

pub fn formatJson(a: std.mem.Allocator, r: Report) ![]u8 {
    return std.fmt.allocPrint(a, "\"type\":\"admission\",\"verdict\":\"{s}\",\"dit_total\":{d:.3},\"block_stream\":{d:.3},\"non_block\":{d:.3},\"passes\":{{\"encode\":0,\"denoise\":0,\"decode\":0}},\"peak_pass\":\"{s}\",\"peak_gib\":{d:.2},\"free_now_gib\":{d:.2},\"mac_can_give_gib\":{d:.2},\"message\":\"{s}\"", .{
        @tagName(r.verdict),
        r.dit_total_gib,
        r.block_stream_gib,
        r.non_block_gib,
        r.peak_pass,
        r.peak_gib,
        r.free_now_gib,
        r.mac_can_give_gib,
        r.message,
    });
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
        .free_now_gib = 8.0,
        .mac_can_give_gib = 20.0,
        .message = "busy now",
    });
    defer a.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"verdict\":\"busy\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"peak_pass\":\"encode\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"peak_gib\":12.30") != null);
}