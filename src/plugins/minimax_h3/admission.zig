//! DiT streaming admission from checkpoint headers (no tensor bytes read).

const std = @import("std");
const budget = @import("stream_budget.zig");

pub const Verdict = enum { ok, busy, cannot };

pub const Report = struct {
    verdict: Verdict,
    dit_total_gib: f64,
    block_stream_gib: f64,
    non_block_gib: f64,
    peak_pass: []const u8,
    peak_gib: f64,
    encode_gib: f64,
    precompute_gib: f64 = 0,
    denoise_gib: f64,
    decode_gib: f64,
    free_now_gib: f64,
    mac_can_give_gib: f64,
    message: []const u8,
};

const gib: u64 = 1024 * 1024 * 1024;

/// Header-derived passes and auxiliary work must fit inside the scheduler's published reserve.
pub fn checkReserve(peak_bytes: u64, auxiliary_bytes: u64, reserved_bytes: u64) !void {
    if (peak_bytes > reserved_bytes or auxiliary_bytes > reserved_bytes - peak_bytes)
        return error.StreamingReserveExceeded;
}

/// Apply live-memory policy to exactly the estimate used by scheduler billing.
pub fn admit(estimate: budget.Estimate, host_avail: u64, ram_bytes: u64) Report {
    const gib_f: f64 = @floatFromInt(gib);
    const ram_gib = @as(f64, @floatFromInt(ram_bytes)) / gib_f;
    const reserve = @max(6.0, ram_gib / 8.0);
    const can_give = ram_gib - reserve;
    const free_gib = @as(f64, @floatFromInt(host_avail)) / gib_f;
    const required_gib = @as(f64, @floatFromInt(estimate.reserve_bytes)) / gib_f;
    const verdict: Verdict = if (required_gib > can_give) .cannot else if (required_gib > free_gib) .busy else .ok;
    const msg: []const u8 = switch (verdict) {
        .ok => "",
        .cannot => "This Mac cannot make this clip at the streamed memory budget; try a smaller canvas or shorter clip.",
        .busy => "This Mac can make this clip, but not enough memory is free right now; close other apps and try again.",
    };
    return .{
        .verdict = verdict,
        .dit_total_gib = @as(f64, @floatFromInt(estimate.footprint.dit_total_bytes)) / gib_f,
        .block_stream_gib = @as(f64, @floatFromInt(estimate.footprint.block_stream_bytes)) / gib_f,
        .non_block_gib = @as(f64, @floatFromInt(estimate.footprint.non_block_bytes)) / gib_f,
        .peak_pass = estimate.peak_pass,
        .peak_gib = estimate.peak_gib,
        .encode_gib = estimate.encode_gib,
        .precompute_gib = estimate.precompute_gib,
        .denoise_gib = estimate.denoise_gib,
        .decode_gib = estimate.decode_gib,
        .free_now_gib = free_gib,
        .mac_can_give_gib = can_give,
        .message = msg,
    };
}

pub fn formatJson(a: std.mem.Allocator, r: Report) ![]u8 {
    // Members spliced into `{"type":"complete", …}`. A second `"type"` is a duplicate key.
    return std.fmt.allocPrint(a, "\"admission\":{{\"verdict\":\"{s}\",\"dit_total\":{d:.3},\"block_stream\":{d:.3},\"non_block\":{d:.3},\"passes\":{{\"encode\":{d:.3},\"precompute\":{d:.3},\"denoise\":{d:.3},\"decode\":{d:.3}}},\"peak_pass\":\"{s}\",\"peak_gib\":{d:.2},\"free_now_gib\":{d:.2},\"mac_can_give_gib\":{d:.2},\"message\":\"{s}\"}}", .{
        @tagName(r.verdict),
        r.dit_total_gib,
        r.block_stream_gib,
        r.non_block_gib,
        r.encode_gib,
        r.precompute_gib,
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
    const config = @import("config.zig");
    const rows = config.requestRows(2048, 2048, 5, 0);
    try std.testing.expectEqual(@as(u64, 8208), rows);
    const e = try budget.estimate(.{ .video_vae_bytes = 4 * gib, .audio_vae_bytes = gib }, .{ .rows = rows, .width = 2048, .height = 2048, .frames = 5 });
    try std.testing.expectEqualStrings("decode", e.peak_pass);
    try std.testing.expectApproxEqAbs(@as(f64, 18.95283522), e.decode_gib, 1e-8);
    try checkReserve(e.peak_bytes, 0, e.reserve_bytes);
    try std.testing.expectEqual(Verdict.cannot, admit(e, 64 * gib, 16 * gib).verdict);
    try std.testing.expectError(error.StreamingReserveExceeded, checkReserve(e.peak_bytes, 0, e.peak_bytes - 1));
    try checkReserve(e.peak_bytes, gib, e.peak_bytes + gib);
    try std.testing.expectError(error.StreamingReserveExceeded, checkReserve(e.peak_bytes, gib + 1, e.peak_bytes + gib));
    try std.testing.expectError(error.StreamingReserveExceeded, checkReserve(std.math.maxInt(u64), 1, std.math.maxInt(u64)));

    var fixture = try RealBudgetFixture.init(std.testing.allocator);
    defer std.testing.allocator.free(fixture.dit);
    const dir = fixture.dir();
    const machine: @import("../../abi/media.zig").Machine = .{};
    const real = try config.streamingBudget(&dir, .{ .rows = rows, .width = 2048, .height = 2048, .frames = 5, .working_bytes = config.workingBytes(&machine) });
    const published = config.billRequest(&dir, &machine, .of("{\"dit_streaming\":true,\"fast\":false,\"width\":2048,\"height\":2048,\"num_frames\":5}"));
    try std.testing.expectEqual(real.reserve_bytes, published);
    try std.testing.expect(real.peak_bytes > 19 * gib);
    try checkReserve(real.peak_bytes, 0, published);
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

const RealBudgetFixture = struct {
    // Byte totals from the shipped 8-bit headers; aggregate tensors keep this fixture small.
    dit: []const u8,
    te: []const u8 = "{\"model.layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[259041536,1],\"data_offsets\":[0,518083072]},\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[777912320,1],\"data_offsets\":[518083072,2073907712]}}",

    fn tensor(a: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, nbytes: u64, offset: *u64) !void {
        const entry = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},1],\"data_offsets\":[{d},{d}]}},", .{ key, nbytes / 2, offset.*, offset.* + nbytes });
        defer a.free(entry);
        try out.appendSlice(a, entry);
        offset.* += nbytes;
    }

    fn init(a: std.mem.Allocator) !RealBudgetFixture {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, "{");
        var offset: u64 = 0;
        for (0..50) |i| {
            const stream_key = try std.fmt.allocPrint(a, "blocks.{d}.attn.qkv_proj.weight", .{i});
            defer a.free(stream_key);
            try tensor(a, &out, stream_key, 409436160, &offset);
            const adaln_key = try std.fmt.allocPrint(a, "blocks.{d}.adaln_proj.linear.weight", .{i});
            defer a.free(adaln_key);
            try tensor(a, &out, adaln_key, 276562944, &offset);
        }
        try tensor(a, &out, "final_layer.adaln_proj.linear.weight", 30729216, &offset);
        try tensor(a, &out, "token_refiner.weight", 918183488, &offset);
        out.items[out.items.len - 1] = '}';
        return .{ .dit = try out.toOwnedSlice(a) };
    }

    fn exists(_: ?*anyopaque, _: @import("../../abi/media.zig").Str) callconv(.c) bool {
        return true;
    }
    fn read(_: ?*anyopaque, _: @import("../../abi/media.zig").Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) @import("../../abi/media.zig").Verdict {
        if (cap < 2) return .refuse(.too_large, "config");
        @memcpy(buf[0..2], "{}");
        len.* = 2;
        return .ok;
    }
    fn header(ctx: ?*anyopaque, rel: @import("../../abi/media.zig").Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) @import("../../abi/media.zig").Verdict {
        const self: *const RealBudgetFixture = @ptrCast(@alignCast(ctx.?));
        const src = if (std.mem.eql(u8, rel.slice(), "transformer.safetensors")) self.dit else self.te;
        if (src.len > cap) return .refuse(.too_large, "header");
        @memcpy(buf[0..src.len], src);
        len.* = src.len;
        return .ok;
    }
    fn list(_: ?*anyopaque, _: @import("../../abi/media.zig").Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) @import("../../abi/media.zig").Verdict {
        const names = "transformer.safetensors\x00";
        if (names.len > cap) return .refuse(.too_large, "list");
        @memcpy(buf[0..names.len], names);
        len.* = names.len;
        return .ok;
    }
    fn bytes(_: ?*anyopaque, rel: @import("../../abi/media.zig").Str) callconv(.c) u64 {
        const name = rel.slice();
        if (std.mem.eql(u8, name, "transformer.safetensors")) return 35248980471;
        if (std.mem.eql(u8, name, "text_encoder.safetensors")) return 28222741760;
        if (std.mem.eql(u8, name, "video_vae.safetensors")) return 5207808496;
        if (std.mem.eql(u8, name, "audio_vae.safetensors")) return 605254808;
        return 0;
    }
    fn dir(self: *RealBudgetFixture) @import("../../abi/media.zig").PackDir {
        return .{ .ctx = self, .exists = exists, .read = read, .safetensors_header = header, .list = list, .file_bytes = bytes };
    }
};

fn realReserveRegression(lora_bytes: u64, steps: u32) !void {
    const a = std.testing.allocator;
    const config = @import("config.zig");
    var fixture = try RealBudgetFixture.init(a);
    defer a.free(fixture.dit);
    const dir = fixture.dir();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var lf = try tmp.dir.createFile(std.testing.io, "lora.safetensors", .{});
    try lf.setLength(std.testing.io, lora_bytes);
    lf.close(std.testing.io);
    var pathbuf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(std.testing.io, &pathbuf);
    const body = try std.fmt.allocPrint(a, "{{\"dit_streaming\":true,\"fast\":false,\"width\":864,\"height\":480,\"num_frames\":56,\"steps\":{d},\"lora_paths\":[\"{s}/lora.safetensors\"]}}", .{ steps, pathbuf[0..len] });
    defer a.free(body);
    const machine: @import("../../abi/media.zig").Machine = .{};
    const reserved = config.billRequest(&dir, &machine, .of(body));
    const rows = config.requestRows(864, 480, 56, 0);
    const e = try config.streamingBudget(&dir, .{ .rows = rows, .width = 864, .height = 480, .frames = 56, .steps = steps, .lora_bytes = lora_bytes, .working_bytes = config.workingBytes(&machine) });
    try checkReserve(e.peak_bytes, 0, reserved);
    // 8.834 GiB of arrays plus the working set every pass carries. This fixture's machine snapshot reports
    // no RAM (`Machine{}`), so that term is the driver allowance alone; a process that set
    // MLX_SERVE_CACHE_LIMIT adds the pool on top, and neither figure may move this pin.
    const working = config.workingBytes(&machine);
    const working_gib = @as(f64, @floatFromInt(working)) / @as(f64, @floatFromInt(gib));
    try std.testing.expectApproxEqAbs(8.8340175931 + working_gib * 1.10, e.peak_gib, 1e-9);
    try std.testing.expect(e.peak_bytes < 12 * gib + working);
    try std.testing.expectEqual(e.reserve_bytes, reserved);
    try std.testing.expectEqual(@as(u64, 14777059904), e.footprint.non_block_bytes);
    try std.testing.expectEqual(@as(u64, 13858876416), e.footprint.adaln_bytes);
    try std.testing.expectEqual(Verdict.ok, admit(e, 32 * gib, 48 * gib).verdict);
    try std.testing.expectEqual(Verdict.busy, admit(e, 8 * gib, 48 * gib).verdict);
}

test "admission: real 8-bit request 11 is covered by its published reserve" {
    try realReserveRegression(779849816, 6);
}

test "admission: real 8-bit Turbo 8 v1.1 is covered by its published reserve" {
    try realReserveRegression(1956193000, 8);
}

test "admission: installed pack header phase estimates need no tensors" {
    const env = @import("../../env.zig");
    const root = env.get(.MINIMAX_H3_MODEL) orelse return error.SkipZigTest;
    const FsPackDir = @import("../../sdk/util/pack_dir.zig").FsPackDir;
    var fs = try FsPackDir.open(std.testing.io, std.mem.span(root));
    defer fs.close();
    const dir = fs.packDir();
    const config = @import("config.zig");
    for ([_]u64{ 779849816, 1956193000 }, [_]u32{ 6, 8 }) |lora_bytes, steps| {
        const r: budget.Request = .{ .rows = 7071, .width = 864, .height = 480, .frames = 56, .steps = steps, .lora_bytes = lora_bytes };
        const e = try config.streamingBudget(&dir, r);
        try checkReserve(e.peak_bytes, 0, e.reserve_bytes);
        try std.testing.expect(e.peak_gib < 12);
        try std.testing.expectEqual(Verdict.ok, admit(e, 32 * gib, 48 * gib).verdict);
        std.debug.print("[stream-budget] steps={d} encode={d:.9} precompute={d:.9} denoise={d:.9} decode={d:.9} peak={d:.9} reserve={d} non_block={d} adaln={d} max_adaln={d}\n", .{ steps, e.encode_gib, e.precompute_gib, e.denoise_gib, e.decode_gib, e.peak_gib, e.reserve_bytes, e.footprint.non_block_bytes, e.footprint.adaln_bytes, e.footprint.max_adaln_bytes });
    }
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
