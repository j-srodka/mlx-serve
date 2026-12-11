//! MiniMax-H3 RefMod metadata: `__metadata__.refmod_meta`, MLX-free, so a scheduler bill can price
//! a `ref_mod_paths` latent from the file's header alone: a RefMod's rows are the reference rows its
//! own grid implies, and a `config.zig` must reach no MLX. Tensors and their shapes stay in
//! `h3_refmod.zig`.

const std = @import("std");
const geometry = @import("plugins/minimax_h3/geometry.zig");

pub const META_KEY: []const u8 = "refmod_meta";

pub const Meta = struct {
    kind: enum { image, video, audio },
    latent_t: u32,
    latent_h: u32,
    latent_w: u32,
    canvas_w: u32,
    canvas_h: u32,
    mode: []const u8 = "encode",
    /// Source frames when `kind == .video` (stacked stills along T).
    source_frames: u32 = 0,

    pub fn condVisualTokens(self: Meta) u32 {
        if (self.kind == .audio) return 0;
        const rows = (self.latent_h / geometry.PATCH_H) * (self.latent_w / geometry.PATCH_W);
        return switch (self.kind) {
            .image => rows,
            .video => self.latent_t * rows,
            .audio => 0,
        };
    }

    pub fn toResolvedRef(self: Meta, ordinal: u32, src_index: usize) geometry.ResolvedRef {
        const canvas = geometry.Canvas{ .w = self.canvas_w, .h = self.canvas_h };
        return switch (self.kind) {
            .audio => .{
                .kind = .audio,
                .ordinal = ordinal,
                .src_index = src_index,
                .audio_t = self.latent_t,
            },
            .image => .{
                .kind = .image,
                .ordinal = ordinal,
                .src_index = src_index,
                .canvas = canvas,
                .latent_h = self.latent_h,
                .latent_w = self.latent_w,
            },
            .video => .{
                .kind = .video,
                .ordinal = ordinal,
                .src_index = src_index,
                .canvas = canvas,
                .frames = if (self.source_frames != 0) self.source_frames else self.latent_t,
                .latent_t = self.latent_t,
                .latent_h = self.latent_h,
                .latent_w = self.latent_w,
            },
        };
    }
};

pub fn parseMetaJson(allocator: std.mem.Allocator, raw: []const u8) !Meta {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    const kind_str = obj.get("kind") orelse return error.BadMetaJson;
    if (kind_str != .string) return error.BadMetaJson;
    const kind: @TypeOf(@as(Meta, .{ .kind = .audio, .latent_t = 0, .latent_h = 0, .latent_w = 0, .canvas_w = 0, .canvas_h = 0 }).kind) = if (std.mem.eql(u8, kind_str.string, "video"))
        .video
    else if (std.mem.eql(u8, kind_str.string, "image"))
        .image
    else if (std.mem.eql(u8, kind_str.string, "audio"))
        .audio
    else
        return error.BadMetaJson;

    const lt = jsonU32(obj, "latent_t") orelse return error.BadMetaJson;
    const lh = jsonU32(obj, "latent_h") orelse if (kind == .audio) 0 else return error.BadMetaJson;
    const lw = jsonU32(obj, "latent_w") orelse if (kind == .audio) 0 else return error.BadMetaJson;
    // Community Comfy packs (e.g. malcolmrey) omit canvas_*; infer from VAE /16.
    const cw = jsonU32(obj, "canvas_w") orelse
        if (kind == .audio) 0 else std.math.mul(u32, lw, geometry.VAE_SPATIAL) catch return error.BadMetaJson;
    const ch = jsonU32(obj, "canvas_h") orelse
        if (kind == .audio) 0 else std.math.mul(u32, lh, geometry.VAE_SPATIAL) catch return error.BadMetaJson;
    const mode = if (obj.get("mode")) |m| switch (m) {
        .string => m.string,
        else => "encode",
    } else "encode";
    const sf = jsonU32(obj, "source_frames") orelse 0;

    if (lt == 0) return error.BadMetaJson;
    if (kind != .audio and (lh == 0 or lw == 0 or cw == 0 or ch == 0)) return error.BadMetaJson;
    return .{
        .kind = kind,
        .latent_t = lt,
        .latent_h = lh,
        .latent_w = lw,
        .canvas_w = cw,
        .canvas_h = ch,
        .mode = mode,
        .source_frames = sf,
    };
}

/// A meta integer as u32: out of range reads as absent, so a crafted header cannot `@intCast` its way
/// past the bounds check (illegal at runtime on the scheduler's bill path, silent in a release build).
fn jsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    const max: f64 = @floatFromInt(std.math.maxInt(u32));
    const n: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return null,
    };
    if (!(n >= 0 and n <= max)) return null;
    return @intFromFloat(n);
}

pub fn formatMetaJson(allocator: std.mem.Allocator, meta: Meta) ![]u8 {
    return std.fmt.allocPrint(allocator, "{{\"kind\":\"{s}\",\"latent_t\":{d},\"latent_h\":{d},\"latent_w\":{d},\"canvas_w\":{d},\"canvas_h\":{d},\"mode\":\"{s}\",\"source_frames\":{d}}}", .{
        @tagName(meta.kind),
        meta.latent_t,
        meta.latent_h,
        meta.latent_w,
        meta.canvas_w,
        meta.canvas_h,
        meta.mode,
        meta.source_frames,
    });
}

/// `__metadata__.refmod_meta` out of a safetensors header (the 8-byte length-prefixed JSON that
/// opens the file). `header` is the whole JSON object; the meta is a JSON STRING field inside it.
pub fn metaFromHeader(allocator: std.mem.Allocator, header: []const u8) !Meta {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadMetaJson;
    const md = parsed.value.object.get("__metadata__") orelse return error.MissingMeta;
    if (md != .object) return error.MissingMeta;
    const raw = md.object.get(META_KEY) orelse return error.MissingMeta;
    if (raw != .string) return error.MissingMeta;
    return parseMetaJson(allocator, raw.string);
}

test "refmod meta: json roundtrip and cond tokens" {
    const a = std.testing.allocator;
    const m: Meta = .{
        .kind = .image,
        .latent_t = 1,
        .latent_h = 26,
        .latent_w = 48,
        .canvas_w = 768,
        .canvas_h = 416,
    };
    const j = try formatMetaJson(a, m);
    defer a.free(j);
    const back = try parseMetaJson(a, j);
    try std.testing.expect(back.kind == .image);
    try std.testing.expectEqual(@as(u32, 26), back.latent_h);
    try std.testing.expectEqual(@as(u32, 312), m.condVisualTokens());
}

test "refmod meta: a header carries its meta in __metadata__" {
    const a = std.testing.allocator;
    const header =
        \\{"latent":{"data_offsets":[0,1]},"__metadata__":{"refmod_meta":"{\"kind\":\"video\",\"latent_t\":22,\"latent_h\":32,\"latent_w\":48}"}}
    ;
    const m = try metaFromHeader(a, header);
    try std.testing.expectEqual(@as(u32, 22), m.latent_t);
    // Community packs omit canvas_*, which is inferred from the latent grid.
    try std.testing.expectEqual(@as(u32, 768), m.canvas_w);
    try std.testing.expectError(error.MissingMeta, metaFromHeader(a, "{}"));
}
