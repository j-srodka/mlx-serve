//! MiniMax-H3 text-to-audio-video on the media table (`/v1/video/generations`): FL2VA keyframes, REF2VA references,
//! the Turbo LoRA, chained windows and FastH3 Omni's PDD student. The request surface is NARROWER than LTX's: no CFG
//! scale and no pipeline mode, frames on a 17k+5 ladder; anything this backend cannot honor is a named refusal. The
//! result is the response's JSON members (24 fps RGB, 32 kHz stereo PCM16).

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const ops = @import("../../mlx/ops.zig");
const lora = @import("../../sdk/weights/lora.zig");
const image_pixels = @import("../../sdk/media/image_pixels.zig");
const video_out = @import("../../sdk/media/video_out.zig");
const frame_in = @import("../../sdk/media/frame_in.zig");
const wav = @import("../../sdk/media/wav.zig");
const h3 = @import("h3.zig");
const upscaler = @import("upscaler.zig");
const vsa = @import("vsa.zig");
const h3_refmod = @import("../../h3_refmod.zig");
const dit_stream_mod = @import("dit_stream.zig");
const admission_mod = @import("admission.zig");
const tr_mod = @import("token_reduction.zig");
const model_mod = @import("../../sdk/weights/load.zig");
const vae_mod = @import("vae.zig");
const audio_mod = @import("audio.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .set_loras = &setLoras,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const A = mlx.mlx_array;

pub const Engine = struct {
    model_dir: []u8,
    stream: mlx.mlx_stream,
    owns_stream: bool,
    machine: abi.Machine,
    geometry: h3.Geometry,
    /// The REF2VA partition (the pack's declared tasks; its files are the FL2VA ones).
    supports_refs: bool,
    /// A pack declaring the `fl2va` task (keyframes, pins, `latent_out`). A hybrid pack sets this AND `supports_refs`.
    supports_fl2va: bool,
    /// A pack declaring ref2va without t2va (FastH3 Omni) needs an image or video reference on every request.
    supports_t2va: bool,
    pdd: ?h3.Pdd,
    vsa: ?vsa.Contract,
    /// The text encoder and DiT kept loaded between requests while memory allows.
    resident: h3.Resident,
    /// The request's style LoRAs (`set_loras`), stacked with Turbo inside `generate`.
    lora_paths: [lora.MAX_LORAS][]u8 = undefined,
    lora_scales: [lora.MAX_LORAS]f32 = undefined,
    lora_n: usize = 0,
    result: []u8 = &.{},
    /// `POST /v1/video/refmods` response body (taken by the host after `refmodsExtract`).
    refmods_result: []u8 = &.{},

    fn freeLoras(e: *Engine) void {
        for (e.lora_paths[0..e.lora_n]) |p| gpa.free(p);
        e.lora_n = 0;
    }

    fn path(e: *const Engine, comptime name: []const u8) ![]u8 {
        return std.fmt.allocPrint(gpa, "{s}/" ++ name, .{e.model_dir});
    }

};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    var buf: [1 << 20]u8 = undefined;
    var why: Verdict = .{};
    const cfg = ctx.dir.readFile("config.json", &buf, &why) orelse "{}";
    const fail = struct {
        fn named(o: *Verdict, err: anyerror) ?*anyopaque {
            o.* = Verdict.named(.failed, @errorName(err));
            return null;
        }
    }.named;
    const geometry = config.geometry(gpa, cfg) catch |err| return fail(out, err);
    const pdd = h3.Pdd.fromConfig(gpa, cfg) catch |err| return fail(out, err);
    const contract = vsa.Contract.fromConfig(gpa, cfg) catch |err| return fail(out, err);
    const e = gpa.create(Engine) catch return fail(out, error.OutOfMemory);
    const owns = ctx.stream.ctx == null;
    e.* = .{
        .model_dir = gpa.dupe(u8, ctx.model_dir.slice()) catch {
            gpa.destroy(e);
            return fail(out, error.OutOfMemory);
        },
        .stream = if (owns) mlx.mlx_default_gpu_stream_new() else .{ .ctx = ctx.stream.ctx },
        .owns_stream = owns,
        .machine = if (ctx.machine) |m| m.* else .{},
        .geometry = geometry,
        .supports_refs = config.declaresTask(gpa, cfg, "ref2va"),
        .supports_fl2va = config.declaresTask(gpa, cfg, "fl2va"),
        .supports_t2va = config.declaresTask(gpa, cfg, "t2va"),
        .pdd = pdd,
        .vsa = contract,
        .resident = h3.Resident.init(gpa),
    };
    h3.registerResident(&e.resident);
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    h3.unregisterResident(&e.resident);
    _ = e.resident.release();
    e.freeLoras();
    gpa.free(e.result);
    if (e.refmods_result.len != 0) gpa.free(e.refmods_result);
    gpa.free(e.model_dir);
    if (e.owns_stream) _ = mlx.mlx_stream_free(e.stream);
    gpa.destroy(e);
}

/// The request's adapters, proven HERE: the DiT loads per request, so `loadFile`'s own check would be reached minutes
/// into a generation. They stack with Turbo, which `generate` puts first.
fn setLoras(ep: *anyopaque, loras: abi.Span(abi.Lora)) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.freeLoras();
    for (loras.slice()) |l| {
        lora.validatePath(l.path.slice()) catch return Verdict.refuse(.unsupported, "'lora_paths' must be absolute paths to readable .safetensors files");
        e.lora_paths[e.lora_n] = gpa.dupe(u8, l.path.slice()) catch return Verdict.refuse(.busy, "out of memory");
        e.lora_scales[e.lora_n] = l.scale;
        e.lora_n += 1;
    }
    return .ok;
}

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

/// `default` when omitted, else held to [lo, hi] before any cast.
fn stepsIn(b: *const job.Body, default: u32, lo: u32, hi: u32) ?u32 {
    const v = b.get("steps") orelse return default;
    const n: i64 = switch (v) {
        .integer => |i| i,
        .null => return default,
        else => return null,
    };
    return if (n < lo or n > hi) null else @intCast(n);
}

fn u32Field(b: *const job.Body, key: []const u8, default: u32) u32 {
    return @intCast(@min(b.uint(key) orelse default, std.math.maxInt(u32)));
}

/// `key` holds a value (absent and null are unset).
fn fieldSet(b: *const job.Body, key: []const u8) bool {
    const v = b.get(key) orelse return false;
    return v != .null;
}

fn pinNoiseField(b: *const job.Body) ?Verdict {
    const v = b.get("latent_pin_noise") orelse return null;
    return switch (v) {
        .float => |f| if (f < 0 or f > 1) bad("'latent_pin_noise' must be a number in [0, 1]") else null,
        .integer => |n| blk: {
            const f = @as(f32, @floatFromInt(n));
            break :blk if (f < 0 or f > 1) bad("'latent_pin_noise' must be a number in [0, 1]") else null;
        },
        else => bad("'latent_pin_noise' must be a number in [0, 1]"),
    };
}

fn parsePinAdvancedFields(b: *const job.Body, steps: u32, refine_sigmas: ?[]const f64, prefix_frames: u32, suffix_frames: u32, chain_windows: u32) Verdict {
    if (pinNoiseField(b)) |v| return v;
    const latent_prefix_from_step = u32Field(b, "latent_prefix_from_step", 0);
    const latent_suffix_from_step = u32Field(b, "latent_suffix_from_step", 0);
    const latent_prefix_output = if (fieldSet(b, "latent_prefix_output")) b.flag("latent_prefix_output") else true;
    const latent_suffix_output = if (fieldSet(b, "latent_suffix_output")) b.flag("latent_suffix_output") else true;
    const latent_pin_noise: f32 = if (b.get("latent_pin_noise")) |v| switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => unreachable,
    } else 0;
    const schedule_steps = if (refine_sigmas) |rs| @as(u32, @intCast(rs.len - 1)) else steps;
    if (h3.latentPinAdvancedRequestError(latent_prefix_from_step, latent_suffix_from_step, latent_prefix_output, latent_suffix_output, latent_pin_noise, prefix_frames, suffix_frames, chain_windows, schedule_steps)) |msg|
        return Verdict.named(.unsupported, msg);
    return .ok;
}

fn pm1Frame(bytes: []const u8, h: u32, w: u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) ?A {
    return frame_in.pm1(gpa, bytes, h, w, dt, s);
}

const Keyframes = struct {
    buf: [2]h3.Keyframe = undefined,
    n: usize = 0,

    fn deinit(k: *Keyframes) void {
        for (k.buf[0..k.n]) |kf| {
            _ = mlx.mlx_array_free(kf.pixels);
        }
    }
};

/// FL2VA keyframes: first = the geometry anchor (bf16), last = f32, both cover-cropped to the canvas. NOT graceful:
/// the user asked for THIS frame.
fn keyframes(b: *const job.Body, width: u32, height: u32, s: mlx.mlx_stream, out: *Keyframes) ?Verdict {
    inline for (.{ .{ "first_frame_image", h3.KeyframeAnchor.first, mlx.mlx_dtype.bfloat16 }, .{ "last_frame_image", h3.KeyframeAnchor.last, mlx.mlx_dtype.float32 } }) |k| {
        if (b.str(k[0])) |b64| if (b64.len > 0) {
            const bytes = job.imageUpload(gpa, b64) catch return bad("keyframe image is not valid base64");
            defer gpa.free(bytes);
            const undecodable = bad("keyframe image could not be decoded (PNG/JPEG expected)");
            const pixels = pm1Frame(bytes, height, width, k[2], s) orelse return undecodable;
            out.buf[out.n] = .{ .anchor = k[1], .pixels = pixels };
            out.n += 1;
            log.info("[video] minimax-h3 {s} keyframe conditioning engaged ({d}x{d})\n", .{ @tagName(k[1]), width, height });
        };
    }
    return null;
}

/// A reference WAV as the audio VAE reads it: 32 kHz stereo interleaved.
fn wav32kStereo(b64: []const u8) ![]f32 {
    const bytes = try job.base64Decode(gpa, b64);
    defer gpa.free(bytes);
    const dec = try wav.decode(gpa, bytes);
    defer gpa.free(dec.pcm);
    const stereo = try wav.toStereoInterleaved(gpa, dec.pcm, dec.channels);
    defer gpa.free(stereo);
    return wav.resampleLinear(gpa, stereo, 2, dec.sample_rate, @import("audio.zig").SAMPLE_RATE);
}

/// `[2, L]` f32 from interleaved stereo: the channels ride the batch axis.
fn planar(pcm: []const f32) !A {
    const frames = pcm.len / 2;
    const p = try gpa.alloc(f32, pcm.len);
    defer gpa.free(p);
    for (0..frames) |i| {
        p[i] = pcm[i * 2];
        p[frames + i] = pcm[i * 2 + 1];
    }
    return mlx.mlx_array_new_data(p.ptr, &[_]c_int{ 2, @intCast(frames) }, 2, .float32);
}

/// Every `stride`-th frame at `th`x`tw`: `[1,3,T,H,W]` for the VAE (`cat_axis` 2) or `[n,3,H,W]` for the tower (0).
fn videoFrames(frames: []const []u8, th: u32, tw: u32, stride: u32, cat_axis: c_int, s: mlx.mlx_stream) !?A {
    var g = ops.Graph.init(gpa, s);
    defer g.deinit();
    var parts: std.ArrayList(A) = .empty;
    defer parts.deinit(gpa);
    var i: usize = 0;
    while (i < frames.len) : (i += stride) {
        const f = g.adopt(pm1Frame(frames[i], th, tw, .bfloat16, s) orelse return null) catch return null;
        try parts.append(gpa, if (cat_axis == 2) f else try g.reshape(f, &.{ 1, 3, @intCast(th), @intCast(tw) }));
    }
    if (parts.items.len == 0) return null;
    return g.escape(try g.concat(parts.items, cat_axis));
}

/// The REF2VA references decoded into `out` in `resolveRefs` order; a reference the server cannot use is a named
/// refusal, never dropped (the generation would succeed and ignore what the user asked it to follow).
fn countRefModAudioPacks(items: []const h3.RefMedia) u32 {
    var n: u32 = 0;
    for (items) |m| {
        if (m.latent != null and m.ref.kind == .audio) n += 1;
    }
    return n;
}

fn refModPaths(req: *const abi.Request, b: *const job.Body, s: mlx.mlx_stream, out: *std.ArrayList(h3.RefMedia)) !?Verdict {
    const v = b.get("ref_mod_paths") orelse return null;
    if (v == .null) return null;
    if (v != .array) return bad("'ref_mod_paths' must be a JSON array of absolute .safetensors paths");
    if (v.array.items.len == 0) return null;
    if (v.array.items.len > h3.MAX_REF_TOTAL)
        return req.refuseFmt(.unsupported, "too many 'ref_mod_paths'", "too many 'ref_mod_paths' (max {d})", .{h3.MAX_REF_TOTAL});

    const io = std.Io.Threaded.global_single_threaded.io();
    var n_img: u32 = 0;
    var n_vid: u32 = 0;
    var n_aud: u32 = 0;
    for (v.array.items, 0..) |item, i| {
        if (item != .string) return req.refuseFmt(.unsupported, "a 'ref_mod_paths' entry is not a string", "'ref_mod_paths'[{d}] must be a JSON string", .{i});
        const path = item.string;
        if (!std.mem.endsWith(u8, path, ".safetensors"))
            return req.refuseFmt(.unsupported, "each 'ref_mod_paths' entry must be a .safetensors file", "'ref_mod_paths'[{d}] must end with .safetensors", .{i});
        h3_refmod.validateAbsoluteSafetensorsPath(io, path) catch
            return req.refuseFmt(.unsupported, "'ref_mod_paths' entries must be absolute .safetensors paths", "'ref_mod_paths'[{d}] must be an absolute path to a .safetensors file", .{i});
        var loaded = h3_refmod.load(gpa, io, path, s) catch
            return req.refuseFmt(.unsupported, "could not load a ref mod file", "could not load 'ref_mod_paths'[{d}] (missing latent tensor or refmod_meta)", .{i});
        const ordinal: u32 = switch (loaded.meta.kind) {
            .image => blk: {
                n_img += 1;
                break :blk n_img;
            },
            .video => blk: {
                n_vid += 1;
                break :blk n_vid;
            },
            .audio => blk: {
                n_aud += 1;
                if (n_aud > h3.MAX_REF_AUDIOS)
                    return req.refuseFmt(.unsupported, "too many audio ref mods", "too many audio ref mods (max {d})", .{h3.MAX_REF_AUDIOS});
                break :blk n_aud;
            },
        };
        const r = loaded.meta.toResolvedRef(ordinal, i);
        try out.append(gpa, .{ .ref = r, .latent = loaded.takeLatent() });
        log.info("[minimax-h3] ref mod #{d}: {s} {d}x{d} latent_t={d} path={s}\n", .{
            i + 1,
            @tagName(loaded.meta.kind),
            loaded.meta.canvas_w,
            loaded.meta.canvas_h,
            loaded.meta.latent_t,
            path,
        });
    }
    return null;
}

fn references(
    req: *const abi.Request,
    b: *const job.Body,
    gen_w: u32,
    gen_h: u32,
    gen_frames: u32,
    s: mlx.mlx_stream,
    out: *std.ArrayList(h3.RefMedia),
    limits: h3.RefLimits,
    audio_ordinal_base: u32,
) !?Verdict {
    const mode: h3.RefImageSizing = blk: {
        const raw = b.str("ref_image_size") orelse break :blk .match;
        if (std.mem.eql(u8, raw, "match")) break :blk .match;
        if (std.mem.eql(u8, raw, "max")) break :blk .max;
        return bad("'ref_image_size' must be \"match\" or \"max\"");
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var images: std.ArrayList([]u8) = .empty;
    var videos: std.ArrayList([][]u8) = .empty;
    var tracks: std.ArrayList(?[]f32) = .empty;
    var audios: std.ArrayList([]f32) = .empty;
    defer for (tracks.items) |t| if (t) |x| gpa.free(x);
    defer for (audios.items) |x| gpa.free(x);

    if (b.get("ref_images")) |v| if (v == .array) for (v.array.items, 0..) |item, i| {
        if (item != .string) return bad("'ref_images' must be an array of base64 PNG/JPEG strings");
        const bytes = job.imageUpload(a, item.string) catch return req.refuseFmt(.unsupported, "a 'ref_images' entry is not valid base64", "'ref_images'[{d}] is not valid base64", .{i});
        try images.append(a, bytes);
    };
    if (b.get("ref_videos")) |v| if (v == .array) for (v.array.items, 0..) |item, vi| {
        if (item != .object) return bad("'ref_videos' must be an array of {\"frames\":[…],\"audio\":\"…\"} objects");
        const fr = item.object.get("frames") orelse return req.refuseFmt(.unsupported, "a 'ref_videos' entry needs a 'frames' array", "'ref_videos'[{d}] needs a 'frames' array of base64 PNG/JPEG strings", .{vi});
        if (fr != .array) return req.refuseFmt(.unsupported, "a 'ref_videos' entry needs a 'frames' array", "'ref_videos'[{d}] needs a 'frames' array of base64 PNG/JPEG strings", .{vi});
        const frames = try a.alloc([]u8, fr.array.items.len);
        for (fr.array.items, frames, 0..) |f, *dst, fi| {
            if (f != .string) return req.refuseFmt(.unsupported, "a 'ref_videos' frames array is malformed", "'ref_videos'[{d}].frames must be an array of base64 PNG/JPEG strings", .{vi});
            dst.* = job.imageUpload(a, f.string) catch return req.refuseFmt(.unsupported, "a 'ref_videos' frame is not valid base64", "'ref_videos'[{d}].frames[{d}] is not valid base64", .{ vi, fi });
        }
        try videos.append(a, frames);
        var track: ?[]f32 = null;
        if (item.object.get("audio")) |au| if (au == .string and au.string.len > 0) {
            track = wav32kStereo(au.string) catch return req.refuseFmt(.unsupported, "a 'ref_videos' soundtrack could not be decoded", "'ref_videos'[{d}].audio must be a PCM16/PCM24/float32 WAV", .{vi});
        };
        try tracks.append(a, track);
    };
    if (b.get("ref_audios")) |v| if (v == .array) for (v.array.items, 0..) |item, i| {
        if (item != .string) return bad("'ref_audios' must be an array of base64 WAV strings");
        const pcm = wav32kStereo(item.string) catch return req.refuseFmt(.unsupported, "a 'ref_audios' entry could not be decoded", "'ref_audios'[{d}] must be a PCM16/PCM24/float32 WAV", .{i});
        try audios.append(a, pcm);
    };
    if (images.items.len + videos.items.len + audios.items.len == 0) return null;

    // Source dimensions are all `resolveRefs` sizes from: an unmeasurable reference is refused here, by field.
    const in_i = try a.alloc(h3.RefInput, images.items.len);
    for (images.items, in_i, 0..) |bytes, *r, i| {
        const sz = image_pixels.nativeSize(bytes) orelse
            return req.refuseFmt(.unsupported, "a 'ref_images' entry could not be decoded (PNG/JPEG expected)", "could not decode 'ref_images'[{d}] (PNG/JPEG expected)", .{i});
        r.* = .{ .kind = .image, .w = sz.w, .h = sz.h };
    }
    const in_v = try a.alloc(h3.RefInput, videos.items.len);
    for (videos.items, tracks.items, in_v, 0..) |fr, track, *r, i| {
        if (fr.len == 0) return req.refuseFmt(.unsupported, "a 'ref_videos' entry has no frames", "'ref_videos'[{d}] has no frames", .{i});
        const sz = image_pixels.nativeSize(fr[0]) orelse return req.refuseFmt(.unsupported, "a 'ref_videos' frame could not be decoded (PNG/JPEG expected)", "could not decode 'ref_videos'[{d}].frames[0] (PNG/JPEG expected)", .{i});
        // A reference longer than the generation is cut before it snaps to the ladder: the output cannot reach it.
        r.* = .{ .kind = .video, .w = sz.w, .h = sz.h, .frames = @min(@as(u32, @intCast(fr.len)), gen_frames), .soundtrack_samples = if (track) |p| @intCast(p.len / 2) else null };
    }
    const in_a = try a.alloc(h3.RefInput, audios.items.len);
    for (audios.items, in_a) |pcm, *r| r.* = .{ .kind = .audio, .audio_samples = @intCast(pcm.len / 2) };

    var res = switch (try h3.resolveRefs(gpa, in_i, in_v, in_a, gen_w, gen_h, mode, limits, audio_ordinal_base)) {
        .ok => |r| r,
        .reject => |why| {
            return switch (why) {
                .too_many_images => req.refuseFmt(.unsupported, "too many reference images", "too many reference images ('ref_images' takes at most {d})", .{limits.max_images}),
                .too_many_videos => req.refuseFmt(.unsupported, "too many reference videos", "too many reference videos ('ref_videos' takes at most {d})", .{limits.max_videos}),
                .too_many_audios => req.refuseFmt(.unsupported, "too many reference audios", "too many reference audios ('ref_audios' takes at most {d})", .{limits.max_audios}),
                .too_many_refs => req.refuseFmt(.unsupported, "too many references", "too many references: at most {d} files across 'ref_images', 'ref_videos' and 'ref_audios' combined", .{limits.max_total}),
                else => Verdict.named(.unsupported, why.message()),
            };
        },
    };
    defer res.deinit();
    // Decoded at the canvases the resolver picked: the VAE canvas for the DiT, the Qwen canvas for the tower.
    for (res.refs) |r| {
        try out.append(gpa, .{ .ref = r });
        const media = &out.items[out.items.len - 1];
        switch (r.kind) {
            .image => {
                const bytes = images.items[r.src_index];
                const vfit = h3.h3v.fitCanvas(r.canvas.h, r.canvas.w);
                const undecodable = req.refuseFmt(.unsupported, "a 'ref_images' entry could not be decoded (PNG/JPEG expected)", "could not decode 'ref_images'[{d}] (PNG/JPEG expected)", .{r.src_index});
                media.pixels = pm1Frame(bytes, r.canvas.h, r.canvas.w, .bfloat16, s) orelse return undecodable;
                media.vision = pm1Frame(bytes, vfit.h, vfit.w, .bfloat16, s) orelse return undecodable;
            },
            .video => {
                const fr = videos.items[r.src_index];
                const vfit = h3.h3v.fitCanvas(r.canvas.h, r.canvas.w);
                const undecodable = req.refuseFmt(.unsupported, "a 'ref_videos' frame could not be decoded (PNG/JPEG expected)", "could not decode a 'ref_videos'[{d}] frame (PNG/JPEG expected)", .{r.src_index});
                media.pixels = try videoFrames(fr[0..r.frames], r.canvas.h, r.canvas.w, 1, 2, s) orelse return undecodable;
                media.vision = try videoFrames(fr[0..r.frames], vfit.h, vfit.w, h3.qwenFrameStride(), 0, s) orelse return undecodable;
                if (tracks.items[r.src_index]) |pcm| media.waveform = try planar(pcm);
            },
            .audio => media.waveform = try planar(audios.items[r.src_index]),
        }
    }
    return null;
}

/// What `init_video` must match, from the request and the pack.
const InitNeeds = struct {
    width: u32,
    height: u32,
    /// The snapped frame count (17k+5) and what the request asked for.
    frame_count: u32,
    requested_frames: u32,
    audio_t: u32,
    steps: u32,
    pdd: bool,
    chain_windows: u32,
    audio_vae: bool,
};

/// The decoded `init_video`, owned until `deinit`.
const InitMedia = struct {
    pixels: ?A = null,
    waveform: ?A = null,
    silent: bool = false,
    step: u32 = 0,

    fn deinit(m: *InitMedia) void {
        if (m.pixels) |x| _ = mlx.mlx_array_free(x);
        if (m.waveform) |x| _ = mlx.mlx_array_free(x);
    }

    fn clip(m: *const InitMedia) ?h3.InitClip {
        const px = m.pixels orelse return null;
        return .{ .pixels = px, .waveform = m.waveform, .silent = m.silent, .step = m.step };
    }
};

/// A soundtrack trimmed or zero-padded to `want` stereo frames, when it is within one audio latent frame (25 ms) of
/// it; null otherwise. Caller owns.
fn fitSoundtrack(pcm: []const f32, want: usize) !?[]f32 {
    const have = pcm.len / 2;
    const slack = @import("audio.zig").HOP_LENGTH;
    if (@max(have, want) - @min(have, want) > slack) return null;
    const out = try gpa.alloc(f32, want * 2);
    @memset(out, 0);
    const n = @min(have, want) * 2;
    @memcpy(out[0..n], pcm[0..n]);
    return out;
}

/// `init_video` + `init_step` (video-to-video) decoded into `out`; a clip the run cannot start from is a named
/// refusal. Neither field set leaves `out` empty.
fn initClip(req: *const abi.Request, b: *const job.Body, need: InitNeeds, s: mlx.mlx_stream, out: *InitMedia) !?Verdict {
    const has_clip = fieldSet(b, "init_video");
    const has_step = fieldSet(b, "init_step");
    if (!has_clip and !has_step) return null;
    if (!has_step) return bad("'init_video' needs 'init_step': the step of the schedule to start from (1 to steps-1; lower keeps less of the clip)");
    if (!has_clip) return bad("'init_step' needs 'init_video': the clip to start from ({\"frames\":[…],\"audio\":\"…\"})");
    if (need.pdd) return bad("'init_video' is not supported on a PDD student pack (FastH3 Omni): its fused heads run a fixed schedule from pure noise — load a REF2VA, FL2VA or Flash pack");
    if (need.chain_windows > 1) return bad("'init_video' cannot ride chained windows: send it with 'chain_windows' 1");

    const sv = b.get("init_step").?;
    if (need.steps < 2) return req.refuseFmt(.unsupported, "'init_step' needs a run of at least 2 steps", "'init_step' needs a run of at least 2 steps; this run has {d}", .{need.steps});
    const k: i64 = if (sv == .integer) sv.integer else return req.refuseFmt(.unsupported, "'init_step' must be an integer", "'init_step' must be an integer in [1, {d}] for this {d}-step run", .{ need.steps - 1, need.steps });
    if (k < 1 or k >= need.steps) return req.refuseFmt(.unsupported, "'init_step' is outside [1, steps-1]", "'init_step' must be in [1, {d}] for this {d}-step run; got {d}", .{ need.steps - 1, need.steps, k });

    const v = b.get("init_video").?;
    if (v != .object) return bad("'init_video' must be an object {\"frames\":[base64 PNG/JPEG…],\"audio\":\"<base64 WAV>\"}");
    const fr = v.object.get("frames") orelse return bad("'init_video' needs a 'frames' array of base64 PNG/JPEG strings");
    if (fr != .array) return bad("'init_video' needs a 'frames' array of base64 PNG/JPEG strings");
    if (fr.array.items.len != need.frame_count)
        return req.refuseFmt(.unsupported, "'init_video' has the wrong number of frames", "'init_video' has {d} frames; this request needs exactly {d} ('num_frames' {d} on the 17k+5 ladder)", .{ fr.array.items.len, need.frame_count, need.requested_frames });

    // The soundtrack first: a bad one is refused before any frame is decoded. Without one, a pack with an audio VAE
    // starts from silence, so the audio rows are noised on the same clock as the video's. What lands in `out` is
    // owned by it: the caller's `deinit` frees whatever a refusal below leaves in it.
    const want: usize = @as(usize, need.audio_t) * @import("audio.zig").HOP_LENGTH;
    const au: std.json.Value = v.object.get("audio") orelse .null;
    if (au != .null) {
        if (au != .string) return bad("'init_video'.audio must be a base64 WAV string");
        if (!need.audio_vae) return bad("'init_video'.audio needs the pack's audio VAE (audio_vae.safetensors), which this pack does not ship");
        const pcm = wav32kStereo(au.string) catch return bad("'init_video'.audio must be a PCM16/PCM24/float32 WAV");
        defer gpa.free(pcm);
        const fitted = try fitSoundtrack(pcm, want) orelse
            return req.refuseFmt(.unsupported, "'init_video'.audio is not the clip's length", "'init_video'.audio is {d} samples at 32 kHz; this clip's soundtrack is {d} (within 800)", .{ pcm.len / 2, want });
        defer gpa.free(fitted);
        if (pcm.len / 2 != want) log.info("[video] minimax-h3 init_video soundtrack fitted from {d} to {d} samples\n", .{ pcm.len / 2, want });
        out.waveform = try planar(fitted);
    } else if (need.audio_vae) {
        const silence = try gpa.alloc(f32, want * 2);
        defer gpa.free(silence);
        @memset(silence, 0);
        log.info("[video] minimax-h3 init_video: no soundtrack, treated as silence\n", .{});
        out.waveform = try planar(silence);
        out.silent = true;
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const frames = try a.alloc([]u8, fr.array.items.len);
    for (fr.array.items, frames, 0..) |f, *dst, i| {
        if (f != .string) return bad("'init_video'.frames must be an array of base64 PNG/JPEG strings");
        dst.* = job.imageUpload(a, f.string) catch return req.refuseFmt(.unsupported, "an 'init_video' frame is not valid base64", "'init_video'.frames[{d}] is not valid base64", .{i});
        const sz = image_pixels.nativeSize(dst.*) orelse return req.refuseFmt(.unsupported, "an 'init_video' frame could not be decoded (PNG/JPEG expected)", "could not decode 'init_video'.frames[{d}] (PNG/JPEG expected)", .{i});
        if (sz.w != need.width or sz.h != need.height)
            return req.refuseFmt(.unsupported, "an 'init_video' frame is not the request's width x height", "'init_video'.frames[{d}] is {d}x{d}; every frame must be exactly {d}x{d} (the request's width x height)", .{ i, sz.w, sz.h, need.width, need.height });
    }

    out.pixels = try videoFrames(frames, need.height, need.width, 1, 2, s) orelse
        return bad("an 'init_video' frame could not be decoded (PNG/JPEG expected)");
    out.step = @intCast(k);
    return null;
}

/// Live memory: host RAM (what the OS will grant, and the total) from the request's machine, and the GPU's
/// working-set room. Unknown host RAM keeps nothing resident and skips the staged-canvas check.
pub const Mem = struct { host_avail: u64 = 0, total: u64 = 0, gpu_limit: u64, gpu_active: u64 };

pub fn memNow(req: *const abi.Request) Mem {
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    const m = req.machine orelse &abi.Machine{};
    return .{ .host_avail = m.ram_available, .total = m.ram_total, .gpu_limit = mlx.maxRecommendedWorkingSet(), .gpu_active = active };
}

/// The resident cache for this request, or null for the staged plan (whatever was held is released first, so the
/// staged peak starts from a clean slate). File sizes are read per request: a file can land while the server is up.
fn residentFor(e: *Engine, dir: *const abi.PackDir, activations: u64, mem: Mem) ?struct { r: *h3.Resident, bytes: u64 } {
    const need = config.residentBytes(dir.fileBytes("text_encoder.safetensors"), config.ditFileBytes(dir, &e.machine), dir.fileBytes("video_vae.safetensors") + dir.fileBytes("audio_vae.safetensors"), dir.fileBytes("turbo_lora.safetensors"), activations);
    const avail = config.availBytes(mem.host_avail, mem.gpu_limit, mem.gpu_active);
    if (!(config.residentEnabled() and !e.machine.ane_video and config.keepResident(avail, e.resident.bytes, need, config.residentMargin(mem.total)))) {
        _ = e.resident.release();
        return null;
    }
    return .{ .r = &e.resident, .bytes = need };
}

const UpscaleSpec = struct { tier: u32 = 1, factor: ?f64 = null };

/// `latent_upscale` `{factor?, tier?}` (the target canvas is the request's width/height).
fn parseUpscale(b: *const job.Body, out: *UpscaleSpec) ?Verdict {
    const uv = b.get("latent_upscale").?;
    if (uv != .object) return bad("'latent_upscale' must be an object with factor or width+height");
    const o = uv.object;
    if (o.get("tier")) |t| {
        const n: i64 = switch (t) {
            .integer => |i| i,
            else => return bad("'latent_upscale.tier' must be an integer 1–6"),
        };
        if (n < 1 or n > 6) return bad("'latent_upscale.tier' must be an integer 1–6");
        out.tier = @intCast(n);
    }
    if (o.get("factor")) |f| {
        out.factor = switch (f) {
            .float => |x| x,
            .integer => |n| @floatFromInt(n),
            else => return bad("'latent_upscale.factor' must be a number in [1, 4]"),
        };
        if (out.factor.? < upscaler.SCALE_MIN or out.factor.? > upscaler.SCALE_MAX)
            return bad("'latent_upscale.factor' must be a number in [1, 4]");
    }
    return null;
}

const UPSCALER_MISSING = "latent_upscale weights not found — pass --h3-upscaler or put a 2D v1 safetensors in the pack's latent_upscaler/";

const parseAudioHoldError = error{ BadAudioHold, TooManyAudioHolds };

fn jsonU32Field(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |n| if (n < 0) null else @intCast(n),
        .float => |f| if (f < 0) null else @intFromFloat(f),
        else => null,
    };
}

fn parseAudioHolds(b: *const job.Body, buf: *[8]h3.AudioHoldRange) parseAudioHoldError![]const h3.AudioHoldRange {
    const v = b.get("audio_hold") orelse return &.{};
    if (v != .array) return error.BadAudioHold;
    if (v.array.items.len > buf.len) return error.TooManyAudioHolds;
    for (v.array.items, 0..) |item, i| {
        switch (item) {
            .array => |arr| {
                if (arr.items.len != 2) return error.BadAudioHold;
                const a = jsonU32Field(arr.items[0]) orelse return error.BadAudioHold;
                const hi = jsonU32Field(arr.items[1]) orelse return error.BadAudioHold;
                buf[i] = .{ .start = a, .end = hi };
            },
            .object => |o| {
                const a = jsonU32Field(o.get("start") orelse return error.BadAudioHold) orelse return error.BadAudioHold;
                const hi = jsonU32Field(o.get("end") orelse return error.BadAudioHold) orelse return error.BadAudioHold;
                buf[i] = .{ .start = a, .end = hi };
            },
            else => return error.BadAudioHold,
        }
    }
    return buf[0..v.array.items.len];
}

/// `"refine": false`: the init sidecar's video latent through LatentResizer2D to the target grid, written to
/// `latent_out` with its audio copied through. No DiT and any latent T, so the upscaler's temporal chunks run across a
/// whole run of joined takes. The target is the request's width/height, else the factor times the sidecar's grid.
fn upscaleOnly(e: *Engine, req: *const abi.Request, b: *const job.Body) Verdict {
    const init_raw = b.str("latent_init_path") orelse "";
    const out_raw = b.str("latent_out") orelse "";
    const has_schedule = fieldSet(b, "refine_sigmas") or fieldSet(b, "refine_start_sigma") or fieldSet(b, "refine_audio");
    const has_conditions = for ([_][]const u8{
        "latent_prefix_frames", "latent_suffix_frames", "latent_prefix_path", "latent_suffix_path",
        "latent_prefix_from_step", "latent_suffix_from_step", "latent_prefix_output", "latent_suffix_output", "latent_pin_noise",
        "ref_images",           "ref_videos",           "ref_audios",         "ref_mod_paths",
        "first_frame_image",    "last_frame_image",     "chain_windows",
        "latent_mask_path",     "mask_hold",            "mask_feather",
        "audio_only",           "audio_hold",
    }) |k| {
        if (fieldSet(b, k)) break true;
    } else false;
    if (h3.upscaleOnlyRequestError(init_raw.len > 0, fieldSet(b, "latent_upscale"), out_raw.len > 0, has_schedule, has_conditions)) |msg|
        return Verdict.named(.unsupported, msg);
    var up: UpscaleSpec = .{};
    if (parseUpscale(b, &up)) |v| return v;
    const io = std.Io.Threaded.global_single_threaded.io();
    if (!std.fs.path.isAbsolute(init_raw)) return bad("'latent_init_path' must be an absolute path");
    if (!std.fs.path.isAbsolute(out_raw)) return bad("'latent_out' must be an absolute path");
    const parent = std.fs.path.dirname(out_raw) orelse return bad("'latent_out' must be an absolute path");
    (std.Io.Dir.openDirAbsolute(io, parent, .{}) catch return bad("'latent_out' parent directory does not exist")).close(io);
    const wpath = (upscaler.resolvePath(gpa, e.model_dir) catch return bad(UPSCALER_MISSING)) orelse return bad(UPSCALER_MISSING);
    defer gpa.free(wpath);

    const s = e.stream;
    const init_z = gpa.dupeSentinel(u8, init_raw, 0) catch return job.failure(error.OutOfMemory, "out of memory");
    defer gpa.free(init_z);
    const loaded = h3.loadLatentSidecar(gpa, init_z, s) catch |err| return switch (err) {
        error.BadLatentSidecarPack => bad("'latent_init_path' sidecar must declare pack fl2va"),
        error.MissingVideoLatent => bad("'latent_init_path' sidecar missing video_latent"),
        error.MissingAudioLatent => bad("'latent_init_path' sidecar missing audio_latent"),
        else => bad("'latent_init_path' could not be loaded"),
    };
    defer _ = mlx.mlx_array_free(loaded.video);
    defer _ = mlx.mlx_array_free(loaded.audio);
    const vs = mlx.getShape(loaded.video);
    if (vs.len != 5 or vs[1] != upscaler.IN_CH) return bad("'latent_init_path' video_latent must be [1, 24, T, H, W]");
    const lat_t: u32 = @intCast(vs[2]);
    const src_h: u32 = @intCast(vs[3]);
    const src_w: u32 = @intCast(vs[4]);
    var dst_h: u32 = undefined;
    var dst_w: u32 = undefined;
    if (fieldSet(b, "width") or fieldSet(b, "height")) {
        const width = u32Field(b, "width", 0);
        const height = u32Field(b, "height", 0);
        if (width == 0 or height == 0 or width % 32 != 0 or height % 32 != 0) return bad("width and height must be multiples of 32");
        dst_h = height / h3.VAE_SPATIAL;
        dst_w = width / h3.VAE_SPATIAL;
        if (up.factor) |f| if (@round(@as(f64, @floatFromInt(src_h)) * f) != @as(f64, @floatFromInt(dst_h)) or
            @round(@as(f64, @floatFromInt(src_w)) * f) != @as(f64, @floatFromInt(dst_w)))
            return bad("'latent_upscale.factor' does not match request width/height");
    } else {
        const f = up.factor orelse return bad("refine:false (upscale only) needs width+height or latent_upscale.factor");
        dst_h = @intFromFloat(@round(@as(f64, @floatFromInt(src_h)) * f));
        dst_w = @intFromFloat(@round(@as(f64, @floatFromInt(src_w)) * f));
        if (dst_h % 2 != 0 or dst_w % 2 != 0) return bad("latent_upscale.factor must land on width and height multiples of 32");
    }

    // The upscaler's chunk working set plus the whole run in and out (f32), against live memory.
    const run_bytes = @as(u64, lat_t) * upscaler.IN_CH * 4 * (@as(u64, src_h) * src_w + 2 * @as(u64, dst_h) * dst_w);
    const need = upscaler.workingSetBytes(0, dst_h, dst_w, lat_t) + run_bytes;
    const mem = memNow(req);
    const avail = config.availBytes(mem.host_avail, mem.gpu_limit, mem.gpu_active);
    if (avail > 0 and need > avail and !abi.skipMemPreflight(req.machine orelse &abi.Machine{})) {
        const gb = 1024.0 * 1024.0 * 1024.0;
        return req.refuseFmt(.unsupported, "the latent upscale does not fit in memory: upscale fewer frames", "latent upscale of {d} latent frames to {d}x{d} needs ~{d:.1} GB but {d:.1} GB is available: upscale fewer frames", .{
            lat_t, dst_w * h3.VAE_SPATIAL, dst_h * h3.VAE_SPATIAL, @as(f64, @floatFromInt(need)) / gb, @as(f64, @floatFromInt(avail)) / gb,
        });
    }

    var um = upscaler.Model.load(gpa, wpath) catch return bad("latent_upscale weights could not be loaded");
    defer um.deinit();
    const scaled = um.forward(gpa, loaded.video, dst_h, dst_w, up.tier, s) catch |err| return job.failure(err, "MiniMax-H3 latent upscale failed");
    defer _ = mlx.mlx_array_free(scaled);
    const out_z = gpa.dupeSentinel(u8, out_raw, 0) catch return job.failure(error.OutOfMemory, "out of memory");
    defer gpa.free(out_z);
    h3.saveLatentSidecar(out_z, scaled, loaded.audio, s) catch return Verdict.refuse(.failed, "MiniMax-H3 failed to write latent_out");
    log.info("[minimax-h3] latent upscale only: {d} latent frames {d}x{d} -> {d}x{d} (tier {d}), audio carried\n", .{ lat_t, src_w, src_h, dst_w, dst_h, up.tier });

    var esc: std.ArrayList(u8) = .empty;
    defer esc.deinit(gpa);
    appendJsonEscaped(gpa, &esc, out_raw) catch return job.failure(error.OutOfMemory, "out of memory");
    const members = std.fmt.allocPrint(gpa, "\"latent_out\":\"{s}\",\"latent_t\":{d},\"width\":{d},\"height\":{d}", .{ esc.items, lat_t, dst_w * h3.VAE_SPATIAL, dst_h * h3.VAE_SPATIAL }) catch
        return job.failure(error.OutOfMemory, "out of memory");
    gpa.free(e.result);
    e.result = members;
    return .ok;
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    const dir = req.dir orelse return Verdict.refuse(.failed, "minimax_h3: the host gave no pack dir");
    var b = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer b.deinit();
    // Streamed weights are priced for ONE window: `generateChain` retains every earlier window's
    // evaluated pixels and audio while the next one runs, and the shared estimate has no term for
    // them. Refused first — before the preflight, any header walk, weight load or conditioning pass.
    if (b.flag("dit_streaming") and u32Field(&b, "chain_windows", 1) > 1)
        return Verdict.named(.unsupported, "dit_streaming does not support chained windows (chain_windows > 1): send one window per request");
    // `config.billRequest` prices one arm or the other: a streamed budget covers the streamed read
    // phase and never the video-VAE encode stage a clip needs, so the pair reserves nothing here.
    if (b.flag("dit_streaming") and fieldSet(&b, "init_video"))
        return Verdict.named(.unsupported, "dit_streaming is not available with init_video: the streamed budget does not price a video-VAE encode stage, so send the clip unstreamed");
    // Before encode_only and refine:false. Both of those load weights and write a sidecar.
    // References are priced from the body (`config.refBill`), so they load nothing and admission is asked
    // about them too; a latent sidecar or an upscale would have to be read.
    if (b.flag("admission_only")) {
        if (!b.flag("dit_streaming")) return bad("admission_only requires dit_streaming");
        if (b.flag("encode_only")) return Verdict.named(.unsupported, "admission_only does not load weights; omit latent sidecars and latent_upscale");
        if (b.get("refine")) |rv| if (rv == .bool and !rv.bool)
            return Verdict.named(.unsupported, "admission_only does not load weights; omit latent sidecars and latent_upscale");
        inline for (.{ "latent_init_path", "latent_prefix_path", "latent_suffix_path", "latent_upscale", "latent_mask_path" }) |field| {
            if (fieldSet(&b, field)) return Verdict.named(.unsupported, "admission_only does not load weights; omit latent sidecars and latent_upscale");
        }
    }
    if (b.flag("encode_only")) {
        const frames = b.get("video_frames") orelse return req.refuseFmt(.unsupported, "missing 'video_frames'", "'encode_only' needs 'video_frames': base64 JPEG frames", .{});
        const out = b.str("latent_out") orelse return bad("'latent_out' must be an absolute path");
        if (!std.fs.path.isAbsolute(out)) return bad("'latent_out' must be an absolute path");
        const width = u32Field(&b, "width", 256);
        const height = u32Field(&b, "height", 256);
        if (width % 32 != 0 or height % 32 != 0) return bad("width and height must be multiples of 32");
        if (frames != .array) return bad("'video_frames' must be an array of base64 PNG/JPEG strings");
        const n = std.math.cast(u32, frames.array.items.len) orelse return bad("too many 'video_frames'");
        const snapped = h3.snapEncodeFrames(n) orelse return bad("'video_frames' needs at least 5 frames");
        inline for (.{
            "prompt",               "steps",           "refine",          "refine_sigmas",     "refine_start_sigma", "refine_audio",
            "latent_prefix_frames", "latent_suffix_frames", "latent_prefix_path", "latent_suffix_path", "latent_init_path",
            "latent_upscale",       "ref_images",      "ref_videos",      "ref_audios",        "ref_mod_paths",
            "first_frame_image",    "last_frame_image", "turbo",          "lora_paths",        "lora_scales",
            "audio_only",           "audio_hold",
        }) |field| {
            if (fieldSet(&b, field)) return bad("'" ++ field ++ "' is not supported with 'encode_only'");
        }
        if (u32Field(&b, "chain_windows", 1) > 1) return bad("'chain_windows' is not supported with 'encode_only'");
        const vae_bytes = dir.fileBytes("video_vae.safetensors") + if (fieldSet(&b, "audio")) dir.fileBytes("audio_vae.safetensors") else @as(u64, 0);
        const activations = encodeOnlyActivationBytes(width, height, snapped);
        const mem = memNow(req);
        const bill = config.canvasBill(vae_bytes, activations, mem.host_avail, mem.gpu_limit, mem.gpu_active, mlx.cudaAvailable());
        if (config.refuseStagedCanvasBill(vae_bytes, bill.need, bill.avail, abi.skipMemPreflight(req.machine orelse &abi.Machine{})))
            return bad("the VAE encode does not fit in memory: use a smaller canvas or fewer frames");
        return runEncodeOnly(e, req, &b, width, height, snapped, out, progress);
    }
    if (b.get("refine")) |v| {
        if (v != .bool) return bad("'refine' must be true or false");
        if (!v.bool) return upscaleOnly(e, req, &b);
    }
    const prompt = b.str("prompt") orelse return bad("missing 'prompt'");
    if (prompt.len == 0) return bad("empty 'prompt'");
    // `cfg_scale` / `stg_scale` / `pipeline` are ignored, not refused: the app sends them for every video backend and
    // H3 is CFG-distilled and single-pipeline, so there is nothing they could have selected.

    const audio_only = b.flag("audio_only");
    var audio_hold_buf: [8]h3.AudioHoldRange = undefined;
    const audio_holds = parseAudioHolds(&b, &audio_hold_buf) catch |msg| return switch (msg) {
        error.BadAudioHold => bad("'audio_hold' must be an array of [start, end] inclusive audio latent T indices"),
        error.TooManyAudioHolds => bad("too many audio_hold ranges (max 8)"),
    };
    var audio_only_steps_snap_from: ?u32 = null;
    const turbo = b.flag("turbo");
    const pdd_steps: ?u32 = if (e.pdd) |p| p.steps() else null;
    const two_time = if (e.geometry.two_time) |*tt| tt else null;
    if (turbo and (pdd_steps != null or two_time != null)) return bad("'turbo' is the base model's few-step adapter — this pack is already a distilled student and runs its own trained steps");
    if (two_time != null and e.lora_n > 0) return bad("'lora_paths' targets the base model's blocks — a two-time pack has dropped and factored some of them");
    if (turbo and dir.fileBytes("turbo_lora.safetensors") == 0) return bad("this pack has no turbo_lora.safetensors — download minimax_h3_turbo_4step_ema_ckpt850.safetensors from hf.co/larryvrh/MiniMax-H3-Turbo-Lora (Apache-2.0) into the model folder as turbo_lora.safetensors");

    const width = u32Field(&b, "width", h3.geometry.DEFAULT_SIDE);
    const height = u32Field(&b, "height", h3.geometry.DEFAULT_SIDE);
    const steps = if (audio_only) ao: {
        if (b.get("steps")) |v| {
            const raw: u32 = switch (v) {
                .integer => |n| @intCast(n),
                .float => |f| @intFromFloat(f),
                else => return bad("'steps' must be in [1,100]"),
            };
            if (raw != h3.AUDIO_ONLY_STEPS) audio_only_steps_snap_from = raw;
        }
        break :ao h3.AUDIO_ONLY_STEPS;
    } else if (pdd_steps) |n|
        stepsIn(&b, n, n, n) orelse return req.refuseFmt(.unsupported, "this pack runs a fixed step count — omit 'steps'", "this pack is a distilled student that runs exactly {d} steps — omit 'steps' or send {d}", .{ n, n })
    else if (two_time) |tt| tts: {
        const n = stepsIn(&b, tt.default_steps, 1, h3.TwoTime.MAX_STEPS) orelse 0;
        if (tt.grid(n) == null) return req.refuseFmt(.unsupported, "this pack samples only the step counts it was trained for", "this pack samples only the step counts it was trained for ({any}) — omit 'steps' for {d}", .{ tt.steps[0..tt.n_grids], tt.default_steps });
        break :tts n;
    } else
        stepsIn(&b, if (turbo) 4 else 30, 1, 100) orelse return bad("'steps' must be in [1,100]");
    const seed = b.uint("seed") orelse 0;
    const dit_streaming = b.flag("dit_streaming");
    const admission_only = b.flag("admission_only");
    if (dit_streaming and @import("../../sdk/blocks/dit/w8a8.zig").w8a8State().enabled)
        return Verdict.named(.unsupported, "dit_streaming cannot be used with int8 DiT weights (--w8a8)");
    if (dit_streaming and e.vsa != null)
        return Verdict.named(.unsupported, "dit_streaming does not support VSA (FastH3 Omni) packs");
    if (dit_streaming and two_time != null)
        return bad("dit_streaming does not support factored two-time packs");
    const layers: ?u32 = if (fieldSet(&b, "layers")) u32Field(&b, "layers", 0) else null;
    const token_reduction = b.flag("token_reduction");
    const distilled_for_speed = turbo or pdd_steps != null or two_time != null or audio_only;
    const fast_for_tr: ?bool = if (b.get("fast")) |v| (if (v == .bool) v.bool else null) else null;
    const speed_for_tr = h3.resolveSpeed(fast_for_tr, distilled_for_speed);
    if (token_reduction) {
        // The reduced domain's restore seam sits at block 40, so the CHECKPOINT's own block count
        // decides whether the flag is legal — a request cannot say how deep the model is.
        if (tr_mod.tokenReductionRefusal(width, height, e.geometry.dit.num_layers, speed_for_tr.bcast_k > 0 or speed_for_tr.step_cache > 0)) |msg|
            return Verdict.named(.unsupported, msg);
        if (e.vsa != null)
            return Verdict.named(.unsupported, "token_reduction cannot be combined with VSA sparse attention");
    }
    const requested_frames = u32Field(&b, "num_frames", h3.geometry.DEFAULT_FRAMES);
    if (width % 32 != 0 or height % 32 != 0) return bad("width and height must be multiples of 32");
    if (turbo and steps < 4) return bad("turbo needs at least 4 steps (the distillation's own floor, and its default)");

    // Chained windows ride FL2VA keyframe conditioning: `num_frames` is per window.
    const chain_windows = u32Field(&b, "chain_windows", 1);
    if (chain_windows < 1 or chain_windows > 6) return bad("chain_windows must be 1-6");
    if (chain_windows > 1 and e.supports_refs and !e.supports_fl2va) return bad("chained windows ride FL2VA keyframe conditioning — the REF2VA pack cannot serve them; load an FL2VA checkpoint");

    const latent_prefix_frames = u32Field(&b, "latent_prefix_frames", 0);
    const latent_suffix_frames = u32Field(&b, "latent_suffix_frames", 0);
    const latent_out_raw = b.str("latent_out");
    const latent_prefix_path_raw = b.str("latent_prefix_path");
    const latent_suffix_path_raw = b.str("latent_suffix_path");
    const latent_init_raw = b.str("latent_init_path");
    const latent_mask_raw = b.str("latent_mask_path");
    const has_latent_mask = latent_mask_raw != null and latent_mask_raw.?.len > 0;
    const mask_feather = u32Field(&b, "mask_feather", 0);
    const mask_hold_raw = b.str("mask_hold");
    const has_latent_init = latent_init_raw != null and latent_init_raw.?.len > 0;
    const has_latent_upscale = fieldSet(&b, "latent_upscale");
    const refine_audio = b.flag("refine_audio");
    var refine_sigmas_buf: [16]f64 = undefined;
    var refine_sigmas: ?[]const f64 = null;
    if (b.get("refine_sigmas")) |v| {
        if (v != .array) return bad("'refine_sigmas' must be an array of descending sigmas ending at 0");
        if (v.array.items.len < 2 or v.array.items.len > refine_sigmas_buf.len)
            return bad("'refine_sigmas' must have 2–16 values ending at 0");
        for (v.array.items, 0..) |item, i| {
            refine_sigmas_buf[i] = switch (item) {
                .float => |f| f,
                .integer => |n| @floatFromInt(n),
                else => return bad("'refine_sigmas' must be an array of descending sigmas ending at 0"),
            };
        }
        refine_sigmas = refine_sigmas_buf[0..v.array.items.len];
        if (h3.refineSigmasError(refine_sigmas.?)) |msg| return Verdict.named(.unsupported, msg);
    } else if (b.float("refine_start_sigma")) |start| {
        const mapped = h3.refineScheduleFromStart(gpa, start, steps, h3.SIGMA_SHIFT_VIDEO) catch return bad("'refine_start_sigma' must be in (0, 1]");
        defer gpa.free(mapped);
        if (mapped.len > refine_sigmas_buf.len) return bad("'refine_sigmas' must have 2–16 values ending at 0");
        @memcpy(refine_sigmas_buf[0..mapped.len], mapped);
        refine_sigmas = refine_sigmas_buf[0..mapped.len];
        if (h3.refineSigmasError(refine_sigmas.?)) |msg| return Verdict.named(.unsupported, msg);
    }
    if (h3.editMaskRequestError(has_latent_mask, has_latent_init, chain_windows, mask_hold_raw)) |msg|
        return Verdict.named(.unsupported, msg);
    if (audio_only and !has_latent_init) return bad("audio_only requires latent_init_path");
    if ((refine_sigmas != null or refine_audio or has_latent_upscale or has_latent_mask) and !has_latent_init)
        return bad("latent_init_path is required for refine / latent_upscale");
    if (audio_only and refine_sigmas != null) return Verdict.named(.unsupported, "audio_only takes a fixed 9-point audio schedule — omit refine_sigmas");
    var up: UpscaleSpec = .{};
    if (has_latent_upscale) if (parseUpscale(&b, &up)) |v| return v;
    const up_tier = up.tier;
    const up_factor = up.factor;
    const has_latent_out = latent_out_raw != null and latent_out_raw.?.len > 0;
    const has_latent_prefix_path = latent_prefix_path_raw != null and latent_prefix_path_raw.?.len > 0;
    const has_latent_suffix_path = latent_suffix_path_raw != null and latent_suffix_path_raw.?.len > 0;

    // Snapped to the model's own ladder, and said so: a silently different length drifts the client's audio mux.
    const shape = h3.temporalShape(requested_frames);
    if (h3.audioOnlyRequestError(
        audio_only,
        has_latent_init,
        chain_windows,
        latent_prefix_frames,
        latent_suffix_frames,
        refine_sigmas != null or b.float("refine_start_sigma") != null or refine_audio,
        audio_holds,
        shape.audio_t,
    )) |msg| return Verdict.named(.unsupported, msg);
    if (h3.latentPrefixRequestError(latent_prefix_frames, chain_windows, shape.frame_count, e.supports_fl2va, has_latent_prefix_path)) |msg| return Verdict.named(.unsupported, msg);
    if (h3.latentSuffixRequestError(latent_suffix_frames, chain_windows, shape.frame_count, e.supports_fl2va, has_latent_suffix_path)) |msg| return Verdict.named(.unsupported, msg);
    if (h3.latentPinWindowError(latent_prefix_frames, latent_suffix_frames, shape.frame_count)) |msg| return Verdict.named(.unsupported, msg);
    const pin_adv = parsePinAdvancedFields(&b, steps, refine_sigmas, latent_prefix_frames, latent_suffix_frames, chain_windows);
    if (!pin_adv.isOk()) return pin_adv;
    const latent_prefix_from_step = u32Field(&b, "latent_prefix_from_step", 0);
    const latent_suffix_from_step = u32Field(&b, "latent_suffix_from_step", 0);
    const latent_prefix_output = if (fieldSet(&b, "latent_prefix_output")) b.flag("latent_prefix_output") else true;
    const latent_suffix_output = if (fieldSet(&b, "latent_suffix_output")) b.flag("latent_suffix_output") else true;
    const latent_pin_noise: f32 = if (b.get("latent_pin_noise")) |v| switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => 0,
    } else 0;
    if (has_latent_prefix_path and latent_prefix_frames == 0) return bad("latent_prefix_path requires latent_prefix_frames");
    if (has_latent_suffix_path and latent_suffix_frames == 0) return bad("latent_suffix_path requires latent_suffix_frames");
    if (has_latent_out and !e.supports_fl2va) return bad("latent_out is FL2VA only — load an FL2VA checkpoint");
    if (has_latent_out and shape.frame_count == 1) return bad("num_frames 1 is a still and cannot use latent_out");
    if (has_latent_prefix_path and !e.supports_fl2va) return bad("latent_prefix_path is FL2VA only — load an FL2VA checkpoint");
    if (has_latent_prefix_path and shape.frame_count == 1) return bad("num_frames 1 is a still and cannot use latent_prefix_path");
    if (has_latent_suffix_path and !e.supports_fl2va) return bad("latent_suffix_path is FL2VA only — load an FL2VA checkpoint");
    if (has_latent_suffix_path and shape.frame_count == 1) return bad("num_frames 1 is a still and cannot use latent_suffix_path");

    const overlap: u32 = if (latent_prefix_frames > 0) latent_prefix_frames else 0;
    const delivered = h3.chainDeliveredFrames(chain_windows, shape.frame_count, overlap);
    const rgb = video_out.rgbBytes(delivered, width, height);
    if (rgb > video_out.MAX_RGB_BYTES) return req.refuseFmt(.unsupported, video_out.TOO_LARGE, video_out.TOO_LARGE_FMT, .{ delivered, width, height, rgb / (1024 * 1024), video_out.MAX_RGB_BYTES / (1024 * 1024) });

    const s = e.stream;
    var kfs: Keyframes = .{};
    defer kfs.deinit();
    if (keyframes(&b, width, height, s, &kfs)) |v| return v;

    var refs: std.ArrayList(h3.RefMedia) = .empty;
    defer {
        for (refs.items) |*m| m.deinit();
        refs.deinit(gpa);
    }
    const has_live_refs = fieldSet(&b, "ref_images") or fieldSet(&b, "ref_videos") or fieldSet(&b, "ref_audios");
    const has_ref_mod_paths = fieldSet(&b, "ref_mod_paths");
    if (admission_only) {
        if (!dit_streaming) return bad("admission_only requires dit_streaming");
        if (has_latent_init or has_latent_prefix_path or has_latent_suffix_path or has_latent_upscale or has_latent_mask)
            return Verdict.named(.unsupported, "admission_only does not load weights; omit latent sidecars and latent_upscale");
    }
    if (has_ref_mod_paths and fieldSet(&b, "ref_images"))
        return Verdict.named(.unsupported, "do not mix 'ref_mod_paths' with ref_images");
    if ((has_live_refs or has_ref_mod_paths) and !e.supports_refs)
        return bad("this MiniMax-H3 pack does not support references (it declares no 'ref2va' task) — load a REF2VA checkpoint");
    const has_refs_intent = has_live_refs or has_ref_mod_paths;
    const ref_pins_ok = e.supports_fl2va and e.supports_refs;
    if (h3.refCompatError(has_refs_intent, chain_windows, latent_prefix_frames, latent_suffix_frames, ref_pins_ok)) |msg|
        return Verdict.named(.unsupported, msg);
    const io = std.Io.Threaded.global_single_threaded.io();
    if (has_latent_out) {
        const raw = latent_out_raw.?;
        if (!std.fs.path.isAbsolute(raw)) return bad("'latent_out' must be an absolute path");
        const parent = std.fs.path.dirname(raw) orelse return bad("'latent_out' must be an absolute path");
        const d = std.Io.Dir.openDirAbsolute(io, parent, .{}) catch return bad("'latent_out' parent directory does not exist");
        d.close(io);
    }
    // admission_only loads no weights, so it prices the body's own payload headers instead of
    // decoding them; the live path decodes and bills what it actually holds (`refEncode` below).
    var ref_bill: config.RefBill = .{};
    if (admission_only and (has_live_refs or has_ref_mod_paths)) {
        ref_bill = config.refBill(gpa, dir, b.object(), width, height, shape.frame_count) catch
            return Verdict.named(.unsupported, "the reference payloads could not be priced — their own headers are unreadable");
    } else {
        if (has_ref_mod_paths) if (refModPaths(req, &b, s, &refs) catch |err| return job.failure(err, "MiniMax-H3 generation failed")) |v| return v;
        const audio_ref_mods = countRefModAudioPacks(refs.items);
        if (has_live_refs) if (references(req, &b, width, height, shape.frame_count, s, &refs, h3.RefLimits.generation, audio_ref_mods) catch |err| return job.failure(err, "MiniMax-H3 generation failed")) |v| return v;
    }
    if (refs.items.len > h3.MAX_REF_TOTAL)
        return req.refuseFmt(.unsupported, "too many references", "too many references: at most {d} files across live refs and ref_mod_paths combined", .{h3.MAX_REF_TOTAL});
    const has_refs = has_refs_intent or refs.items.len > 0;
    if (h3.refineRequestError(has_latent_init, has_latent_upscale, e.supports_fl2va, chain_windows, has_refs, ref_pins_ok, e.pdd != null, e.geometry.two_time != null)) |msg|
        return Verdict.named(.unsupported, msg);
    var kf_has_first = false;
    var kf_has_last = false;
    for (kfs.buf[0..kfs.n]) |kf| switch (kf.anchor) {
        .first => kf_has_first = true,
        .last => kf_has_last = true,
    };
    if (h3.keyframeSidecarBindingError(kf_has_first, kf_has_last, has_latent_prefix_path, has_latent_suffix_path)) |msg| return Verdict.named(.unsupported, msg);
    if (e.supports_refs and !e.supports_t2va) {
        // `admission_only` decodes nothing, so the body's own lists answer for it.
        const visual = blk: {
            if (has_live_refs and (fieldSet(&b, "ref_images") or fieldSet(&b, "ref_videos"))) break :blk true;
            for (refs.items) |m| if (m.ref.kind != .audio) break :blk true;
            break :blk false;
        };
        if (!visual) return bad("this pack generates from references — attach at least one image or video ('ref_images' / 'ref_videos')");
    }

    var init: InitMedia = .{};
    defer init.deinit();
    const init_t0 = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .boot);
    if (initClip(req, &b, .{
        .width = width,
        .height = height,
        .frame_count = shape.frame_count,
        .requested_frames = requested_frames,
        .audio_t = shape.audio_t,
        .steps = steps,
        .pdd = pdd_steps != null,
        .chain_windows = chain_windows,
        .audio_vae = dir.fileBytes("audio_vae.safetensors") > 0,
    }, s, &init) catch |err| return job.failure(err, "MiniMax-H3 generation failed")) |v| return v;
    if (init.pixels != null) log.info("[video] minimax-h3 init_video decoded from the request in {d} ms (base64 + image decode)\n", .{
        @as(u64, @intCast(init_t0.untilNow(std.Io.Threaded.global_single_threaded.io(), .boot).nanoseconds)) / 1_000_000,
    });

    // The request's own activations price the resident plan; when it does not fit, the staged DiT stage is checked
    // here, before any stage loads, since a Metal OOM mid-step is uncatchable.
    const distilled = turbo or pdd_steps != null or two_time != null or audio_only;
    const fast: ?bool = if (b.get("fast")) |v| (if (v == .bool) v.bool else null) else null;
    const speed = h3.resolveSpeed(fast, distilled);
    const bcast_row: u64 = if (speed.bcast_k > 0) @as(u64, e.geometry.dit.num_layers) * e.geometry.dit.hidden_size * 2 else 0;
    var ref_blocks_buf: [h3.MAX_REF_TOTAL]h3.RefBlock = undefined;
    const ref_blocks = blk: {
        if (refs.items.len == 0) break :blk @as([]const h3.RefBlock, &.{});
        for (refs.items, 0..) |m, i| ref_blocks_buf[i] = h3.refBlockFor(m.ref);
        break :blk ref_blocks_buf[0..refs.items.len];
    };
    // The streamed estimate carries the prompt's ceiling rows: a prompt is at most
    // MAX_STREAM_PROMPT_TOKENS tokens (refused above, before the text encoder loads), and those rows
    // live in the DiT sequence and its attention cache for every step. A reference block's rows are
    // CONDITION rows: they are extra DiT rows on every step, so they cannot be streamed either.
    // Checked: `refCondRows` saturates on an unvalidated grid, and a saturated total must refuse rather
    // than wrap back into a small bill.
    const no_bill = "the conditioning rows of this request do not fit a bill";
    var rows = std.math.add(u64, config.requestRows(width, height, shape.frame_count, @intCast(kfs.n)), h3.refCondRows(ref_blocks)) catch return Verdict.named(.unsupported, no_bill);
    rows = std.math.add(u64, rows, ref_bill.rows) catch return Verdict.named(.unsupported, no_bill);
    const stream_rows = std.math.add(u64, rows, h3.MAX_STREAM_PROMPT_TOKENS) catch return Verdict.named(.unsupported, no_bill);
    const activations = config.activationBytes(rows, bcast_row);
    if (dit_streaming) _ = e.resident.release();
    // The streamed estimate bills the encoder's prompt forward as a FUSED attention pass (no heads x tokens x
    // tokens scores, see `stream_budget.teTransientBytes`). MLX is verified to fuse only at the shipped
    // encoder's head width, so a pack outside that envelope is refused by name here — before a header walk, a
    // weight load or one conditioning pass — instead of being admitted on a reserve that does not cover the
    // fallback's scores.
    if (dit_streaming and h3.streamTeHeadDimRefusal(e.geometry.te.head_dim))
        return Verdict.named(.unsupported, h3.te_head_dim_refusal);
    const mem = memNow(req);
    const vae_file = dir.fileBytes("video_vae.safetensors");
    const encode_held = if (init.pixels != null) config.encodeHeldBytes(width, height, shape.frame_count) else h3.geometry.encodePassBytes();
    const up_ws = if (has_latent_upscale) upscaler.workingSetBytes(0, height / h3.VAE_SPATIAL, width / h3.VAE_SPATIAL, shape.latent_t) else 0;
    const skip_bill = abi.skipMemPreflight(req.machine orelse &abi.Machine{});
    // A streamed render never keeps the set and prices its own read phase (below), so it skips the
    // staged plan; its reserve came from `config.billRequest`.
    const plan: config.Plan = if (dit_streaming) .{} else config.plan(.{
        .sizes = .{
            .te = dir.fileBytes("text_encoder.safetensors"),
            .dit_file = config.ditFileBytes(dir, &e.machine),
            .video_vae = vae_file,
            .audio_vae = dir.fileBytes("audio_vae.safetensors"),
            .turbo_lora = dir.fileBytes("turbo_lora.safetensors"),
        },
        // A two-time DiT's AdaLN takes a 16-wide embedding: precompute frees next to nothing of it.
        .precompute = two_time == null,
        .turbo = turbo,
        .may_keep = config.residentEnabled() and !e.machine.ane_video,
        .cache_now = e.resident.bytes,
        .host_avail = mem.host_avail,
        .total_ram = mem.total,
        .gpu_limit = mem.gpu_limit,
        .gpu_active = mem.gpu_active,
        .weights_page = mlx.cudaAvailable(),
        .activations = activations,
        .encode_held = encode_held,
        .init = init.pixels != null,
        .billed_lift = config.billedEncodeLift(vae_file, encode_held, &e.machine),
    });
    var streamed_estimate: ?config.stream_budget.Estimate = null;
    if (dit_streaming) {
        const dit_path = e.path("transformer.safetensors") catch return job.failure(error.OutOfMemory, "out of memory");
        defer gpa.free(dit_path);
        const te_path = e.path("text_encoder.safetensors") catch return job.failure(error.OutOfMemory, "out of memory");
        defer gpa.free(te_path);
        var te_h = dit_stream_mod.scanHeader(gpa, te_path) catch return bad("text_encoder header unreadable");
        defer te_h.deinit();
        var lora_bytes: u64 = 0;
        if (turbo) lora_bytes += dir.fileBytes("turbo_lora.safetensors");
        for (e.lora_paths[0..e.lora_n]) |lp| {
            const f = std.Io.Dir.openFileAbsolute(io, lp, .{}) catch continue;
            const st = f.stat(io) catch {
                f.close(io);
                continue;
            };
            f.close(io);
            lora_bytes += st.size;
        }
        if (dit_stream_mod.refuseUnsupportedPack(gpa, &te_h, e.geometry.dit.num_layers, e.vsa != null, two_time != null)) |why|
            return Verdict.named(.unsupported, why);
        var dit_h = dit_stream_mod.scanHeader(gpa, dit_path) catch return bad("transformer header unreadable");
        defer dit_h.deinit();
        if (dit_stream_mod.refuseUnsupportedPack(gpa, &dit_h, e.geometry.dit.num_layers, e.vsa != null, two_time != null)) |why|
            return Verdict.named(.unsupported, why);
        // The read phase that encodes the references: the VAE file and the largest single
        // reference's transient, the vision tower over its grid, the audio VAE over its clip.
        // `admission_only` decoded no reference, so it reports the bill's own phase.
        var resolved_buf: [h3.MAX_REF_TOTAL]h3.ResolvedRef = undefined;
        var encoded_buf: [h3.MAX_REF_TOTAL]bool = undefined;
        for (refs.items, 0..) |m, i| {
            resolved_buf[i] = m.ref;
            encoded_buf[i] = m.latent == null;
        }
        const ref_encode = ref_phase: {
            if (admission_only) break :ref_phase ref_bill.encode;
            break :ref_phase config.refEncode(
                resolved_buf[0..refs.items.len],
                encoded_buf[0..refs.items.len],
                dir.fileBytes("video_vae.safetensors"),
                dir.fileBytes("audio_vae.safetensors"),
            ) catch return Verdict.named(.unsupported, "the reference read phase could not be priced");
        };
        streamed_estimate = config.streamingBudget(dir, .{
            .num_layers = e.geometry.dit.num_layers,
            .hidden_size = e.geometry.dit.hidden_size,
            .steps = if (refine_sigmas) |rs| @max(steps, @as(u32, @intCast(rs.len - 1))) else steps,
            .rows = stream_rows,
            .width = width,
            .height = height,
            .frames = shape.frame_count,
            .lora_bytes = lora_bytes,
            .bcast_row_bytes = bcast_row,
            .auxiliary_bytes = up_ws +| config.sidecarBytes(b.object()),
            .te = config.stream_budget.teDims(e.geometry.te),
            .refs = ref_encode,
            .working_bytes = config.workingBytes(req.machine orelse &e.machine),
        }) catch return Verdict.named(.unsupported, "streamed checkpoint headers could not be priced");
        const reserve = config.billRequest(dir, &e.machine, req.body);
        admission_mod.checkReserve(streamed_estimate.?.peak_bytes, up_ws +| config.sidecarBytes(b.object()), reserve) catch
            return Verdict.named(.unsupported, "the canvas exceeds the streamed scheduler reserve: use a smaller canvas or fewer frames");
        const peak = reserve;
        const avail_s = config.availBytes(mem.host_avail, mem.gpu_limit, mem.gpu_active);
        
        if (config.refuseStagedCanvasBill(peak, peak, avail_s, skip_bill)) {
            const gb = 1024.0 * 1024.0 * 1024.0;
            return req.refuseFmt(.unsupported, "the canvas does not fit in memory: use a smaller canvas or fewer frames", "{d}x{d} x {d} frames needs ~{d:.1} GB at the streamed memory budget but {d:.1} GB is available: use a smaller canvas or fewer frames", .{
                width, height, shape.frame_count,
                @as(f64, @floatFromInt(peak)) / gb,
                @as(f64, @floatFromInt(avail_s)) / gb,
            });
        }
        if (skip_bill and peak > 0 and avail_s > 0 and peak > avail_s) {
            const gb: f64 = 1024.0 * 1024.0 * 1024.0;
            log.warn("[minimax-h3] canvas bill skipped ({d}x{d} x {d}f billed ~{d:.1} GB, {d:.1} GB available): --skip-mem-preflight — uncatchable OOM mid-step is possible\n", .{
                width, height, shape.frame_count,
                @as(f64, @floatFromInt(peak)) / gb, @as(f64, @floatFromInt(avail_s)) / gb,
            });
        }
    } else {
        // The staged plan starts from a clean slate.
        if (plan.resident == null) _ = e.resident.release();
        if (plan.refused) |r| switch (r.what) {
            .encode => return req.refuseFmt(.too_large, "the 'init_video' encode does not fit in memory", "the 'init_video' encode needs ~{d:.1} GB (the video VAE and its 256-px tile passes) but {d:.1} GB is available", .{ @as(f64, @floatFromInt(r.need)) / (1024.0 * 1024.0 * 1024.0), @as(f64, @floatFromInt(r.avail)) / (1024.0 * 1024.0 * 1024.0) }),
            // Re-checked below, where the latent upscale's working set is priced too.
            .canvas => {},
        };
        const dit = config.ditResidentBytes(config.ditFileBytes(dir, &e.machine), two_time == null) + (if (turbo) dir.fileBytes("turbo_lora.safetensors") else 0);
        const bill = config.canvasBill(dit, activations, mem.host_avail, mem.gpu_limit, mem.gpu_active, mlx.cudaAvailable());
        // `plan` prices the resident set and the encode; the canvas gate below adds what it cannot
        // see: the latent upscale's working set, and `--skip-mem-preflight`.
        const canvas_need = bill.need +| up_ws;
        if (config.refuseStagedCanvasBill(dit, canvas_need, bill.avail, skip_bill)) {
            const gb = 1024.0 * 1024.0 * 1024.0;
            const cache = bcast_row > 0;
            return req.refuseFmt(.too_large, "the canvas does not fit in memory: use a smaller canvas or fewer frames", "{d}x{d} x {d} frames needs ~{d:.1} GB ({d:.1} GB DiT{s} + {d:.1} GB for {d} sequence rows{s}) but {d:.1} GB is available: use a smaller canvas or fewer frames{s}", .{
                width, height, shape.frame_count,
                @as(f64, @floatFromInt(canvas_need)) / gb, @as(f64, @floatFromInt(dit)) / gb, if (mlx.cudaAvailable()) " paged to RAM" else "",
                @as(f64, @floatFromInt(activations)) / gb, rows, if (cache) " with the fast recipe's attention cache" else "",
                @as(f64, @floatFromInt(bill.avail)) / gb, if (cache) ", or \"turbo\", which keeps no attention cache" else "",
            });
        }
        if (skip_bill and dit > 0 and bill.avail > 0 and canvas_need > bill.avail) {
            const gb: f64 = 1024.0 * 1024.0 * 1024.0;
            log.warn("[minimax-h3] canvas bill skipped ({d}x{d} x {d}f billed ~{d:.1} GB, {d:.1} GB available): --skip-mem-preflight — uncatchable OOM mid-step is possible\n", .{
                width, height, shape.frame_count,
                @as(f64, @floatFromInt(canvas_need)) / gb, @as(f64, @floatFromInt(bill.avail)) / gb,
            });
        }
    }
    if (init.pixels != null) log.info("[minimax-h3] init_video encode: pool lift {d:.1} GB beside one tile pass and the clip ({d:.1} GB)\n", .{ @as(f64, @floatFromInt(plan.lift)) / (1024.0 * 1024.0 * 1024.0), @as(f64, @floatFromInt(encode_held)) / (1024.0 * 1024.0 * 1024.0) });

    const paths: h3.GenPaths = .{
        .tokenizer_dir = e.model_dir,
        .text_encoder = e.path("text_encoder.safetensors") catch return job.failure(error.OutOfMemory, "out of memory"),
        .dit = e.path("transformer.safetensors") catch return job.failure(error.OutOfMemory, "out of memory"),
        .vae = e.path("video_vae.safetensors") catch return job.failure(error.OutOfMemory, "out of memory"),
        .audio_vae = if (dir.fileBytes("audio_vae.safetensors") > 0) e.path("audio_vae.safetensors") catch null else null,
        .turbo_lora = e.path("turbo_lora.safetensors") catch null,
    };
    defer for ([_]?[]const u8{ paths.text_encoder, paths.dit, paths.vae, paths.audio_vae, paths.turbo_lora }) |p| if (p) |x| gpa.free(x);

    var paths_c: [lora.MAX_LORAS][]const u8 = undefined;
    for (e.lora_paths[0..e.lora_n], 0..) |p, i| paths_c[i] = p;
    if (has_latent_prefix_path) {
        const raw = latent_prefix_path_raw.?;
        if (!std.fs.path.isAbsolute(raw)) return bad("'latent_prefix_path' must be an absolute path");
    }
    if (has_latent_suffix_path) {
        const raw = latent_suffix_path_raw.?;
        if (!std.fs.path.isAbsolute(raw)) return bad("'latent_suffix_path' must be an absolute path");
    }
    if (has_latent_init) {
        const raw = latent_init_raw.?;
        if (!std.fs.path.isAbsolute(raw)) return bad("'latent_init_path' must be an absolute path");
    }
    if (has_latent_mask) {
        const raw = latent_mask_raw.?;
        if (!std.fs.path.isAbsolute(raw)) return bad("'latent_mask_path' must be an absolute path");
    }
    if (has_latent_prefix_path) {
        const f = std.Io.Dir.openFileAbsolute(io, latent_prefix_path_raw.?, .{}) catch return bad("'latent_prefix_path' file not found or not readable");
        f.close(io);
    }
    if (has_latent_suffix_path) {
        const f = std.Io.Dir.openFileAbsolute(io, latent_suffix_path_raw.?, .{}) catch return bad("'latent_suffix_path' file not found or not readable");
        f.close(io);
    }
    if (has_latent_init) {
        const f = std.Io.Dir.openFileAbsolute(io, latent_init_raw.?, .{}) catch return bad("'latent_init_path' file not found or not readable");
        f.close(io);
    }
    if (has_latent_mask) {
        const f = std.Io.Dir.openFileAbsolute(io, latent_mask_raw.?, .{}) catch return bad("'latent_mask_path' file not found or not readable");
        f.close(io);
    }

    var prefix_v: ?mlx.mlx_array = null;
    defer if (prefix_v) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var prefix_a: ?mlx.mlx_array = null;
    defer if (prefix_a) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var suffix_v: ?mlx.mlx_array = null;
    defer if (suffix_v) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var suffix_a: ?mlx.mlx_array = null;
    defer if (suffix_a) |x| {
        _ = mlx.mlx_array_free(x);
    };
    if (has_latent_prefix_path) {
        const pathz = gpa.dupeSentinel(u8, latent_prefix_path_raw.?, 0) catch return job.failure(error.OutOfMemory, "out of memory");
        defer gpa.free(pathz);
        const loaded = h3.loadLatentSidecar(gpa, pathz, s) catch |err| return switch (err) {
            error.BadLatentSidecarPack => bad("'latent_prefix_path' sidecar must declare pack fl2va"),
            error.MissingVideoLatent => bad("'latent_prefix_path' sidecar missing video_latent"),
            error.MissingAudioLatent => bad("'latent_prefix_path' sidecar missing audio_latent"),
            else => bad("'latent_prefix_path' could not be loaded"),
        };
        prefix_v = loaded.video;
        prefix_a = loaded.audio;
    }
    if (has_latent_suffix_path) {
        const pathz = gpa.dupeSentinel(u8, latent_suffix_path_raw.?, 0) catch return job.failure(error.OutOfMemory, "out of memory");
        defer gpa.free(pathz);
        const loaded = h3.loadLatentSidecar(gpa, pathz, s) catch |err| return switch (err) {
            error.BadLatentSidecarPack => bad("'latent_suffix_path' sidecar must declare pack fl2va"),
            error.MissingVideoLatent => bad("'latent_suffix_path' sidecar missing video_latent"),
            error.MissingAudioLatent => bad("'latent_suffix_path' sidecar missing audio_latent"),
            else => bad("'latent_suffix_path' could not be loaded"),
        };
        suffix_v = loaded.video;
        suffix_a = loaded.audio;
    }

    var init_v: ?mlx.mlx_array = null;
    defer if (init_v) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var init_a: ?mlx.mlx_array = null;
    defer if (init_a) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var edit_mask_v: ?mlx.mlx_array = null;
    defer if (edit_mask_v) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var mask_hold: h3.MaskHold = .noisy;
    if (mask_hold_raw) |raw| {
        mask_hold = if (std.mem.eql(u8, raw, "clean")) .clean else .noisy;
    }
    if (has_latent_init) {
        const pathz = gpa.dupeSentinel(u8, latent_init_raw.?, 0) catch return job.failure(error.OutOfMemory, "out of memory");
        defer gpa.free(pathz);
        const loaded = h3.loadLatentSidecar(gpa, pathz, s) catch |err| return switch (err) {
            error.BadLatentSidecarPack => bad("'latent_init_path' sidecar must declare pack fl2va"),
            error.MissingVideoLatent => bad("'latent_init_path' sidecar missing video_latent"),
            error.MissingAudioLatent => bad("'latent_init_path' sidecar missing audio_latent"),
            else => bad("'latent_init_path' could not be loaded"),
        };
        init_v = loaded.video;
        init_a = loaded.audio;
        if (has_latent_upscale) {
            const wpath = (upscaler.resolvePath(gpa, e.model_dir) catch return bad(UPSCALER_MISSING)) orelse return bad(UPSCALER_MISSING);
            defer gpa.free(wpath);
            var um = upscaler.Model.load(gpa, wpath) catch return bad("latent_upscale weights could not be loaded");
            defer um.deinit();
            const iv = init_v.?;
            const vsh = mlx.getShape(iv);
            const src_h: u32 = @intCast(vsh[3]);
            const src_w: u32 = @intCast(vsh[4]);
            const dst_h = height / h3.VAE_SPATIAL;
            const dst_w = width / h3.VAE_SPATIAL;
            if (up_factor) |f| {
                const want_h = @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_h)) * f)));
                const want_w = @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_w)) * f)));
                if (want_h != dst_h or want_w != dst_w)
                    return bad("'latent_upscale.factor' does not match request width/height");
            }
            const scaled = um.forward(gpa, iv, dst_h, dst_w, up_tier, s) catch |err| return job.failure(err, "MiniMax-H3 latent upscale failed");
            _ = mlx.mlx_array_free(iv);
            init_v = scaled;
        }
        const vs = mlx.getShape(init_v.?);
        const as = mlx.getShape(init_a.?);
        if (h3.refineInitGeometryError(vs.len, @intCast(vs[1]), @intCast(vs[2]), @intCast(vs[3]), @intCast(vs[4]), @intCast(as[3]), width, height, shape.frame_count)) |msg|
            return Verdict.named(.unsupported, msg);
        if (has_latent_mask) {
            const mask_pathz = gpa.dupeSentinel(u8, latent_mask_raw.?, 0) catch return job.failure(error.OutOfMemory, "out of memory");
            defer gpa.free(mask_pathz);
            const mask_arr = h3.loadLatentMask(mask_pathz.ptr, s) catch return bad("'latent_mask_path' could not be loaded");
            defer _ = mlx.mlx_array_free(mask_arr);
            const ms = mlx.getShape(mask_arr);
            if (ms.len != 3) return bad("'latent_mask_path' mask must be [T_lat, H/32, W/32]");
            if (h3.refineMaskGeometryError(@intCast(ms[0]), @intCast(ms[1]), @intCast(ms[2]), @intCast(vs[2]), @intCast(vs[3]), @intCast(vs[4]))) |msg|
                return Verdict.named(.unsupported, msg);
            const host = h3.copyArrayF32(gpa, mask_arr, s) catch return bad("'latent_mask_path' could not be read");
            defer gpa.free(host);
            if (h3.latentMaskBinaryError(host, mask_feather)) |msg| return Verdict.named(.unsupported, msg);
            if (mask_feather > 0)
                h3.featherLatentMaskInPlace(gpa, host, @intCast(ms[0]), @intCast(ms[1]), @intCast(ms[2]), mask_feather) catch
                    return bad("'latent_mask_path' could not be read");
            const shape3 = [_]c_int{ ms[0], ms[1], ms[2] };
            edit_mask_v = mlx.mlx_array_new_data(host.ptr, &shape3, 3, .float32);
            mlx.check(mlx.mlx_array_eval(edit_mask_v.?)) catch return job.failure(error.MlxError, "MiniMax-H3 mask eval failed");
        }
    }
    inline for (.{ .{ "latent_prefix_path", prefix_v, prefix_a, latent_prefix_frames }, .{ "latent_suffix_path", suffix_v, suffix_a, latent_suffix_frames } }) |p| {
        if (p[1]) |pv| {
            const ps = mlx.getShape(pv);
            const as = mlx.getShape(p[2].?);
            if (ps.len != 5)
                return req.refuseFmt(.unsupported, "'" ++ p[0] ++ "' video_latent must be [1, 24, T, H, W]", "'" ++ p[0] ++ "' video_latent has rank {d}; expected [1, 24, T, H, W] (rank 5)", .{ps.len});
            if (as.len != 4)
                return req.refuseFmt(.unsupported, "'" ++ p[0] ++ "' audio_latent must be [1, 32, 2, Ta]", "'" ++ p[0] ++ "' audio_latent has rank {d}; expected [1, 32, 2, Ta] (rank 4)", .{as.len});
            const audio_t: u32 = @intCast(as[3]);
            const video_t: u32 = @intCast(ps[2]);
            const need_v = h3.overlapVideoLatentT(p[3]);
            const need_a = h3.overlapAudioLatentT(p[3]);
            if (!has_latent_init and (video_t < need_v or audio_t < need_a))
                return req.refuseFmt(.unsupported, "'" ++ p[0] ++ "' holds fewer latent frames than its pin needs", "'" ++ p[0] ++ "' has {d} video and {d} audio latent frames; '" ++ (if (std.mem.eql(u8, p[0], "latent_prefix_path")) "latent_prefix_frames" else "latent_suffix_frames") ++ "' of {d} needs at least {d} video and {d} audio latent frames", .{ video_t, audio_t, p[3], need_v, need_a });
            if (h3.refinePinGeometryError(p[0], @intCast(ps[3]), @intCast(ps[4]), video_t, audio_t, p[3], width, height)) |msg|
                return Verdict.named(.unsupported, msg);
        }
    }

    if (dit_streaming) {
        const rep = admission_mod.admit(streamed_estimate.?, mem.host_avail, mem.total);
        if (admission_only) {
            const body = admission_mod.formatJson(gpa, rep) catch return Verdict.refuse(.busy, "out of memory");
            gpa.free(e.result);
            e.result = body;
            if (rep.verdict != .ok) return switch (rep.verdict) {
                .busy => Verdict.named(.busy, rep.message),
                .cannot => Verdict.named(.unsupported, rep.message),
                .ok => unreachable,
            };
            return .ok;
        }
        if (rep.verdict != .ok) return switch (rep.verdict) {
            .busy => Verdict.named(.busy, rep.message),
            .cannot => Verdict.named(.unsupported, rep.message),
            .ok => unreachable,
        };
    }

    var res = h3.generate(gpa, io, paths, .{
        .geometry = e.geometry,
        .resident = if (plan.resident != null) &e.resident else null,
        .resident_bytes = plan.resident orelse 0,
        .encode_lift = plan.lift,
        .prompt = prompt,
        .width = width,
        .height = height,
        .frames = requested_frames,
        .steps = steps,
        .seed = seed,
        .speed = speed,
        .turbo = turbo,
        .pdd = e.pdd,
        .vsa = e.vsa,
        .lora_paths = paths_c[0..e.lora_n],
        .lora_scales = e.lora_scales[0..e.lora_n],
        .chain_windows = chain_windows,
        .latent_prefix_frames = latent_prefix_frames,
        .chain_prefix_video_latent = prefix_v,
        .chain_prefix_audio_latent = prefix_a,
        .latent_suffix_frames = latent_suffix_frames,
        .chain_suffix_video_latent = suffix_v,
        .chain_suffix_audio_latent = suffix_a,
        .latent_prefix_from_step = latent_prefix_from_step,
        .latent_suffix_from_step = latent_suffix_from_step,
        .latent_prefix_output = latent_prefix_output,
        .latent_suffix_output = latent_suffix_output,
        .latent_pin_noise = latent_pin_noise,
        .init_video_latent = init_v,
        .init_audio_latent = init_a,
        .edit_mask = edit_mask_v,
        .mask_hold = mask_hold,
        .refine_sigmas = refine_sigmas,
        .refine_audio = refine_audio,
        .audio_only = audio_only,
        .audio_holds = audio_holds,
        .audio_only_steps_snap_from = audio_only_steps_snap_from,
        .keyframes = kfs.buf[0..kfs.n],
        .refs = refs.items,
        .init = init.clip(),
        .dit_streaming = dit_streaming,
        .admission_only = admission_only,
        .token_reduction = token_reduction,
        .layers = layers,
    }, job.progressOf(progress), s) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        // The streamed reserve prices a documented prompt ceiling; a longer prompt is refused by name.
        error.StreamPromptTooLong => bad(h3.stream_prompt_refusal),
        // The LoRA failures are the user's to fix, each with its own remedy.
        error.LoraNoMatch => bad("a LoRA has no modules matching MiniMax-H3's DiT — wrong architecture for this adapter?"),
        error.BadLoraPath => bad("'lora_paths' must be absolute paths to .safetensors files"),
        error.TooManyLoras => bad("too many LoRA adapters (max 8, and turbo takes one of the slots)"),
        error.TurboLoraIncomplete => bad("turbo_lora.safetensors ships modules MiniMax-H3's DiT does not have — replace it with minimax_h3_turbo_4step_ema_ckpt850.safetensors from hf.co/larryvrh/MiniMax-H3-Turbo-Lora"),
        else => {
            log.warn("[minimax-h3] generate error: {}\n", .{err});
            if (lora.lokrRefusal(err)) |why| return Verdict.named(.unsupported, why);
            return job.failure(err, "MiniMax-H3 generation failed");
        },
    };
    defer res.deinit();
    if (has_latent_out) {
        const vl = res.video_latent orelse return job.failure(error.MissingVideoLatent, "MiniMax-H3 failed to write latent_out");
        const pathz = gpa.dupeSentinel(u8, latent_out_raw.?, 0) catch return job.failure(error.OutOfMemory, "out of memory");
        defer gpa.free(pathz);
        h3.saveLatentSidecar(pathz, vl, res.audio_latent, s) catch return Verdict.refuse(.failed, "MiniMax-H3 failed to write latent_out");
    }
    const members = encodeResult(&res, s) catch |err| return job.failure(err, "MiniMax-H3 generation failed");
    gpa.free(e.result);
    e.result = members;
    return .ok;
}

/// [1,3,F,H,W] in [-1,1] as RGB8 frames, and the soundtrack as PCM16 when the pack has an audio VAE.
fn encodeResult(res: *const h3.GenResult, s: mlx.mlx_stream) ![]u8 {
    const rgb = try h3.pixelsToRgb8(gpa, res, s);
    defer gpa.free(rgb);
    var pcm: ?[]u8 = null;
    defer if (pcm) |p| gpa.free(p);
    if (res.audio) |wave| pcm = try h3.audioToPcm16(gpa, wave, s);
    const audio: ?video_out.Audio = if (pcm) |p| .{ .sample_rate = @import("audio.zig").SAMPLE_RATE, .channels = 2, .pcm16 = p } else null;
    return video_out.members(gpa, res.frame_count, res.height, res.width, h3.FPS, rgb, audio);
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.result.len == 0) return Verdict.refuse(.failed, "minimax_h3: no finished job to encode");
    out.* = .of(e.result);
    return .ok;
}

fn voiceMaxStereoSamples(seconds: f64) u32 {
    const s = if (seconds <= 0.0) 0.0 else seconds;
    const capped = @min(s, 3600.0);
    return @intFromFloat(@ceil(capped * 32000.0));
}

fn mlxSliceAudioLatentT(z: mlx.mlx_array, t_keep: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    const st = [_]c_int{ 0, 0, 0, 0 };
    const en = [_]c_int{ 1, @intCast(h3_refmod.AUDIO_LATENT_C), @intCast(h3_refmod.AUDIO_STEREO), @intCast(t_keep) };
    const one = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&out, z, &st, 4, &en, 4, &one, 4, s));
    return out;
}

fn concatAudioLatentT(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const parts = [_]mlx.mlx_array{ a, b };
    const vec = mlx.mlx_vector_array_new_data(&parts, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 3, s));
    return out;
}

/// Sidecar audio must match `temporalShape(frames).audio_t` — refine and pin readers reject anything else.
fn alignAudioLatentToLayout(z: mlx.mlx_array, frames: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const want_t = h3.temporalShape(frames).audio_t;
    const cur_t: u32 = @intCast(mlx.getShape(z)[3]);
    if (cur_t > want_t) {
        errdefer _ = mlx.mlx_array_free(z);
        const out = try mlxSliceAudioLatentT(z, want_t, s);
        _ = mlx.mlx_array_free(z);
        return out;
    }
    if (cur_t < want_t) {
        errdefer _ = mlx.mlx_array_free(z);
        var pad = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(pad);
        try mlx.check(mlx.mlx_zeros(&pad, &[_]c_int{ 1, 32, 2, @intCast(want_t - cur_t) }, 4, .float32, s));
        const out = try concatAudioLatentT(z, pad, s);
        _ = mlx.mlx_array_free(pad);
        _ = mlx.mlx_array_free(z);
        return out;
    }
    return z;
}

fn silentAudioLatentForLayout(frames: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const want_t = h3.temporalShape(frames).audio_t;
    var audio = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(audio);
    try mlx.check(mlx.mlx_zeros(&audio, &[_]c_int{ 1, 32, 2, @intCast(want_t) }, 4, .float32, s));
    return audio;
}

fn encodeOnlyActivationBytes(width: u32, height: u32, frames: u32) u64 {
    const shape = h3.temporalShape(frames);
    const lat_h = height / h3.VAE_SPATIAL;
    const lat_w = width / h3.VAE_SPATIAL;
    const pixels = @as(u64, frames) * height * width * 3 * 4;
    const video_lat = @as(u64, shape.latent_t) * lat_h * lat_w * 24 * 4;
    const audio_lat = @as(u64, shape.audio_t) * 32 * 2 * 4;
    return pixels + video_lat + audio_lat;
}

fn appendJsonEscaped(allocator: std.mem.Allocator, w: *std.ArrayList(u8), raw: []const u8) !void {
    for (raw) |c| switch (c) {
        '\\' => try w.appendSlice(allocator, "\\\\"),
        '"' => try w.appendSlice(allocator, "\\\""),
        '\n' => try w.appendSlice(allocator, "\\n"),
        '\r' => try w.appendSlice(allocator, "\\r"),
        '\t' => try w.appendSlice(allocator, "\\t"),
        0...8, 11, 12, 14...31 => {
            var buf: [6]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, "\\u{d:0>4}", .{c});
            try w.appendSlice(allocator, s);
        },
        else => try w.append(allocator, c),
    };
}

fn refmodsOkJson(allocator: std.mem.Allocator, path: []const u8, kind: []const u8, latent_t: u32) ![]u8 {
    var esc: std.ArrayList(u8) = .empty;
    defer esc.deinit(allocator);
    try appendJsonEscaped(allocator, &esc, path);
    return std.fmt.allocPrint(allocator, "{{\"path\":\"{s}\",\"kind\":\"{s}\",\"latent_t\":{d}}}", .{ esc.items, kind, latent_t });
}

/// Named refusal for visual refmod extract canvas (`null` = ok). Voice extract ignores width/height.
fn refmodsCanvasError(has_voice: bool, width: u32, height: u32) ?[]const u8 {
    if (has_voice) return null;
    if (width == 0 or height == 0) return "missing 'width' or 'height'";
    if (width % 32 != 0 or height % 32 != 0) return "width and height must be multiples of 32";
    return null;
}

fn runEncodeOnly(e: *Engine, req: *const abi.Request, b: *const job.Body, width: u32, height: u32, n: u32, out: []const u8, progress: *const abi.Progress) Verdict {
    _ = progress;
    const s = e.stream;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const values = b.get("video_frames").?.array.items;
    const frames = a.alloc([]u8, n) catch return Verdict.refuse(.busy, "out of memory");
    for (values[0..n], frames) |f, *dst| {
        if (f != .string) return bad("'video_frames' must be an array of base64 PNG/JPEG strings");
        dst.* = job.imageUpload(a, f.string) catch return bad("a 'video_frames' entry is not valid base64");
    }
    const pixels = (videoFrames(frames, height, width, 1, 2, s) catch return Verdict.refuse(.busy, "out of memory")) orelse return bad("a 'video_frames' entry could not be decoded");
    defer _ = mlx.mlx_array_free(pixels);
    const path = e.path("video_vae.safetensors") catch return Verdict.refuse(.busy, "out of memory");
    defer gpa.free(path);
    var weights = model_mod.loadWeightsSingleFile(gpa, path) catch return job.failure(error.FileNotFound, "MiniMax-H3: video VAE missing");
    var weights_live = true;
    defer if (weights_live) weights.deinit();
    var enc = vae_mod.Encoder.load(gpa, &weights, s) catch return job.failure(error.OutOfMemory, "MiniMax-H3: VAE load failed");
    defer enc.deinit();
    // Same as the streamed path: materialise the encoder's copies, then drop the whole-file map. Held to
    // the function's exit it would sit under the encode's patch matrix for the whole clip.
    mlx.evalFields(enc) catch return job.failure(error.OutOfMemory, "MiniMax-H3: VAE weights could not be evaluated");
    weights.deinit();
    weights_live = false;
    const video = enc.encodeVideo(pixels, 0, gpa, s) catch return job.failure(error.OutOfMemory, "MiniMax-H3: VAE encode failed");
    defer _ = mlx.mlx_array_free(video);
    var audio: mlx.mlx_array = undefined;
    var audio_live = false;
    defer {
        if (audio_live) _ = mlx.mlx_array_free(audio);
    }
    if (b.get("audio")) |v| {
        if (v != .string) return bad("'audio' must be a base64 WAV string");
        const pcm = wav32kStereo(v.string) catch return bad("'audio' must be a PCM16/PCM24/float32 WAV");
        defer gpa.free(pcm);
        const wf = planar(pcm) catch return Verdict.refuse(.busy, "out of memory");
        defer _ = mlx.mlx_array_free(wf);
        const apath = e.path("audio_vae.safetensors") catch return Verdict.refuse(.busy, "out of memory");
        defer gpa.free(apath);
        var aw = model_mod.loadWeightsSingleFile(gpa, apath) catch return bad("this pack has no audio_vae.safetensors");
        defer aw.deinit();
        const encoded = audio_mod.encode(gpa, &aw, wf, s) catch return job.failure(error.OutOfMemory, "MiniMax-H3: audio encode failed");
        audio = alignAudioLatentToLayout(encoded, n, s) catch return Verdict.refuse(.busy, "out of memory");
        audio_live = true;
    } else {
        audio = silentAudioLatentForLayout(n, s) catch return Verdict.refuse(.busy, "out of memory");
        audio_live = true;
    }
    const path_z = gpa.dupeSentinel(u8, out, 0) catch return Verdict.refuse(.busy, "out of memory");
    defer gpa.free(path_z);
    h3.saveLatentSidecar(path_z, video, audio, s) catch return Verdict.refuse(.failed, "MiniMax-H3 failed to write latent_out");
    const latent_t = mlx.getShape(video)[2];
    log.info("[minimax-h3] encode only: {d} frames, latent_t={d}\n", .{ n, latent_t });
    var esc: std.ArrayList(u8) = .empty;
    defer esc.deinit(gpa);
    appendJsonEscaped(gpa, &esc, out) catch return Verdict.refuse(.busy, "out of memory");
    const members = std.fmt.allocPrint(gpa, "\"encode_only\":true,\"num_frames\":{d},\"latent_t\":{d},\"path\":\"{s}\"", .{ n, latent_t, esc.items }) catch return Verdict.refuse(.busy, "out of memory");
    gpa.free(e.result);
    e.result = members;
    _ = req;
    return .ok;
}

fn runRefmodsExtract(e: *Engine, req: *const abi.Request) Verdict {
    if (e.refmods_result.len != 0) {
        gpa.free(e.refmods_result);
        e.refmods_result = &.{};
    }

    var b = job.Body.parse(gpa, req.body.slice()) orelse
        return req.refuseFmt(.unsupported, "invalid JSON body", "invalid JSON body", .{});
    defer b.deinit();

    const out_path = b.str("out_path") orelse
        return req.refuseFmt(.unsupported, "missing 'out_path'", "missing 'out_path'", .{});

    const io = std.Io.Threaded.global_single_threaded.io();
    h3_refmod.validateSafetensorsOutPath(io, out_path) catch
        return req.refuseFmt(.unsupported, "'out_path' must be an absolute path to a new or writable .safetensors file in an existing directory", "'out_path' must be an absolute path to a new or writable .safetensors file in an existing directory", .{});

    const width = u32Field(&b, "width", 0);
    const height = u32Field(&b, "height", 0);
    const has_voice = fieldSet(&b, "voice_max_seconds");
    if (refmodsCanvasError(has_voice, width, height)) |msg| return Verdict.named(.unsupported, msg);

    const s = e.stream;
    const stills = fieldSet(&b, "ref_images");
    const one_video = fieldSet(&b, "ref_videos");
    const audio_list = fieldSet(&b, "ref_audios");

    if (has_voice) {
        if (stills or one_video) return req.refuseFmt(.unsupported, "'voice_max_seconds' uses standalone voice: send 'ref_audios' only, not stills or video", "'voice_max_seconds' uses standalone voice: send 'ref_audios' only, not stills or video", .{});
        if (!audio_list) return req.refuseFmt(.unsupported, "missing 'ref_audios' for voice extract", "missing 'ref_audios' for voice extract", .{});
        const vm = b.float("voice_max_seconds") orelse
            return req.refuseFmt(.unsupported, "'voice_max_seconds' must be a positive number", "'voice_max_seconds' must be a positive number", .{});
        if (vm <= 0.0)
            return req.refuseFmt(.unsupported, "'voice_max_seconds' must be positive", "'voice_max_seconds' must be positive", .{});

        var audios: std.ArrayList([]f32) = .empty;
        defer {
            for (audios.items) |x| gpa.free(x);
            audios.deinit(gpa);
        }
        const rau = b.get("ref_audios") orelse return req.refuseFmt(.unsupported, "missing 'ref_audios' for voice extract", "missing 'ref_audios' for voice extract", .{});
        if (rau != .array) return req.refuseFmt(.unsupported, "'ref_audios' must be an array of base64 WAV strings", "'ref_audios' must be an array of base64 WAV strings", .{});
        for (rau.array.items, 0..) |item, i| {
            if (item != .string) return req.refuseFmt(.unsupported, "'ref_audios' must be an array of base64 WAV strings", "'ref_audios'[{d}] must be a base64 WAV string", .{i});
            const pcm = wav32kStereo(item.string) catch return req.refuseFmt(.unsupported, "a 'ref_audios' entry could not be decoded", "'ref_audios'[{d}] must be a PCM16/PCM24/float32 WAV", .{i});
            audios.append(gpa, pcm) catch return Verdict.refuse(.busy, "out of memory");
        }
        if (audios.items.len != 1)
            return req.refuseFmt(.unsupported, "voice extract expects exactly one 'ref_audios' entry", "voice extract expects exactly one 'ref_audios' entry", .{});

        const apack = e.path("audio_vae.safetensors") catch return Verdict.refuse(.busy, "out of memory");
        defer gpa.free(apack);
        var aw = model_mod.loadWeightsSingleFile(gpa, apack) catch return req.refuseFmt(.unsupported, "this pack has no audio_vae.safetensors", "this pack has no audio_vae.safetensors", .{});
        defer aw.deinit();

        const wf = planar(audios.items[0]) catch return Verdict.refuse(.busy, "out of memory");
        defer _ = mlx.mlx_array_free(wf);

        var z = audio_mod.encode(gpa, &aw, wf, s) catch return job.failure(error.OutOfMemory, "MiniMax-H3 refmods: audio encode failed");
        const max_samples = voiceMaxStereoSamples(vm);
        const wf_shp = mlx.getShape(wf);
        const cur_len: u32 = @intCast(wf_shp[1]);
        const want_frames = audio_mod.latentFrames(@min(max_samples, cur_len));
        const z_shp = mlx.getShape(z);
        const cur_t: u32 = @intCast(z_shp[3]);
        if (want_frames < cur_t) {
            const z2 = mlxSliceAudioLatentT(z, want_frames, s) catch {
                _ = mlx.mlx_array_free(z);
                return job.failure(error.OutOfMemory, "MiniMax-H3 refmods: audio latent trim failed");
            };
            _ = mlx.mlx_array_free(z);
            z = z2;
        }

        const meta = h3_refmod.metaFromAudioLatent(z) catch {
            _ = mlx.mlx_array_free(z);
            return Verdict.refuse(.failed, "bad audio latent shape");
        };
        h3_refmod.save(gpa, out_path, meta, z) catch |err| {
            _ = mlx.mlx_array_free(z);
            return switch (err) {
                error.OutOfMemory => Verdict.refuse(.busy, "out of memory"),
                else => Verdict.named(.failed, @errorName(err)),
            };
        };
        _ = mlx.mlx_array_free(z);

        e.refmods_result = refmodsOkJson(gpa, out_path, "audio", meta.latent_t) catch return Verdict.refuse(.busy, "out of memory");
        return .ok;
    }

    if (stills == one_video)
        return req.refuseFmt(.unsupported, "send either 'ref_images' OR 'ref_videos' (stills XOR one video reference)", "send either 'ref_images' OR 'ref_videos' (stills XOR one video reference), not both nor neither", .{});
    if (audio_list)
        return req.refuseFmt(.unsupported, "standalone 'ref_audios' requires 'voice_max_seconds' (voice extract)", "standalone 'ref_audios' requires 'voice_max_seconds' (voice extract)", .{});

    const gen_frames = h3.temporalShape(124).frame_count;
    var refs: std.ArrayList(h3.RefMedia) = .empty;
    defer {
        for (refs.items) |*m| m.deinit();
        refs.deinit(gpa);
    }
    if (references(req, &b, width, height, gen_frames, s, &refs, h3.RefLimits.refmods_visual, 0) catch |err| return job.failure(err, "MiniMax-H3 refmods: reference decode failed")) |v| return v;
    if (refs.items.len == 0)
        return req.refuseFmt(.unsupported, "attach reference images or one reference video", "attach 'ref_images' or one 'ref_videos' entry", .{});

    const vae_path = e.path("video_vae.safetensors") catch return Verdict.refuse(.busy, "out of memory");
    defer gpa.free(vae_path);
    var vw = model_mod.loadWeightsSingleFile(gpa, vae_path) catch return job.failure(error.FileNotFound, "MiniMax-H3 refmods: video VAE missing");
    var vw_live = true;
    defer if (vw_live) vw.deinit();
    var enc = vae_mod.Encoder.load(gpa, &vw, s) catch return job.failure(error.OutOfMemory, "MiniMax-H3 refmods: VAE load failed");
    defer enc.deinit();
    // Materialise the copies, then drop the whole-file map before the clip's patch matrix is built.
    mlx.evalFields(enc) catch return job.failure(error.OutOfMemory, "MiniMax-H3 refmods: VAE weights could not be evaluated");
    vw.deinit();
    vw_live = false;

    var lat_parts: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (lat_parts.items) |x| _ = mlx.mlx_array_free(x);
        lat_parts.deinit(gpa);
    }

    if (stills) {
        for (refs.items) |m| {
            if (m.ref.kind != .image) continue;
            const px = m.pixels orelse return req.refuseFmt(.unsupported, "internal: missing reference pixels", "internal: missing reference pixels", .{});
            const z = enc.encodeImage(px, 0, gpa, s) catch {
                return job.failure(error.OutOfMemory, "MiniMax-H3 refmods: VAE encode failed");
            };
            _ = mlx.mlx_array_eval(z);
            lat_parts.append(gpa, z) catch {
                _ = mlx.mlx_array_free(z);
                return Verdict.refuse(.busy, "out of memory");
            };
        }
        if (lat_parts.items.len == 0)
            return req.refuseFmt(.unsupported, "'ref_images' must contain at least one valid image", "'ref_images' must contain at least one valid image", .{});
    } else {
        if (refs.items.len != 1 or refs.items[0].ref.kind != .video)
            return req.refuseFmt(.unsupported, "'ref_videos' must contain exactly one reference video", "'ref_videos' must contain exactly one reference video", .{});
        const px = refs.items[0].pixels orelse return req.refuseFmt(.unsupported, "internal: missing reference pixels", "internal: missing reference pixels", .{});
        const z = enc.encodeVideo(px, 0, gpa, s) catch {
            return job.failure(error.OutOfMemory, "MiniMax-H3 refmods: VAE encode failed");
        };
        _ = mlx.mlx_array_eval(z);
        lat_parts.append(gpa, z) catch {
            _ = mlx.mlx_array_free(z);
            return Verdict.refuse(.busy, "out of memory");
        };
    }

    const latent: mlx.mlx_array = if (lat_parts.items.len == 1)
        lat_parts.pop().?
    else
        h3_refmod.stackLatentsAlongT(gpa, lat_parts.items, s) catch {
            return job.failure(error.OutOfMemory, "MiniMax-H3 refmods: latent stack failed");
        };
    errdefer _ = mlx.mlx_array_free(latent);
    for (lat_parts.items) |x| _ = mlx.mlx_array_free(x);
    lat_parts.clearRetainingCapacity();

    var meta = h3_refmod.metaFromLatentShape(width, height, latent) catch {
        _ = mlx.mlx_array_free(latent);
        return Verdict.refuse(.failed, "bad visual latent shape");
    };
    if (stills and refs.items.len > 1) meta.source_frames = @intCast(refs.items.len);

    h3_refmod.save(gpa, out_path, meta, latent) catch |err| {
        _ = mlx.mlx_array_free(latent);
        return switch (err) {
            error.OutOfMemory => Verdict.refuse(.busy, "out of memory"),
            else => Verdict.named(.failed, @errorName(err)),
        };
    };
    _ = mlx.mlx_array_free(latent);

    const kind_str: []const u8 = if (meta.kind == .video) "video" else "image";
    e.refmods_result = refmodsOkJson(gpa, out_path, kind_str, meta.latent_t) catch return Verdict.refuse(.busy, "out of memory");
    return .ok;
}

/// `POST /v1/video/refmods` — VAE-encode references to a RefMod `.safetensors` (host inference thread). On success,
/// `refmodsResultTake` returns the JSON body; on refusal, `req.message` may hold the composed text.
pub fn refmodsExtract(ep: *anyopaque, req: *const abi.Request) abi.Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    return runRefmodsExtract(e, req);
}

/// Moves the last success JSON out of `e` (caller frees with `std.heap.c_allocator`).
pub fn refmodsResultTake(ep: *anyopaque) []u8 {
    const e: *Engine = @ptrCast(@alignCast(ep));
    const r = e.refmods_result;
    e.refmods_result = &.{};
    return r;
}

/// The tiny DiT the conformance packs share: 64 wide (two 32-wide heads, one block + one refiner), `out_heads`
/// stacked video output heads, and the audio stream unless `audio` is false.
pub fn fixtureDit(a: std.mem.Allocator, audio: bool, out_heads: u64) !sdk.tensors.Tensors {
    const H = 64;
    const heads = 2;
    const hd = 32;
    const ffn = 64;
    const ted = 32; // time_embed_dim
    var dit = sdk.tensors.Tensors.init(a, 101);
    try dit.rand("video_patch_proj.weight", .{}, &.{ H, 96 }, .F32, 0.1);
    try dit.rand("video_patch_proj.bias", .{}, &.{H}, .F32, 0.1);
    if (audio) {
        try dit.rand("audio_patch_proj.weight", .{}, &.{ H, 32 }, .F32, 0.1);
        try dit.rand("audio_patch_proj.bias", .{}, &.{H}, .F32, 0.1);
    }
    try dit.rand("condition_proj.weight", .{}, &.{ H, H }, .BF16, 0.1);
    try dit.rand("condition_proj.bias", .{}, &.{H}, .BF16, 0.1);
    try dit.rand("time_embedder.proj_in.weight", .{}, &.{ H, 32 }, .F32, 0.1);
    try dit.rand("time_embedder.proj_in.bias", .{}, &.{H}, .F32, 0.1);
    try dit.rand("time_embedder.proj_out.weight", .{}, &.{ ted, H }, .F32, 0.1);
    try dit.rand("time_embedder.proj_out.bias", .{}, &.{ted}, .F32, 0.1);
    try dit.values("rope.inv_freq", .{}, &.{4}, .F32, &.{ 1.0, 0.3, 0.1, 0.03 });
    inline for (.{ "blocks.0", "token_refiner.blocks.0" }) |p| {
        try dit.rand(p ++ ".attn.qkv_proj.weight", .{}, &.{ 3 * heads * hd, H }, .BF16, 0.1);
        try dit.rand(p ++ ".attn.out_proj.weight", .{}, &.{ H, heads * hd }, .BF16, 0.1);
        try dit.fill(p ++ ".attn.q_norm.weight", .{}, &.{hd}, .BF16, 1);
        try dit.fill(p ++ ".attn.k_norm.weight", .{}, &.{hd}, .BF16, 1);
        try dit.rand(p ++ ".mlp.fc1.weight", .{}, &.{ 2 * ffn, H }, .BF16, 0.1);
        try dit.rand(p ++ ".mlp.fc2.weight", .{}, &.{ H, ffn }, .BF16, 0.1);
        try dit.fill(p ++ ".norm1.weight", .{}, &.{H}, .BF16, 1);
        try dit.fill(p ++ ".norm2.weight", .{}, &.{H}, .BF16, 1);
    }
    try dit.rand("blocks.0.adaln_proj.linear.weight", .{}, &.{ 18 * H, ted }, .BF16, 0.05);
    try dit.rand("blocks.0.adaln_proj.linear.bias", .{}, &.{18 * H}, .BF16, 0.05);
    try dit.fill("token_refiner.final_norm.weight", .{}, &.{H}, .BF16, 1);
    try dit.rand("final_layer.adaln_proj.linear.weight", .{}, &.{ 2 * H, ted }, .BF16, 0.05);
    try dit.rand("final_layer.adaln_proj.linear.bias", .{}, &.{2 * H}, .BF16, 0.05);
    try dit.fill("final_layer.norm.weight", .{}, &.{H}, .BF16, 1);
    try dit.rand("final_layer.video_out.weight", .{}, &.{ 96 * out_heads, H }, .F32, 0.1);
    try dit.rand("final_layer.video_out.bias", .{}, &.{96 * out_heads}, .F32, 0.1);
    if (audio) {
        try dit.rand("final_layer.audio_out.weight", .{}, &.{ 32, H }, .F32, 0.1);
        try dit.rand("final_layer.audio_out.bias", .{}, &.{32}, .F32, 0.1);
    }
    return dit;
}

/// The tiny text encoder the conformance packs share: one Qwen3 layer at 64 over a byte tokenizer.
pub fn fixtureTextEncoder(a: std.mem.Allocator) !sdk.tensors.Tensors {
    const H = 64;
    const hd = 32;
    const vocab = 260;
    var te = sdk.tensors.Tensors.init(a, 102);
    try te.rand("model.embed_tokens.weight", .{}, &.{ vocab, H }, .BF16, 0.5);
    const tp = "model.layers.0.";
    try te.fill(tp ++ "input_layernorm.weight", .{}, &.{H}, .BF16, 1);
    try te.fill(tp ++ "post_attention_layernorm.weight", .{}, &.{H}, .BF16, 1);
    inline for (.{ .{ "self_attn.q_proj", 2 * hd, H }, .{ "self_attn.k_proj", hd, H }, .{ "self_attn.v_proj", hd, H }, .{ "self_attn.o_proj", H, 2 * hd }, .{ "mlp.gate_proj", 128, H }, .{ "mlp.up_proj", 128, H }, .{ "mlp.down_proj", H, 128 } }) |l|
        try te.rand(tp ++ l[0] ++ ".weight", .{}, &.{ l[1], l[2] }, .BF16, 0.1);
    try te.fill(tp ++ "self_attn.q_norm.weight", .{}, &.{hd}, .BF16, 1);
    try te.fill(tp ++ "self_attn.k_norm.weight", .{}, &.{hd}, .BF16, 1);
    return te;
}

/// A tiny random H3: a one-layer DiT at 64 (two 32-wide heads, one refiner block), a one-layer text encoder at 64
/// over a byte tokenizer, a one-block video VAE decoder at 32 and no audio VAE (the clip comes back silent).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var dit = try fixtureDit(a, true, 1);
    var te = try fixtureTextEncoder(a);
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes =
            \\{"model_type":"minimax_h3","partition":"fl2va","tasks":["t2va","fl2va"],
            \\ "transformer":{"hidden_size":64,"num_layers":1,"token_refiner_num_layers":1,"num_attention_heads":2,
            \\  "attention_head_dim":32,"ffn_hidden_size":64,"text_dim":64,"timestep_input_dim":32,
            \\  "time_embed_hidden_size":64,"time_embed_dim":32,"rope_inv_freq_len":4},
            \\ "text_encoder":{"hidden":64,"layers":1,"heads":2,"kv_heads":1,"head_dim":32,"intermediate":128},
            \\ "video_vae":{"layers":1,"heads":2,"head_dim":16}}
            },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{}) },
            .{ .name = "transformer.safetensors", .bytes = try dit.bytes() },
            .{ .name = "text_encoder.safetensors", .bytes = try te.bytes() },
            .{ .name = "video_vae.safetensors", .bytes = try fixtureVae(a, false) },
        }),
        .body = "{\"prompt\":\"a red ball rolls\",\"width\":64,\"height\":64,\"num_frames\":5,\"steps\":2,\"seed\":3,\"fast\":false}",
    };
}

/// The fixture's video VAE: a one-block decoder at 32 and, with `encoder`, the checkpoint's own encoder (its widths are
/// fixed, so it is full size) appended after it, every same-shaped weight sharing one random draw.
fn fixtureVae(a: std.mem.Allocator, encoder: bool) ![]u8 {
    const vd = 32; // decoder width: 2 heads x 16
    var vae = sdk.tensors.Tensors.init(a, 103);
    try vae.rand("decoder.x_embedder.weight", .{}, &.{ vd, 24 }, .BF16, 0.2);
    try vae.rand("decoder.x_embedder.bias", .{}, &.{vd}, .BF16, 0.1);
    try vae.rand("decoder.register_tokens", .{}, &.{ 1, 4, vd }, .BF16, 0.2);
    try vae.fill("decoder.norm_out.weight", .{}, &.{vd}, .BF16, 1);
    try vae.fill("decoder.norm_out.bias", .{}, &.{vd}, .BF16, 0);
    try vae.rand("decoder.proj_out.weight", .{}, &.{ 3072, vd }, .BF16, 0.2);
    try vae.rand("decoder.proj_out.bias", .{}, &.{3072}, .BF16, 0.1);
    try vae.rand("decoder.mask_token", .{}, &.{ 1, 1, vd }, .BF16, 0.2);
    try vae.rand("post_quant_conv.weight", .{}, &.{ 24, 24, 1, 1, 1 }, .BF16, 0.2);
    try vae.rand("post_quant_conv.bias", .{}, &.{24}, .BF16, 0.1);
    try vae.fill("latents_mean", .{}, &.{24}, .BF16, 0);
    try vae.fill("latents_std", .{}, &.{24}, .BF16, 1);
    const vp = "decoder.transformer_blocks.0.";
    inline for (.{ .{ "attn.to_qkv", 3 * vd, vd }, .{ "attn.to_out", vd, vd }, .{ "ff.w1", 8 * vd, vd }, .{ "ff.w2", vd, 4 * vd } }) |l| {
        try vae.rand(vp ++ l[0] ++ ".weight", .{}, &.{ l[1], l[2] }, .BF16, 0.2);
        try vae.rand(vp ++ l[0] ++ ".bias", .{}, &.{l[1]}, .BF16, 0.1);
    }
    inline for (.{ "norm1.weight", "norm2.weight", "scale1", "scale2" }) |n| try vae.fill(vp ++ n, .{}, &.{vd}, .BF16, 1);
    if (encoder) try fixtureVaeEncoder(&vae);
    return vae.bytes();
}

fn fixtureVaeEncoder(vae: *sdk.tensors.Tensors) !void {
    const V = @import("vae.zig");
    var drawn: std.ArrayList(struct { o: u64, i: u64, k: u64, name: []const u8 }) = .empty;
    const conv = struct {
        fn f(t: *sdk.tensors.Tensors, seen: anytype, name: []const u8, o: u64, i: u64, k: u64) !void {
            for (seen.items) |d| if (d.o == o and d.i == i and d.k == k) return t.alias("{s}", .{name}, d.name);
            const kd: []const u64 = if (k == 3) &.{ o, i, 3, 3, 3 } else &.{ o, i, 1, 1, 1 };
            try t.rand("{s}", .{name}, kd, .BF16, 0.02);
            try seen.append(t.a, .{ .o = o, .i = i, .k = k, .name = name });
        }
    }.f;
    const vec = struct {
        fn f(t: *sdk.tensors.Tensors, name: []const u8, n: u64, v: f32) !void {
            try t.fill("{s}", .{name}, &.{n}, .BF16, v);
        }
    }.f;
    const a = vae.a;
    try conv(vae, &drawn, "encoder.conv_in.weight", V.ENC_CH, 3, 3);
    try vec(vae, "encoder.conv_in.bias", V.ENC_CH, 0);
    for (0..V.ENC_LEVELS) |lv| {
        for (0..V.ENC_RES_BLOCKS) |bi| {
            const in_ch: u64 = if (bi == 0) V.encBlockIn(lv) else V.encBlockMid(lv);
            const mid: u64 = V.encBlockMid(lv);
            const p = try std.fmt.allocPrint(a, "encoder.down.{d}.block.{d}.", .{ lv, bi });
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm1.weight" }), in_ch, 1);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm1.bias" }), in_ch, 0);
            try conv(vae, &drawn, try std.mem.concat(a, u8, &.{ p, "conv1.weight" }), mid, in_ch, 3);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "conv1.bias" }), mid, 0);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm2.weight" }), mid, 1);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm2.bias" }), mid, 0);
            try conv(vae, &drawn, try std.mem.concat(a, u8, &.{ p, "conv2.weight" }), mid, mid, 3);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "conv2.bias" }), mid, 0);
            if (in_ch != mid) {
                try conv(vae, &drawn, try std.mem.concat(a, u8, &.{ p, "nin_shortcut.weight" }), mid, in_ch, 1);
                try vec(vae, try std.mem.concat(a, u8, &.{ p, "nin_shortcut.bias" }), mid, 0);
            }
        }
        if (V.encHasDown(lv)) {
            const mid: u64 = V.encBlockMid(lv);
            try conv(vae, &drawn, try std.fmt.allocPrint(a, "encoder.down.{d}.downsample.conv.weight", .{lv}), mid, mid, 3);
            try vec(vae, try std.fmt.allocPrint(a, "encoder.down.{d}.downsample.conv.bias", .{lv}), mid, 0);
        }
    }
    const top: u64 = V.encBlockMid(V.ENC_LEVELS - 1);
    try vec(vae, "encoder.norm_out.weight", top, 1);
    try vec(vae, "encoder.norm_out.bias", top, 0);
    try conv(vae, &drawn, "encoder.conv_out.weight", 48, top, 3);
    try vec(vae, "encoder.conv_out.bias", 48, 0);
    try conv(vae, &drawn, "quant_conv.weight", 48, 48, 1);
    try vec(vae, "quant_conv.bias", 48, 0);
}

/// Same weights as `conformanceFixture` but advertises `ref2va` for hybrid gate tests.
pub fn hybridConformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const fx = try conformanceFixture(a);
    const files = try a.alloc(sdk.fixture.File, fx.files.len);
    for (fx.files, files) |file, *dst| {
        if (std.mem.eql(u8, file.name, "config.json")) {
            dst.* = .{
                .name = file.name,
                .bytes = try std.mem.replaceOwned(u8, a, file.bytes, "\"tasks\":[\"t2va\",\"fl2va\"]", "\"tasks\":[\"t2va\",\"fl2va\",\"ref2va\"]"),
            };
        } else {
            dst.* = file;
        }
    }
    return .{ .files = files, .body = fx.body };
}

// ── tests ──

const testing = std.testing;

test "minimax_h3 plugin: encode_only requires video_frames" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    try testing.expectEqualStrings("missing 'video_frames'", (try pack.run("{\"encode_only\":true}")).refused.why.slice());
}

test "minimax_h3 plugin: a seeded clip on the tiny pack is deterministic JSON members; bad fields are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    try testing.expect(std.mem.startsWith(u8, first, "\"frames\":5,\"height\":64,\"width\":64,\"fps\":24,\"format\":\"rgb8\",\"data\":\""));
    try testing.expectEqualStrings(first, (try pack.run(pack.fx.body)).ok);
    inline for (.{
        .{ "{}", "missing 'prompt'" },
        .{ "{\"encode_only\":true,\"video_frames\":[]}", "'latent_out' must be an absolute path" },
        .{ "{\"encode_only\":true,\"video_frames\":[],\"latent_out\":\"rel\"}", "'latent_out' must be an absolute path" },
        .{ "{\"encode_only\":true,\"video_frames\":[],\"latent_out\":\"/tmp/x\",\"width\":70}", "width and height must be multiples of 32" },
        .{ "{\"encode_only\":true,\"video_frames\":[],\"latent_out\":\"/tmp/x\"}", "'video_frames' needs at least 5 frames" },

        .{ "{\"prompt\":\"x\",\"width\":70}", "width and height must be multiples of 32" },
        .{ "{\"prompt\":\"x\",\"token_reduction\":true}", "token_reduction is refused at 256x256 (8x8 tokens)" },
        .{ "{\"prompt\":\"x\",\"width\":864,\"height\":480,\"token_reduction\":true}", "token_reduction needs a model with more than 40 blocks" },
        .{ "{\"prompt\":\"x\",\"steps\":0}", "'steps' must be in [1,100]" },
        .{ "{\"prompt\":\"x\",\"chain_windows\":7}", "chain_windows must be 1-6" },
        .{ "{\"prompt\":\"x\",\"latent_prefix_frames\":22,\"chain_windows\":1}", "latent_prefix_frames requires chain_windows > 1" },
        .{ "{\"prompt\":\"x\",\"latent_pin_noise\":0.2}", "latent_pin_noise requires latent pins" },
        .{ "{\"prompt\":\"x\",\"latent_suffix_output\":false}", "latent_suffix_output:false requires latent_suffix_frames" },
        .{ "{\"prompt\":\"x\",\"latent_prefix_from_step\":1}", "latent_prefix_from_step and latent_suffix_from_step require latent pins" },
        .{ "{\"prompt\":\"x\",\"latent_pin_noise\":1.2}", "'latent_pin_noise' must be a number in [0, 1]" },
        .{ "{\"prompt\":\"x\",\"latent_prefix_path\":\"/tmp/no_h3_sidecar.safetensors\"}", "latent_prefix_path requires latent_prefix_frames" },
        .{ "{\"prompt\":\"x\",\"latent_out\":\"latents.safetensors\"}", "'latent_out' must be an absolute path" },
        .{ "{\"prompt\":\"x\",\"refine_sigmas\":[0.9,0]}", "latent_init_path is required for refine / latent_upscale" },
        .{ "{\"prompt\":\"x\",\"latent_upscale\":{\"factor\":2}}", "latent_init_path is required for refine / latent_upscale" },
        .{ "{\"prompt\":\"x\",\"latent_init_path\":\"latents.safetensors\"}", "'latent_init_path' must be an absolute path" },
        .{ "{\"prompt\":\"x\",\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"chain_windows\":2}", "latent refine does not support chain_windows > 1" },
        .{ "{\"prompt\":\"x\",\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"refine_sigmas\":[0.5,0.9,0]}", "refine_sigmas must be strictly descending" },
        .{ "{\"prompt\":\"x\",\"latent_mask_path\":\"/tmp/m.safetensors\"}", "latent_mask_path requires latent_init_path" },
        .{ "{\"prompt\":\"x\",\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"latent_mask_path\":\"m.safetensors\"}", "'latent_mask_path' must be an absolute path" },
        .{ "{\"prompt\":\"x\",\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"latent_mask_path\":\"/tmp/m.safetensors\",\"chain_windows\":2}", "latent refine edit mask does not support chain_windows > 1" },
        .{ "{\"prompt\":\"x\",\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"latent_mask_path\":\"/tmp/m.safetensors\",\"mask_hold\":\"frozen\"}", "'mask_hold' must be \"clean\" or \"noisy\"" },
        .{ "{\"prompt\":\"x\",\"audio_only\":true}", "audio_only requires latent_init_path" },
        .{ "{\"prompt\":\"x\",\"audio_only\":true,\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"chain_windows\":2}", "audio_only does not support chain_windows > 1" },
        .{ "{\"prompt\":\"x\",\"audio_only\":true,\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"latent_prefix_frames\":5}", "audio_only does not support latent_prefix_frames or latent_suffix_frames — use audio_hold for held audio tails" },
        .{ "{\"prompt\":\"x\",\"ref_images\":[\"AAAA\"]}", "this MiniMax-H3 pack does not support references (it declares no 'ref2va' task) — load a REF2VA checkpoint" },
        .{ "{\"prompt\":\"x\",\"turbo\":true}", "this pack has no turbo_lora.safetensors — download minimax_h3_turbo_4step_ema_ckpt850.safetensors from hf.co/larryvrh/MiniMax-H3-Turbo-Lora (Apache-2.0) into the model folder as turbo_lora.safetensors" },
        .{ "{\"prompt\":\"x\",\"first_frame_image\":\"!!\"}", "keyframe image is not valid base64" },
    }) |c| try testing.expectEqualStrings(c[1], (try pack.run(c[0])).refused.why.slice());
    inline for (.{
        "prompt",         "steps",           "refine",             "refine_sigmas",      "refine_start_sigma", "refine_audio",
        "latent_prefix_frames", "latent_suffix_frames", "latent_prefix_path", "latent_suffix_path", "latent_init_path",
        "latent_upscale", "ref_images",      "ref_videos",         "ref_audios",         "ref_mod_paths",
        "first_frame_image", "last_frame_image", "turbo",           "lora_paths",         "lora_scales",        "chain_windows",
    }) |field| {
        const extra = if (std.mem.eql(u8, field, "chain_windows")) ":2" else ":2";
        const body = try std.fmt.allocPrint(arena.allocator(), "{{\"encode_only\":true,\"video_frames\":[0,0,0,0,0],\"latent_out\":\"/tmp/x\",\"{s}\"{s}}}", .{ field, extra });
        try testing.expectEqualStrings("'" ++ field ++ "' is not supported with 'encode_only'", (try pack.run(body)).refused.why.slice());
    }

}

test "minimax_h3 plugin: a streamed chain is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    // The shared estimate prices ONE window; `generateChain` keeps every earlier window's
    // evaluated pixels and audio alive while the next one runs.
    const chain = try pack.run("{\"prompt\":\"x\",\"dit_streaming\":true,\"chain_windows\":2,\"width\":64,\"height\":64,\"num_frames\":5}");
    try testing.expect(chain == .refused);
    try testing.expectEqualStrings("dit_streaming does not support chained windows (chain_windows > 1): send one window per request", chain.refused.why.slice());
}

test "minimax_h3 plugin: dit_streaming is refused with init_video" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    // The streamed reserve has no term for the encode stage the clip needs, and a reserve that
    // guessed low would let the job past admission into an uncatchable OOM.
    const both = try pack.run("{\"prompt\":\"x\",\"dit_streaming\":true,\"init_video\":{\"frames\":[\"QUJD\"]},\"width\":64,\"height\":64,\"num_frames\":5}");
    try testing.expect(both == .refused);
    try testing.expectEqualStrings("dit_streaming is not available with init_video: the streamed budget does not price a video-VAE encode stage, so send the clip unstreamed", both.refused.why.slice());
    // An explicit null is no clip: the request keeps its streamed bill.
    const nulled = try pack.run("{\"prompt\":\"x\",\"dit_streaming\":true,\"init_video\":null,\"width\":64,\"height\":64,\"num_frames\":5}");
    try testing.expect(nulled != .refused or !std.mem.startsWith(u8, nulled.refused.why.slice(), "dit_streaming is not available with init_video"));
}

test "minimax_h3 plugin: token reduction is refused on a shallow model by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    // This pack's DiT has ONE block and the request omits 'layers': the depth comes from the
    // checkpoint, never from the body.
    const shallow = try pack.run("{\"prompt\":\"x\",\"token_reduction\":true,\"width\":864,\"height\":480,\"fast\":false,\"num_frames\":5}");
    try testing.expect(shallow == .refused);
    try testing.expectEqualStrings("token_reduction needs a model with more than 40 blocks", shallow.refused.why.slice());
}

test "minimax_h3 plugin: a streamed request is refused for a text encoder outside the fused head width" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // The conformance pack's encoder is head_dim 32; the shipped pack (the only verified fused width) is 128.
    var pack = try MediaPack.open(a);
    defer pack.close();
    const narrow = try pack.run("{\"prompt\":\"x\",\"dit_streaming\":true,\"width\":64,\"height\":64,\"num_frames\":5}");
    try testing.expect(narrow == .refused);
    try testing.expectEqualStrings("dit_streaming needs the shipped text encoder's head_dim 128, the only width MLX is verified to fuse attention at: send the request unstreamed", narrow.refused.why.slice());
}

test "minimax_h3 plugin: a streamed request with the shipped fused head width passes the envelope gate" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Same weights, the encoder's head width set to 128 — config only, as nothing here loads a weight.
    const fx = try conformanceFixture(a);
    const files = try a.alloc(sdk.fixture.File, fx.files.len);
    for (fx.files, files) |file, *dst| {
        dst.* = if (std.mem.eql(u8, file.name, "config.json"))
            .{ .name = file.name, .bytes = try std.mem.replaceOwned(u8, a, file.bytes, "\"head_dim\":32", "\"head_dim\":128") }
        else
            file;
    }
    var pack = try MediaPack.openFixture(a, .{ .files = files, .body = fx.body });
    defer pack.close();
    const streamed = try pack.run("{\"prompt\":\"x\",\"dit_streaming\":true,\"width\":64,\"height\":64,\"num_frames\":5}");
    // Past the envelope gate, the fixture's unquantized blocks are what refuse it — never the head width.
    try testing.expect(streamed == .refused);
    try testing.expect(std.mem.indexOf(u8, streamed.refused.why.slice(), "head_dim 128") == null);
    try testing.expect(std.mem.indexOf(u8, streamed.refused.why.slice(), "affine-quantized") != null);
}

test "minimax_h3 plugin: short sidecar pins without refine are refused before weights load" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const v = try rampArray(&.{ 1, 24, 1, 4, 4 }, 1);
    defer _ = mlx.mlx_array_free(v);
    const a = try rampArray(&.{ 1, 32, 2, 1 }, 1);
    defer _ = mlx.mlx_array_free(a);
    try h3.saveLatentSidecar(p.a.ptr, v, a, pack.stream);
    try pack.tmp.dir.deleteFile(testing.io, "text_encoder.safetensors");
    inline for (.{ "prefix", "suffix" }) |side| {
        const body = try std.fmt.allocPrint(aa, "{{\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":39,\"latent_{s}_frames\":22,\"latent_{s}_path\":\"{s}\"}}", .{ side, side, p.a });
        const expected = "'latent_" ++ side ++ "_path' holds fewer latent frames than its pin needs";
        try testing.expectEqualStrings(expected, (try pack.run(body)).refused.why.slice());
    }
    const bad_audio = try rampArray(&.{1}, 1);
    defer _ = mlx.mlx_array_free(bad_audio);
    const bad_video = try rampArray(&.{ 1, 24 }, 1);
    defer _ = mlx.mlx_array_free(bad_video);
    try h3.saveLatentSidecar(p.b.ptr, v, bad_audio, pack.stream);
    try h3.saveLatentSidecar(p.c.ptr, bad_video, a, pack.stream);
    inline for (.{ "prefix", "suffix" }) |side| {
        inline for (.{ .{ p.b, "audio_latent", "[1, 32, 2, Ta]" }, .{ p.c, "video_latent", "[1, 24, T, H, W]" } }) |case| {
            const body = try std.fmt.allocPrint(aa, "{{\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":39,\"latent_{s}_frames\":22,\"latent_{s}_path\":\"{s}\"}}", .{ side, side, case[0] });
            const expected = "'latent_" ++ side ++ "_path' " ++ case[1] ++ " must be " ++ case[2];
            try testing.expectEqualStrings(expected, (try pack.run(body)).refused.why.slice());
        }
    }
}

test "minimax_h3 plugin: a canvas past the live memory is refused before any stage loads, naming its numbers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = 1 << 20 };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(pack.fx.body), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.startsWith(u8, buf[0..len], "64x64 x 5 frames needs ~"));
    try testing.expect(std.mem.endsWith(u8, buf[0..len], "GB is available: use a smaller canvas or fewer frames"));
}

test "minimax_h3 plugin: streaming releases the resident cache an ordinary request kept" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const e: *Engine = @ptrCast(@alignCast(pack.engine));
    const m_big: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 64 << 30 };
    var obuf: [512]u8 = undefined;
    var olen: usize = 0;
    const odir = pack.mem.packDir();
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const ordinary: abi.Request = .{
        .body = .of(pack.fx.body),
        .machine = &m_big,
        .dir = &odir,
        .message = .{ .ptr = &obuf, .cap = obuf.len, .len = &olen },
    };
    const ran = table.step(pack.engine, &ordinary, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(ran.code == .ok);
    try testing.expect(e.resident.te != null or e.resident.dit != null);
    e.resident.bytes = 99;
    const dir = pack.mem.packDir();
    const kept = residentFor(e, &dir, 1 << 20, .{ .host_avail = 64 << 30, .total = 64 << 30, .gpu_limit = 0, .gpu_active = 0 });
    if (config.residentEnabled()) {
        try testing.expect(kept != null);
        try testing.expectEqual(@as(u64, 99), e.resident.bytes);
    } else {
        try testing.expect(kept == null);
        e.resident.bytes = 99;
    }
    const m: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 64 << 30 };
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    const req: abi.Request = .{
        .body = .of("{\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":5,\"dit_streaming\":true,\"admission_only\":true}"),
        .machine = &m,
        .dir = &dir,
        .message = .{ .ptr = &buf, .cap = buf.len, .len = &len },
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    // Release runs before the header plan. This fixture's bf16 blocks are refused by name; a pack that admits still returns the pass JSON.
    try testing.expectEqual(@as(u64, 0), e.resident.bytes);
    try testing.expect(e.resident.te == null);
    try testing.expect(e.resident.dit == null);
    if (v.code == .ok) try testing.expect(std.mem.indexOf(u8, e.result, "\"passes\":{\"encode\":") != null);
    const heavy: abi.Request = .{
        .body = .of("{\"prompt\":\"x\",\"width\":64,\"height\":64,\"dit_streaming\":true,\"admission_only\":true,\"latent_upscale\":{\"factor\":2},\"latent_init_path\":\"/tmp/no_h3_init.safetensors\"}"),
        .machine = &m,
        .dir = &dir,
        .message = .{ .ptr = &buf, .cap = buf.len, .len = &len },
    };
    len = 0;
    const refused = table.step(pack.engine, &heavy, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(refused.code == .unsupported);
    try testing.expect(std.mem.indexOf(u8, refused.why.slice(), "admission_only does not load weights") != null);
}

test "minimax_h3 plugin: admission_only refuses encode and upscale before any sidecar is written" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const dir = pack.mem.packDir();
    const m: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 64 << 30 };
    const io = std.Io.Threaded.global_single_threaded.io();
    const encode_out = "/tmp/h3-admission-encode-should-not-exist.safetensors";
    const up_out = "/tmp/h3-admission-upscale-should-not-exist.safetensors";
    std.Io.Dir.deleteFileAbsolute(io, encode_out) catch {};
    std.Io.Dir.deleteFileAbsolute(io, up_out) catch {};
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const cases = [_][]const u8{
        "{\"admission_only\":true,\"dit_streaming\":true,\"encode_only\":true,\"width\":64,\"height\":64,\"latent_out\":\"/tmp/h3-admission-encode-should-not-exist.safetensors\",\"video_frames\":[\"QQ==\",\"QQ==\",\"QQ==\",\"QQ==\",\"QQ==\"]}",
        "{\"admission_only\":true,\"dit_streaming\":true,\"refine\":false,\"width\":64,\"height\":64,\"latent_init_path\":\"/tmp/no_h3_init.safetensors\",\"latent_out\":\"/tmp/h3-admission-upscale-should-not-exist.safetensors\",\"latent_upscale\":{\"factor\":2}}",
    };
    for (cases) |body| {
        len = 0;
        const req: abi.Request = .{
            .body = .of(body),
            .machine = &m,
            .dir = &dir,
            .message = .{ .ptr = &buf, .cap = buf.len, .len = &len },
        };
        const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
        try testing.expect(v.code == .unsupported);
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), "admission_only does not load weights") != null);
    }
    try testing.expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(io, encode_out, .{}));
    try testing.expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(io, up_out, .{}));
}

test "minimax_h3 plugin: the streamed reference bill mirrors the VAE encoder it prices" {
    // `stream_budget` cannot import the VAE (a `config.zig` reaches no MLX), so its three mirrors of the
    // encoder's geometry are pinned here, where both sides are in scope.
    try testing.expectEqual(vae_mod.CLIP_LENGTH, config.stream_budget.VAE_CLIP_FRAMES);
    try testing.expectEqual(vae_mod.ENC_CH, config.stream_budget.VAE_ENC_CH);
    try testing.expectEqual(@as(u64, vae_mod.TILE_SIZE) * vae_mod.TILE_SIZE, config.stream_budget.VAE_TILE_PX);
}

test "minimax_h3 plugin: a streamed render prices its references instead of refusing them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A pack that DOES serve ref2va, so nothing but the billing stands between the request and the run.
    var pack = try MediaPack.openFixture(a, try hybridConformanceFixture(a));
    defer pack.close();
    const dir = pack.mem.packDir();
    const m: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 64 << 30 };
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    // The door check is gone: a reference no longer answers differently from a bare body. This fixture's
    // text encoder is below the streamed head width, so both requests stop at the SAME later check.
    const priced = try std.fmt.allocPrint(a,
        "{{\"admission_only\":true,\"dit_streaming\":true,\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":5,\"ref_images\":[\"{s}\"]}}",
        .{tiny_ref_png_b64});
    const priced_req: abi.Request = .{
        .body = .of(priced),
        .machine = &m,
        .dir = &dir,
        .message = .{ .ptr = &buf, .cap = buf.len, .len = &len },
    };
    const v = table.step(pack.engine, &priced_req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    len = 0;
    const bare_req: abi.Request = .{
        .body = .of("{\"admission_only\":true,\"dit_streaming\":true,\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":5}"),
        .machine = &m,
        .dir = &dir,
        .message = .{ .ptr = &buf, .cap = buf.len, .len = &len },
    };
    const bare = table.step(pack.engine, &bare_req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == bare.code);
    try testing.expect(std.mem.eql(u8, v.why.slice(), bare.why.slice()));
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "dit_streaming cannot price") == null);
    // A payload whose own header cannot be read is refused by name instead of being billed as nothing.
    len = 0;
    const unreadable_req: abi.Request = .{
        .body = .of("{\"admission_only\":true,\"dit_streaming\":true,\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":5,\"ref_images\":[\"QUJD\"]}"),
        .machine = &m,
        .dir = &dir,
        .message = .{ .ptr = &buf, .cap = buf.len, .len = &len },
    };
    const unreadable = table.step(pack.engine, &unreadable_req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(unreadable.code == .unsupported);
    try testing.expect(std.mem.indexOf(u8, unreadable.why.slice(), "could not be priced") != null);
}

test "minimax_h3 plugin: a reference the server cannot use is refused by name, never dropped" {
    var buf: [256]u8 = undefined;
    var len: usize = 0;
    const m: abi.Machine = .{};
    const req: abi.Request = .{ .body = .of("{}"), .machine = &m, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const cases = [_]struct { body: []const u8, needle: []const u8 }{
        .{ .body = "{\"ref_images\":[\"QUJD\",\"!!!!\"]}", .needle = "'ref_images'[1]" },
        .{ .body = "{\"ref_videos\":[{\"frames\":[\"QUJD\",\"QUJD\",\"!!!!\"]}]}", .needle = "frames[2]" },
        .{ .body = "{\"ref_audios\":[\"!!!!\"]}", .needle = "'ref_audios'[0]" },
        .{ .body = "{\"ref_videos\":[{\"frames\":[\"QUJD\"],\"audio\":\"QUJD\"}]}", .needle = "'ref_videos'[0].audio" },
        .{ .body = "{\"ref_videos\":[{\"frames\":[\"QUJD\",1]}]}", .needle = "'ref_videos'[0].frames" },
        .{ .body = "{\"ref_images\":[\"QUJD\"],\"ref_image_size\":\"huge\"}", .needle = "ref_image_size" },
        .{ .body = "{\"ref_images\":[\"QUJDRA==\"]}", .needle = "could not decode 'ref_images'[0]" },
    };
    for (cases) |c| {
        var b = job.Body.parse(testing.allocator, c.body).?;
        defer b.deinit();
        var out: std.ArrayList(h3.RefMedia) = .empty;
        defer {
            for (out.items) |*r| r.deinit();
            out.deinit(gpa);
        }
        len = 0;
        const v = (try references(&req, &b, 864, 480, 124, s, &out, h3.RefLimits.generation, 0)) orelse return error.ExpectedRejection;
        const msg = if (len > 0) buf[0..len] else v.why.slice();
        testing.expect(std.mem.indexOf(u8, msg, c.needle) != null) catch |e| {
            std.debug.print("{s}: {s}\n", .{ c.body, msg });
            return e;
        };
    }
    // No reference fields at all is not a rejection: the feature is simply off.
    var none_b = job.Body.parse(testing.allocator, "{\"prompt\":\"x\"}").?;
    defer none_b.deinit();
    var none: std.ArrayList(h3.RefMedia) = .empty;
    defer none.deinit(gpa);
    try testing.expect((try references(&req, &none_b, 864, 480, 124, s, &none, h3.RefLimits.generation, 0)) == null);
    try testing.expectEqual(@as(usize, 0), none.items.len);
}

test "minimax_h3 plugin: reference audio arrives as 32 kHz stereo in the encoder's planar shape" {
    // The audio VAE is mono and takes the stereo channels on the batch axis, so interleaved -> [2, L] is a
    // de-interleave, not a reshape (a reshape runs and encodes a channel-swapped chirp).
    const inter = [_]f32{ 0.0, 0.5, 0.1, 0.6, 0.2, 0.7 };
    const arr = try planar(&inter);
    defer _ = mlx.mlx_array_free(arr);
    try testing.expectEqualSlices(c_int, &.{ 2, 3 }, mlx.getShape(arr));
    try mlx.check(mlx.mlx_array_eval(arr));
    const d = mlx.mlx_array_data_float32(arr).?;
    for ([_]f32{ 0.0, 0.1, 0.2, 0.5, 0.6, 0.7 }, 0..) |v, i| try testing.expectApproxEqAbs(v, d[i], 1e-6);
    // A 16 kHz mono clip comes back at the VAE's 32 kHz in stereo: the latent-frame count is computed from the
    // rate, so a clip left at its own rate halves the reference's length.
    var mono: [1600]f32 = undefined;
    for (&mono, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 100)) / 100.0;
    const wav_bytes = try wav.encodePcm16(testing.allocator, &mono, 16000, 1);
    defer testing.allocator.free(wav_bytes);
    const b64 = try testing.allocator.alloc(u8, std.base64.standard.Encoder.calcSize(wav_bytes.len));
    defer testing.allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, wav_bytes);
    const pcm = try wav32kStereo(b64);
    defer gpa.free(pcm);
    try testing.expectEqual(@as(usize, 3200 * 2), pcm.len);
    // Duplicated, not summed: both channels carry the mono signal.
    try testing.expectApproxEqAbs(pcm[0], pcm[1], 1e-6);
    try testing.expectApproxEqAbs(pcm[200], pcm[201], 1e-6);
}


/// `n` base64 PNG frames at `w`x`h`, each a different gradient, as a JSON array.
fn testFrames(a: std.mem.Allocator, n: usize, w: u32, h: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '[');
    const rgb = try a.alloc(u8, @as(usize, w) * h * 3);
    for (0..n) |f| {
        for (0..h) |y| for (0..w) |x| {
            const p = (y * w + x) * 3;
            rgb[p] = @intCast((x * 4 + f * 40) % 256);
            rgb[p + 1] = @intCast((y * 4) % 256);
            rgb[p + 2] = @intCast((x + y + f * 17) % 256);
        };
        const png = try @import("../../sdk/media/png.zig").encodeRgb(a, rgb, w, h);
        const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(png.len));
        _ = std.base64.standard.Encoder.encode(b64, png);
        try out.print(a, "{s}\"{s}\"", .{ if (f == 0) "" else ",", b64 });
    }
    try out.append(a, ']');
    return out.items;
}

fn testWav(a: std.mem.Allocator, samples: usize) ![]u8 {
    const pcm = try a.alloc(f32, samples * 2);
    for (pcm, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.01) * 0.3;
    const bytes = try wav.encodePcm16(a, pcm, 32000, 2);
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(bytes.len));
    _ = std.base64.standard.Encoder.encode(b64, bytes);
    return b64;
}

test "minimax_h3 plugin: init_video and init_step are refused by name unless the clip matches the run" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const m: abi.Machine = .{};
    const req: abi.Request = .{ .body = .of("{}"), .machine = &m, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const five = try testFrames(a, 5, 64, 64);
    const four = try testFrames(a, 4, 64, 64);
    const narrow = try testFrames(a, 5, 32, 64);
    const audio_t = h3.temporalShape(5).audio_t;
    const want_samples = audio_t * @import("audio.zig").HOP_LENGTH;
    const base: InitNeeds = .{ .width = 64, .height = 64, .frame_count = 5, .requested_frames = 5, .audio_t = audio_t, .steps = 2, .pdd = false, .chain_windows = 1, .audio_vae = true };
    var pdd = base;
    pdd.pdd = true;
    var chained = base;
    chained.chain_windows = 2;
    var one_step = base;
    one_step.steps = 1;
    var silent_pack = base;
    silent_pack.audio_vae = false;
    const cases = [_]struct { body: []const u8, need: InitNeeds, needle: []const u8 }{
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "'init_video' needs 'init_step'" },
        .{ .body = "{\"init_step\":1}", .need = base, .needle = "'init_step' needs 'init_video'" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = pdd, .needle = "PDD student" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = chained, .needle = "chained windows" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = one_step, .needle = "at least 2 steps; this run has 1" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":0,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "must be in [1, 1] for this 2-step run; got 0" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":2,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "got 2" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":\"1\",\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "'init_step' must be an integer" },
        .{ .body = "{\"init_step\":1,\"init_video\":[\"QUJD\"]}", .need = base, .needle = "'init_video' must be an object" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{four}), .need = base, .needle = "has 4 frames; this request needs exactly 5" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{narrow}), .need = base, .needle = "'init_video'.frames[0] is 32x64; every frame must be exactly 64x64" },
        .{ .body = "{\"init_step\":1,\"init_video\":{\"frames\":[\"QUJD\",\"!!!!\",\"QUJD\",\"QUJD\",\"QUJD\"]}}", .need = base, .needle = "could not decode 'init_video'.frames[0]" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"{s}\"}}}}", .{ five, try testWav(a, want_samples) }), .need = silent_pack, .needle = "needs the pack's audio VAE" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"QUJD\"}}}}", .{five}), .need = base, .needle = "'init_video'.audio must be a PCM16" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"{s}\"}}}}", .{ five, try testWav(a, want_samples / 2) }), .need = base, .needle = "this clip's soundtrack is" },
        // A bad soundtrack is refused before a bad frame is decoded.
        .{ .body = "{\"init_step\":1,\"init_video\":{\"frames\":[\"QUJD\",\"!!!!\",\"QUJD\",\"QUJD\",\"QUJD\"],\"audio\":\"QUJD\"}}", .need = base, .needle = "'init_video'.audio must be a PCM16" },
    };
    for (cases) |c| {
        var b = job.Body.parse(testing.allocator, c.body).?;
        defer b.deinit();
        var out: InitMedia = .{};
        defer out.deinit();
        len = 0;
        const v = (try initClip(&req, &b, c.need, s, &out)) orelse {
            std.debug.print("accepted: {s}\n", .{c.needle});
            return error.ExpectedRejection;
        };
        const msg = if (len > 0) buf[0..len] else v.why.slice();
        testing.expect(std.mem.indexOf(u8, msg, c.needle) != null) catch |e| {
            std.debug.print("want '{s}', got '{s}'\n", .{ c.needle, msg });
            return e;
        };
    }
    // Neither field: the feature is off.
    {
        var b = job.Body.parse(testing.allocator, "{\"prompt\":\"x\"}").?;
        defer b.deinit();
        var out: InitMedia = .{};
        defer out.deinit();
        try testing.expect((try initClip(&req, &b, base, s, &out)) == null);
        try testing.expect(out.clip() == null);
    }
    // A matching clip, its soundtrack 10 samples long: decoded at the canvas, the track fitted to the clip's length.
    {
        const body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"{s}\"}}}}", .{ five, try testWav(a, want_samples + 10) });
        var b = job.Body.parse(testing.allocator, body).?;
        defer b.deinit();
        var out: InitMedia = .{};
        defer out.deinit();
        try testing.expect((try initClip(&req, &b, base, s, &out)) == null);
        const clip = out.clip().?;
        try testing.expectEqual(@as(u32, 1), clip.step);
        try testing.expectEqualSlices(c_int, &.{ 1, 3, 5, 64, 64 }, mlx.getShape(clip.pixels));
        try testing.expectEqualSlices(c_int, &.{ 2, @intCast(want_samples) }, mlx.getShape(clip.waveform.?));
        try testing.expect(clip.soundtrackSource() == .sent);
    }
    // No soundtrack: silence of the clip's length on a pack with an audio VAE, none on a pack without one.
    {
        const body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five});
        for ([_]InitNeeds{ base, silent_pack }) |need| {
            var b = job.Body.parse(testing.allocator, body).?;
            defer b.deinit();
            var out: InitMedia = .{};
            defer out.deinit();
            try testing.expect((try initClip(&req, &b, need, s, &out)) == null);
            const clip = out.clip().?;
            if (!need.audio_vae) {
                try testing.expect(clip.waveform == null);
                try testing.expect(clip.soundtrackSource() == .none);
                continue;
            }
            try testing.expect(clip.soundtrackSource() == .silence);
            const track = clip.waveform orelse return error.NoSilence;
            try testing.expectEqualSlices(c_int, &.{ 2, @intCast(want_samples) }, mlx.getShape(track));
            try mlx.check(mlx.mlx_array_eval(track));
            const data = mlx.mlx_array_data_float32(track).?[0 .. 2 * want_samples];
            for (data) |x| try testing.expectEqual(@as(f32, 0), x);
        }
    }
}

test "minimax_h3 plugin: init_step without init_video is refused through the step" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    try testing.expect(std.mem.startsWith(u8, (try pack.run("{\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":5,\"steps\":2,\"init_step\":1}")).refused.why.slice(), "'init_step' needs 'init_video'"));
}

test "minimax_h3 plugin: a soundtrack within one latent frame is fitted to the clip, a longer miss is not" {
    const pcm = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }; // 3 stereo frames
    const longer = (try fitSoundtrack(&pcm, 5)).?;
    defer gpa.free(longer);
    try testing.expectEqualSlices(f32, &.{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0, 0, 0, 0 }, longer);
    const shorter = (try fitSoundtrack(&pcm, 2)).?;
    defer gpa.free(shorter);
    try testing.expectEqualSlices(f32, &.{ 0.1, 0.2, 0.3, 0.4 }, shorter);
    try testing.expect((try fitSoundtrack(&pcm, 3 + @import("audio.zig").HOP_LENGTH + 1)) == null);
}

/// The conformance pack with the video VAE's encoder: what an `init_video` run needs.
const EncoderPackRoot = struct {
    pub const plugin = config.plugin;
    pub const table = @import("plugin.zig").table;
    pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
        var fx = try @import("plugin.zig").conformanceFixture(a);
        const files = try a.dupe(sdk.fixture.File, fx.files);
        for (files) |*f| if (std.mem.eql(u8, f.name, "video_vae.safetensors")) {
            f.bytes = try fixtureVae(a, true);
        };
        fx.files = files;
        return fx;
    }
};

test "minimax_h3 plugin: an init_video encode that cannot fit even unlifted is refused by name before any stage loads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(EncoderPackRoot).open(a);
    defer pack.close();
    const body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{try testFrames(a, 5, 32, 32)});
    // 4 GB free holds the tiny DiT stage but not one 256-px tile pass.
    const m: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 4 << 30 };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(body), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.startsWith(u8, buf[0..len], "the 'init_video' encode needs ~"));
    try testing.expect(std.mem.endsWith(u8, buf[0..len], "4.0 GB is available"));
}

test "minimax_h3 plugin: an init_video run starts from the clip at init_step; a run without one is unchanged" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var plain = try MediaPack.open(a);
    defer plain.close();
    const no_init = try a.dupe(u8, (try plain.run(plain.fx.body)).ok);

    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(EncoderPackRoot).open(a);
    defer pack.close();
    // The encoder's weights change nothing for a run that does not ask for it.
    try testing.expectEqualStrings(no_init, (try pack.run(pack.fx.body)).ok);

    // 32x32: the encoder is the checkpoint's full width, and its CPU convs at 64x64 cost gigabytes.
    const plain_32 = "{\"prompt\":\"a red ball rolls\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"seed\":3,\"fast\":false";
    const no_init_32 = try a.dupe(u8, (try pack.run(plain_32 ++ "}")).ok);
    const body = try std.fmt.allocPrint(a, "{s},\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{ plain_32, try testFrames(a, 5, 32, 32) });
    const first = switch (try pack.run(body)) {
        .ok => |o| try a.dupe(u8, o),
        .refused => |v| {
            std.debug.print("init run refused: {s}\n", .{v.why.slice()});
            return error.InitRunRefused;
        },
    };
    try testing.expect(std.mem.startsWith(u8, first, "\"frames\":5,\"height\":32,\"width\":32,\"fps\":24,\"format\":\"rgb8\",\"data\":\""));
    try testing.expectEqual(no_init_32.len, first.len);
    try testing.expect(!std.mem.eql(u8, no_init_32, first));
    try testing.expectEqualStrings(first, (try pack.run(body)).ok);
}


test "minimax_h3 plugin: refmods canvas gate skips width/height on voice extract" {
    try testing.expect(refmodsCanvasError(true, 0, 0) == null);
    try testing.expectEqualStrings("missing 'width' or 'height'", refmodsCanvasError(false, 0, 0).?);
    try testing.expectEqualStrings("width and height must be multiples of 32", refmodsCanvasError(false, 70, 64).?);
    try testing.expect(refmodsCanvasError(false, 256, 256) == null);
}

/// The tiny pack's config and tokenizer plus a 32-wide LatentResizer2D (one in and one out block) and no DiT, text
/// encoder or VAE files: an upscale-only job that reached any of them fails.
fn upscaleOnlyFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const C = 32;
    var w = sdk.tensors.Tensors.init(a, 104);
    try w.rand("resizer.conv_in.weight", .{}, &.{ C, 24, 3, 3 }, .F32, 0.05);
    try w.rand("resizer.conv_in.bias", .{}, &.{C}, .F32, 0.05);
    try w.rand("resizer.embed.linear.0.weight", .{}, &.{ C, 96 }, .F32, 0.05);
    try w.rand("resizer.embed.linear.2.weight", .{}, &.{ C, C }, .F32, 0.05);
    inline for (.{ "resizer.in_blocks.0", "resizer.out_blocks.0" }) |p| {
        inline for (.{ ".in_layers.0", ".out_norm" }) |n| {
            try w.fill(p ++ n ++ ".weight", .{}, &.{C}, .F32, 1);
            try w.fill(p ++ n ++ ".bias", .{}, &.{C}, .F32, 0);
        }
        try w.rand(p ++ ".in_layers.2.weight", .{}, &.{ C, C, 3, 3 }, .F32, 0.05);
        try w.rand(p ++ ".out_layers.2.weight", .{}, &.{ C, C, 3, 3 }, .F32, 0.05);
        try w.rand(p ++ ".emb_layers.1.weight", .{}, &.{ 2 * C, C }, .F32, 0.05);
    }
    try w.fill("resizer.norm_out.weight", .{}, &.{C}, .F32, 1);
    try w.fill("resizer.norm_out.bias", .{}, &.{C}, .F32, 0);
    try w.rand("resizer.conv_out.weight", .{}, &.{ 24, C, 3, 3 }, .F32, 0.05);
    const fx = try conformanceFixture(a);
    var files: std.ArrayList(sdk.fixture.File) = .empty;
    for (fx.files) |f| if (!std.mem.endsWith(u8, f.name, ".safetensors")) try files.append(a, f);
    try files.append(a, .{ .name = "latent_upscaler/tiny.safetensors", .bytes = try w.bytes() });
    return .{ .files = try files.toOwnedSlice(a), .body = fx.body };
}

/// A deterministic `[shape]` f32 ramp (owned).
fn rampArray(shape: []const c_int, scale: f32) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf, 0..) |*v, i| v.* = scale * @as(f32, @floatFromInt(@as(i64, @intCast(i % 97)) - 48)) / 48.0;
    return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
}

fn expectSameArray(want: A, got: A) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, want, got, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(same);
}

test "minimax_h3 plugin: encode-only layout audio fits refine and pin geometry" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const frames: u32 = 22;
    const shape = h3.temporalShape(frames);
    const video = try rampArray(&.{ 1, 24, @intCast(shape.latent_t), 4, 4 }, 1.0);
    defer _ = mlx.mlx_array_free(video);
    const misaligned = try rampArray(&.{ 1, 32, 2, 9 }, 0.25);
    const audio = try alignAudioLatentToLayout(misaligned, frames, pack.stream);
    defer _ = mlx.mlx_array_free(audio);
    try testing.expectEqual(@as(c_int, @intCast(shape.audio_t)), mlx.getShape(audio)[3]);
    try h3.saveLatentSidecar(p.a.ptr, video, audio, pack.stream);
    const loaded = try h3.loadLatentSidecar(aa, p.a.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(loaded.video);
    defer _ = mlx.mlx_array_free(loaded.audio);
    const vs = mlx.getShape(loaded.video);
    const as = mlx.getShape(loaded.audio);
    try testing.expect(h3.refineInitGeometryError(vs.len, @intCast(vs[1]), @intCast(vs[2]), @intCast(vs[3]), @intCast(vs[4]), @intCast(as[3]), 64, 64, shape.frame_count) == null);
    try testing.expect(h3.refinePinGeometryError("latent_prefix_path", @intCast(vs[3]), @intCast(vs[4]), @intCast(vs[2]), @intCast(as[3]), 5, 64, 64) == null);
    const refine = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":{d},\"latent_init_path\":\"{s}\",\"latent_prefix_frames\":5,\"latent_prefix_path\":\"{s}\"}}", .{ refine_window, shape.frame_count, p.a, p.a });
    switch (try pack.run(refine)) {
        .ok => {},
        .refused => |v| try testing.expect(!std.mem.startsWith(u8, v.why.slice(), "'latent_init_path'")),
    }
}

test "minimax_h3 plugin: encode-only silent sidecar uses full audio_t not zero length" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const frames: u32 = 5;
    const shape = h3.temporalShape(frames);
    const video = try rampArray(&.{ 1, 24, @intCast(shape.latent_t), 4, 4 }, 1.0);
    defer _ = mlx.mlx_array_free(video);
    const audio = try silentAudioLatentForLayout(frames, pack.stream);
    defer _ = mlx.mlx_array_free(audio);
    try testing.expectEqual(@as(c_int, @intCast(shape.audio_t)), mlx.getShape(audio)[3]);
    try h3.saveLatentSidecar(p.a.ptr, video, audio, pack.stream);
    const loaded = try h3.loadLatentSidecar(aa, p.a.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(loaded.video);
    defer _ = mlx.mlx_array_free(loaded.audio);
    const vs = mlx.getShape(loaded.video);
    const as = mlx.getShape(loaded.audio);
    try testing.expectEqual(@as(c_int, @intCast(shape.audio_t)), as[3]);
    try testing.expect(h3.refineInitGeometryError(vs.len, @intCast(vs[1]), @intCast(vs[2]), @intCast(vs[3]), @intCast(vs[4]), @intCast(as[3]), 64, 64, shape.frame_count) == null);
    const refine = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":{d},\"latent_init_path\":\"{s}\"}}", .{ refine_window, shape.frame_count, p.a });
    switch (try pack.run(refine)) {
        .ok => {},
        .refused => |v| {
            try testing.expect(!std.mem.eql(u8, v.why.slice(), "'latent_init_path' audio latent length must match num_frames"));
            try testing.expect(!std.mem.eql(u8, v.why.slice(), "'latent_init_path' frame count must match num_frames"));
        },
    }
}

test "minimax_h3 plugin: encode-only canvas preflight scales with width height and frames" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const big = try std.fmt.allocPrint(arena.allocator(), "{{\"encode_only\":true,\"video_frames\":[\"{s}\",\"{s}\",\"{s}\",\"{s}\",\"{s}\"],\"latent_out\":\"/tmp/x.safetensors\",\"width\":4096,\"height\":4096}}", .{ tiny_ref_png_b64, tiny_ref_png_b64, tiny_ref_png_b64, tiny_ref_png_b64, tiny_ref_png_b64 });
    const small = try std.fmt.allocPrint(arena.allocator(), "{{\"encode_only\":true,\"video_frames\":[\"{s}\",\"{s}\",\"{s}\",\"{s}\",\"{s}\"],\"latent_out\":\"/tmp/x.safetensors\",\"width\":64,\"height\":64}}", .{ tiny_ref_png_b64, tiny_ref_png_b64, tiny_ref_png_b64, tiny_ref_png_b64, tiny_ref_png_b64 });
    const tiny_m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = 1 << 20 };
    const roomy_m: abi.Machine = .{ .ram_total = 512 << 20, .ram_available = 512 << 20 };
    const dir = pack.mem.packDir();
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const progress: abi.Progress = .{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary };
    const big_v = table.step(pack.engine, &abi.Request{ .body = .of(big), .machine = &tiny_m, .dir = &dir }, &progress);
    try testing.expect(big_v.code == .unsupported);
    try testing.expectEqualStrings("the VAE encode does not fit in memory: use a smaller canvas or fewer frames", big_v.why.slice());
    const small_v = table.step(pack.engine, &abi.Request{ .body = .of(small), .machine = &roomy_m, .dir = &dir }, &progress);
    try testing.expect(!std.mem.eql(u8, small_v.why.slice(), "the VAE encode does not fit in memory: use a smaller canvas or fewer frames"));
}

test "minimax_h3 plugin: latent sidecar round trips video and silent audio" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const root_buf = try aa.alloc(u8, std.fs.max_path_bytes);
    const root = root_buf[0..try pack.tmp.dir.realPath(testing.io, root_buf)];
    const path = try std.fmt.allocPrintSentinel(aa, "{s}/roundtrip.safetensors", .{root}, 0);
    const video = try rampArray(&.{ 1, 24, 12, 4, 4 }, 1.0);
    defer _ = mlx.mlx_array_free(video);
    var silent = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silent);
    try mlx.check(mlx.mlx_zeros(&silent, &[_]c_int{ 1, 32, 2, 0 }, 4, .float32, pack.stream));
    try h3.saveLatentSidecar(path.ptr, video, silent, pack.stream);
    const silent_loaded = try h3.loadLatentSidecar(aa, path.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(silent_loaded.video);
    defer _ = mlx.mlx_array_free(silent_loaded.audio);
    try expectSameArray(silent, silent_loaded.audio);
    const audio_one = try rampArray(&.{ 1, 32, 2, 1 }, 0.5);
    defer _ = mlx.mlx_array_free(audio_one);
    try h3.saveLatentSidecar(path.ptr, video, audio_one, pack.stream);
    const once = try h3.loadLatentSidecar(aa, path.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(once.video);
    defer _ = mlx.mlx_array_free(once.audio);
    try expectSameArray(video, once.video);
    try expectSameArray(audio_one, once.audio);
    for ([_]f32{ 0.0, 0.5 }) |scale| {
        const audio = try rampArray(&.{ 1, 32, 2, 65 }, scale);
        defer _ = mlx.mlx_array_free(audio);
        try h3.saveLatentSidecar(path.ptr, video, audio, pack.stream);
        const loaded = try h3.loadLatentSidecar(aa, path.ptr, pack.stream);
        defer _ = mlx.mlx_array_free(loaded.video);
        defer _ = mlx.mlx_array_free(loaded.audio);
        try expectSameArray(video, loaded.video);
        try expectSameArray(audio, loaded.audio);
    }
}

test "minimax_h3 plugin: refine:false upscales any latent T to latent_out, carries the audio, and never needs the DiT" {
    const up_table = table;
    const UpOnly = struct {
        pub const plugin = config.plugin;
        pub const table = up_table;
        pub const conformanceFixture = upscaleOnlyFixture;
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(UpOnly).open(aa);
    defer pack.close();
    const root_buf = try aa.alloc(u8, std.fs.max_path_bytes);
    const root = root_buf[0..try pack.tmp.dir.realPath(testing.io, root_buf)];
    const init_path = try std.fmt.allocPrintSentinel(aa, "{s}/run.safetensors", .{root}, 0);
    const out_path = try std.fmt.allocPrintSentinel(aa, "{s}/run_up.safetensors", .{root}, 0);

    // 40 latent frames: off the 17k+5 grid and past one upscaler chunk.
    const v = try rampArray(&.{ 1, 24, 40, 4, 4 }, 1.0);
    defer _ = mlx.mlx_array_free(v);
    const au = try rampArray(&.{ 1, 32, 2, 61 }, 0.5);
    defer _ = mlx.mlx_array_free(au);
    try h3.saveLatentSidecar(init_path.ptr, v, au, pack.stream);

    const body = try std.fmt.allocPrint(aa, "{{\"refine\":false,\"latent_init_path\":\"{s}\",\"latent_upscale\":{{\"factor\":2,\"tier\":1}},\"latent_out\":\"{s}\"}}", .{ init_path, out_path });
    const got = (try pack.run(body)).ok;
    const want = try std.fmt.allocPrint(aa, "\"latent_out\":\"{s}\",\"latent_t\":40,\"width\":128,\"height\":128", .{out_path});
    try testing.expectEqualStrings(want, got);
    const out = try h3.loadLatentSidecar(aa, out_path.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(out.video);
    defer _ = mlx.mlx_array_free(out.audio);
    try testing.expectEqualSlices(c_int, &.{ 1, 24, 40, 8, 8 }, mlx.getShape(out.video));
    try expectSameArray(au, out.audio);

    const base = try std.fmt.allocPrint(aa, "\"refine\":false,\"latent_init_path\":\"{s}\",\"latent_upscale\":{{\"factor\":2}}", .{init_path});
    inline for (.{
        .{ "", "refine:false (upscale only) needs latent_out" },
        .{ ",\"latent_out\":\"/tmp/x.safetensors\",\"refine_sigmas\":[0.5,0]", "refine:false (upscale only) takes no refine_sigmas, refine_start_sigma or refine_audio" },
        .{ ",\"latent_out\":\"/tmp/x.safetensors\",\"latent_prefix_frames\":5", "refine:false (upscale only) takes no pins, references, keyframes or chain_windows" },
        .{ ",\"latent_out\":\"/tmp/x.safetensors\",\"width\":96,\"height\":128", "'latent_upscale.factor' does not match request width/height" },
    }) |c| {
        const bad_body = try std.fmt.allocPrint(aa, "{{{s}{s}}}", .{ base, c[0] });
        try testing.expectEqualStrings(c[1], (try pack.run(bad_body)).refused.why.slice());
    }
    try testing.expectEqualStrings("'refine' must be true or false", (try pack.run("{\"refine\":0}")).refused.why.slice());
}

/// `x[lo..hi)` on `axis` (owned).
fn sliceAt(x: A, axis: usize, lo: c_int, hi: c_int) !A {
    const sh = mlx.getShape(x);
    var start: [5]c_int = @splat(0);
    var stop: [5]c_int = @splat(0);
    const step1: [5]c_int = @splat(1);
    for (sh, 0..) |d, i| stop[i] = d;
    start[axis] = lo;
    stop[axis] = hi;
    var out = mlx.mlx_array_new();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try mlx.check(mlx.mlx_slice(&out, x, &start, sh.len, &stop, sh.len, &step1, sh.len, s));
    return out;
}

fn expectSameSlices(a: A, axis: usize, a_lo: c_int, b: A, b_lo: c_int, n: c_int) !void {
    const x = try sliceAt(a, axis, a_lo, a_lo + n);
    defer _ = mlx.mlx_array_free(x);
    const y = try sliceAt(b, axis, b_lo, b_lo + n);
    defer _ = mlx.mlx_array_free(y);
    try expectSameArray(x, y);
}

fn expectSlicesDiffer(a: A, b: A) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(!same);
}

const SidecarPaths = struct { a: [:0]u8, b: [:0]u8, c: [:0]u8, d: [:0]u8 };

fn sidecarPaths(aa: std.mem.Allocator, tmp: *testing.TmpDir) !SidecarPaths {
    const buf = try aa.alloc(u8, std.fs.max_path_bytes);
    const root = buf[0..try tmp.dir.realPath(testing.io, buf)];
    return .{
        .a = try std.fmt.allocPrintSentinel(aa, "{s}/a.safetensors", .{root}, 0),
        .b = try std.fmt.allocPrintSentinel(aa, "{s}/b.safetensors", .{root}, 0),
        .c = try std.fmt.allocPrintSentinel(aa, "{s}/c.safetensors", .{root}, 0),
        .d = try std.fmt.allocPrintSentinel(aa, "{s}/d.safetensors", .{root}, 0),
    };
}

/// B (refined from A, pinned to A's tail and head) holds A's pinned latents exactly, and A's audio between them.
fn expectPinnedRefine(aa: std.mem.Allocator, p: SidecarPaths, s: mlx.mlx_stream) !void {
    const a = try h3.loadLatentSidecar(aa, p.a.ptr, s);
    defer _ = mlx.mlx_array_free(a.video);
    defer _ = mlx.mlx_array_free(a.audio);
    const b = try h3.loadLatentSidecar(aa, p.b.ptr, s);
    defer _ = mlx.mlx_array_free(b.video);
    defer _ = mlx.mlx_array_free(b.audio);
    const t: c_int = mlx.getShape(a.video)[2];
    const ta: c_int = mlx.getShape(a.audio)[3];
    const pv: c_int = @intCast(h3.overlapVideoLatentT(5));
    const pa: c_int = @intCast(h3.overlapAudioLatentT(5));
    try expectSameSlices(a.video, 2, t - pv, b.video, 0, pv);
    try expectSameSlices(a.video, 2, 0, b.video, t - pv, pv);
    try expectSameSlices(a.audio, 3, ta - pa, b.audio, 0, pa);
    try expectSameSlices(a.audio, 3, pa, b.audio, pa, ta - 2 * pa);
    try expectSameSlices(a.audio, 3, 0, b.audio, ta - pa, pa);
}

const refine_window = "\"prompt\":\"a red ball rolls\",\"width\":64,\"height\":64,\"steps\":2,\"seed\":4,\"fast\":false,\"refine_sigmas\":[0.5,0.2,0]";

test "minimax_h3 plugin: a refine window keeps its prefix and suffix pins exact and carries the init audio between them" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const draft = try std.fmt.allocPrint(aa, "{{\"prompt\":\"a red ball rolls\",\"width\":64,\"height\":64,\"num_frames\":39,\"steps\":2,\"seed\":3,\"fast\":false,\"latent_out\":\"{s}\"}}", .{p.a});
    _ = (try pack.run(draft)).ok;
    const refine = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":39,\"latent_init_path\":\"{s}\",\"latent_prefix_frames\":5,\"latent_prefix_path\":\"{s}\",\"latent_suffix_frames\":5,\"latent_suffix_path\":\"{s}\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.a, p.a, p.a, p.b });
    _ = (try pack.run(refine)).ok;
    try expectPinnedRefine(aa, p, pack.stream);

    // The init covers the whole window, pins included; a pin sidecar sits on the window's grid.
    const short = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":22,\"latent_init_path\":\"{s}\",\"latent_prefix_frames\":5,\"latent_prefix_path\":\"{s}\"}}", .{ refine_window, p.a, p.a });
    try testing.expectEqualStrings("'latent_init_path' frame count must match num_frames", (try pack.run(short)).refused.why.slice());
    const shape = h3.temporalShape(39);
    const big_v = try rampArray(&.{ 1, 24, @intCast(shape.latent_t), 8, 8 }, 1.0);
    defer _ = mlx.mlx_array_free(big_v);
    const big_a = try rampArray(&.{ 1, 32, 2, @intCast(shape.audio_t) }, 0.5);
    defer _ = mlx.mlx_array_free(big_a);
    try h3.saveLatentSidecar(p.c.ptr, big_v, big_a, pack.stream);
    const wide = try std.fmt.allocPrint(aa, "{{\"prompt\":\"x\",\"width\":128,\"height\":128,\"steps\":2,\"refine_sigmas\":[0.5,0],\"num_frames\":39,\"latent_init_path\":\"{s}\",\"latent_prefix_frames\":5,\"latent_prefix_path\":\"{s}\"}}", .{ p.c, p.a });
    try testing.expectEqualStrings("'latent_prefix_path' canvas must match the refine canvas (latent H×W × 16 = width×height)", (try pack.run(wide)).refused.why.slice());
}

const tiny_ref_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mMQEREBAAB8AD2sffR3AAAAAElFTkSuQmCC";

test "minimax_h3 plugin: ref compat and latent_out parent refuse before reference decode" {

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try HybridPack.open(arena.allocator());
    defer pack.close();
    const chain_body = try std.fmt.allocPrint(arena.allocator(), "{{\"prompt\":\"x\",\"num_frames\":56,\"width\":64,\"height\":64,\"ref_images\":[\"{s}\"],\"chain_windows\":2}}", .{tiny_ref_png_b64});
    const latout_body = try std.fmt.allocPrint(arena.allocator(), "{{\"prompt\":\"x\",\"num_frames\":56,\"width\":64,\"height\":64,\"ref_images\":[\"{s}\"],\"latent_out\":\"/tmp/no_such_parent_dir_zz/latents.safetensors\"}}", .{tiny_ref_png_b64});
    inline for (.{
        .{ chain_body, "chained windows cannot be used with references or ref_mod_paths" },
        .{ latout_body, "'latent_out' parent directory does not exist" },
    }) |c| {
        const out = try pack.run(c[0]);
        try testing.expectEqualStrings(c[1], out.refused.why.slice());
    }
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());

const hybrid_table = table;
const Hybrid = struct {
    pub const plugin = config.plugin;
    pub const table = hybrid_table;
    pub const conformanceFixture = hybridConformanceFixture;
};
const HybridPack = @import("../../sdk/testing/media_pack.zig").MediaPack(Hybrid);

/// Row mask with `1` on `redraw_w < w/2` (left redraw, right hold).
fn writeSpatialMask(path: [:0]u8, t: u32, h: u32, w: u32, redraw_w: u32, s: mlx.mlx_stream) !void {
    const n = @as(usize, t) * @as(usize, h) * @as(usize, w);
    var buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (0..t) |tt| {
        for (0..h) |hh| {
            for (0..w) |ww| {
                const left = ww < redraw_w;
                buf[(tt * h + hh) * w + ww] = if (left) 1 else 0;
            }
        }
    }
    const shape = [_]c_int{ @intCast(t), @intCast(h), @intCast(w) };
    const m = mlx.mlx_array_new_data(buf.ptr, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(m);
    try h3.saveLatentMask(path.ptr, m, s);
}

test "minimax_h3 plugin: edit mask refines the redraw region and holds the init elsewhere byte-exact" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const shape = h3.temporalShape(5);
    const v = try rampArray(&.{ 1, 24, @intCast(shape.latent_t), 4, 4 }, 1.0);
    defer _ = mlx.mlx_array_free(v);
    const au = try rampArray(&.{ 1, 32, 2, @intCast(shape.audio_t) }, 0.5);
    defer _ = mlx.mlx_array_free(au);
    try h3.saveLatentSidecar(p.a.ptr, v, au, pack.stream);
    const root = p.a[0..std.mem.lastIndexOf(u8, p.a, "/").?];
    const mask_z = try std.fmt.allocPrintSentinel(aa, "{s}/mask.safetensors", .{root}, 0);
    try writeSpatialMask(mask_z, shape.latent_t, 2, 2, 1, pack.stream);
    const plain = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":5,\"latent_init_path\":\"{s}\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.a, p.b });
    _ = (try pack.run(plain)).ok;
    const masked = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":5,\"latent_init_path\":\"{s}\",\"latent_mask_path\":\"{s}\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.a, mask_z, p.c });
    _ = (try pack.run(masked)).ok;
    const ones_buf = try aa.alloc(f32, @as(usize, shape.latent_t) * 2 * 2);
    @memset(ones_buf, 1);
    const mshape = [_]c_int{ @intCast(shape.latent_t), 2, 2 };
    const mall = mlx.mlx_array_new_data(ones_buf.ptr, &mshape, 3, .float32);
    defer _ = mlx.mlx_array_free(mall);
    try h3.saveLatentMask(mask_z, mall, pack.stream);
    const identity = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":5,\"latent_init_path\":\"{s}\",\"latent_mask_path\":\"{s}\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.a, mask_z, p.d });
    _ = (try pack.run(identity)).ok;
    const init_s = try h3.loadLatentSidecar(aa, p.a.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(init_s.video);
    const plain_s = try h3.loadLatentSidecar(aa, p.b.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(plain_s.video);
    const half_s = try h3.loadLatentSidecar(aa, p.c.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(half_s.video);
    const all_s = try h3.loadLatentSidecar(aa, p.d.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(all_s.video);
    try expectSameArray(plain_s.video, all_s.video);
    try expectSameSlices(init_s.video, 4, 2, half_s.video, 2, 2);
    try writeSpatialMask(mask_z, shape.latent_t, 2, 2, 1, pack.stream);
    const clean = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":5,\"latent_init_path\":\"{s}\",\"latent_mask_path\":\"{s}\",\"mask_hold\":\"clean\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.a, mask_z, p.b });
    _ = (try pack.run(clean)).ok;
    const noisy = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":5,\"latent_init_path\":\"{s}\",\"latent_mask_path\":\"{s}\",\"mask_hold\":\"noisy\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.a, mask_z, p.c });
    _ = (try pack.run(noisy)).ok;
    const clean_s = try h3.loadLatentSidecar(aa, p.b.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(clean_s.video);
    const noisy_s = try h3.loadLatentSidecar(aa, p.c.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(noisy_s.video);
    try expectSameSlices(init_s.video, 4, 2, clean_s.video, 2, 2);
    try expectSameSlices(init_s.video, 4, 2, noisy_s.video, 2, 2);
    const left_c = try sliceAt(clean_s.video, 4, 0, 2);
    defer _ = mlx.mlx_array_free(left_c);
    const left_n = try sliceAt(noisy_s.video, 4, 0, 2);
    defer _ = mlx.mlx_array_free(left_n);
    var same = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(same);
    try mlx.check(mlx.mlx_array_equal(&same, left_c, left_n, false, pack.stream));
    try mlx.check(mlx.mlx_array_eval(same));
    var eq = false;
    try mlx.check(mlx.mlx_array_item_bool(&eq, same));
    try testing.expect(!eq);
    const bad_n = @as(usize, shape.latent_t) * 2 * 2;
    const bad_buf = try aa.alloc(f32, bad_n);
    defer aa.free(bad_buf);
    @memset(bad_buf, 0.3);
    const bad_shape = [_]c_int{ @intCast(shape.latent_t), 2, 2 };
    const bad_mask = mlx.mlx_array_new_data(bad_buf.ptr, &bad_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(bad_mask);
    try h3.saveLatentMask(mask_z, bad_mask, pack.stream);
    try testing.expectEqualStrings("'latent_mask_path' mask values must be 0 or 1 unless mask_feather is set", (try pack.run(masked)).refused.why.slice());
}

test "minimax_h3 plugin: edit mask on a refine window leaves prefix pins exact" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const shape = h3.temporalShape(39);
    const v = try rampArray(&.{ 1, 24, @intCast(shape.latent_t), 4, 4 }, 1.0);
    defer _ = mlx.mlx_array_free(v);
    const au = try rampArray(&.{ 1, 32, 2, @intCast(shape.audio_t) }, 0.5);
    defer _ = mlx.mlx_array_free(au);
    try h3.saveLatentSidecar(p.a.ptr, v, au, pack.stream);
    const root = p.a[0..std.mem.lastIndexOf(u8, p.a, "/").?];
    const mask_z = try std.fmt.allocPrintSentinel(aa, "{s}/mask_pins.safetensors", .{root}, 0);
    try writeSpatialMask(mask_z, shape.latent_t, 2, 2, 1, pack.stream);
    const body = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":39,\"latent_init_path\":\"{s}\",\"latent_prefix_frames\":5,\"latent_prefix_path\":\"{s}\",\"latent_mask_path\":\"{s}\",\"mask_hold\":\"clean\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.a, p.a, mask_z, p.b });
    _ = (try pack.run(body)).ok;
    const a = try h3.loadLatentSidecar(aa, p.a.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(a.video);
    const b = try h3.loadLatentSidecar(aa, p.b.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(b.video);
    const t: c_int = mlx.getShape(a.video)[2];
    const pv: c_int = @intCast(h3.overlapVideoLatentT(5));
    try expectSameSlices(a.video, 2, t - pv, b.video, 0, pv);
}

test "minimax h3: mask feather applies only at the boundary" {
    var data: [9]f32 = .{
        1, 1, 1,
        1, 1, 1,
        0, 0, 0,
    };
    try h3.featherLatentMaskInPlace(testing.allocator, &data, 1, 3, 3, 1);
    try testing.expect(data[6] > 0 and data[6] < 1);
    try testing.expect(data[8] > 0 and data[8] < 1);
    try testing.expect(data[0] == 1);
}

test "minimax_h3 plugin: audio_only Re-voice holds video latents exact, snaps steps, respects audio_hold" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try MediaPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const shape = h3.temporalShape(39);
    const v = try rampArray(&.{ 1, 24, @intCast(shape.latent_t), 4, 4 }, 2.0);
    defer _ = mlx.mlx_array_free(v);
    const au = try rampArray(&.{ 1, 32, 2, @intCast(shape.audio_t) }, 1.0);
    defer _ = mlx.mlx_array_free(au);
    try h3.saveLatentSidecar(p.a.ptr, v, au, pack.stream);
    const body = try std.fmt.allocPrint(aa, "{{\"prompt\":\"a red ball rolls\",\"width\":64,\"height\":64,\"num_frames\":39,\"steps\":30,\"seed\":7,\"audio_only\":true,\"audio_hold\":[[0,10]],\"latent_init_path\":\"{s}\",\"latent_out\":\"{s}\"}}", .{ p.a, p.b });
    _ = (try pack.run(body)).ok;
    const out = try h3.loadLatentSidecar(aa, p.b.ptr, pack.stream);
    defer _ = mlx.mlx_array_free(out.video);
    defer _ = mlx.mlx_array_free(out.audio);
    try expectSameArray(v, out.video);
    const hold_hi: c_int = 11; // inclusive latent T index 10 → half-open [0, 11)
    try expectSameSlices(au, 3, 0, out.audio, 0, hold_hi);
    const mid_lo = hold_hi;
    const mid_n: c_int = @as(c_int, @intCast(shape.audio_t)) - mid_lo;
    try testing.expect(mid_n > 0);
    const mid_out = try sliceAt(out.audio, 3, mid_lo, mid_lo + mid_n);
    defer _ = mlx.mlx_array_free(mid_out);
    const mid_init = try sliceAt(au, 3, mid_lo, mid_lo + mid_n);
    defer _ = mlx.mlx_array_free(mid_init);
    try expectSlicesDiffer(mid_init, mid_out);
    const arows = try h3.audioLatentToRows(au, pack.stream);
    defer _ = mlx.mlx_array_free(arows);
    const rsh = mlx.getShape(arows);
    const noise = try h3.randomNormal(rsh, 8, mlx.mlx_dtype.float32, pack.stream);
    defer _ = mlx.mlx_array_free(noise);
    const frozen_rows = try h3.mixInit(arows, noise, 1.0, pack.stream);
    defer _ = mlx.mlx_array_free(frozen_rows);
    const frozen_lat = try h3.audioRowsToLatent(frozen_rows, shape.audio_t, pack.stream);
    defer _ = mlx.mlx_array_free(frozen_lat);
    const mid_frozen = try sliceAt(frozen_lat, 3, mid_lo, mid_lo + mid_n);
    defer _ = mlx.mlx_array_free(mid_frozen);
    try expectSlicesDiffer(mid_frozen, mid_out);
}

test "minimax_h3 plugin: references ride a pinned refine window on a hybrid pack, billed like a render of that grid" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var pack = try HybridPack.open(aa);
    defer pack.close();
    const p = try sidecarPaths(aa, &pack.tmp);
    const draft = try std.fmt.allocPrint(aa, "{{\"prompt\":\"a red ball rolls\",\"width\":64,\"height\":64,\"num_frames\":39,\"steps\":2,\"seed\":3,\"fast\":false,\"latent_out\":\"{s}\"}}", .{p.a});
    _ = (try pack.run(draft)).ok;
    // A latent image ref mod: the tiny pack has no vision tower for a live still.
    const ref_lat = try rampArray(&.{ 1, 24, 1, 4, 4 }, 1.0);
    defer _ = mlx.mlx_array_free(ref_lat);
    try h3_refmod.save(aa, p.c, try h3_refmod.metaFromLatentShape(64, 64, ref_lat), ref_lat);
    const refine = try std.fmt.allocPrint(aa, "{{{s},\"num_frames\":39,\"ref_mod_paths\":[\"{s}\"],\"latent_init_path\":\"{s}\",\"latent_prefix_frames\":5,\"latent_prefix_path\":\"{s}\",\"latent_suffix_frames\":5,\"latent_suffix_path\":\"{s}\",\"latent_out\":\"{s}\"}}", .{ refine_window, p.c, p.a, p.a, p.a, p.b });
    _ = (try pack.run(refine)).ok;
    try expectPinnedRefine(aa, p, pack.stream);

    // Past the live memory, the same window is the render's named "needs ~X GB" refusal.
    const m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = 1 << 20 };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(refine), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.startsWith(u8, buf[0..len], "64x64 x 39 frames needs ~"));
    try testing.expect(std.mem.endsWith(u8, buf[0..len], "GB is available: use a smaller canvas or fewer frames"));
}
