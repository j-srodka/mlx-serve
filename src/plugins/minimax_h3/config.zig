//! MiniMax-H3's claims, caps and bills, MLX-free: a `minimax_h3` config.json; the partition (FL2VA, REF2VA, FastH3
//! Omni) from its declared `tasks`; the staged residency plan and each request's own activations as bills.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const env = @import("../../env.zig");
const sdk = @import("../../sdk/root.zig");
const pack_bytes = @import("../../sdk/media/pack_bytes.zig");
const config_fields = @import("../../sdk/media/config_fields.zig");
const h3 = @import("geometry.zig");
const vision = @import("vision.zig");
const wav = @import("../../sdk/media/wav.zig");
const refmod_meta = @import("../../h3_refmod_meta.zig");
const sdk_ram = @import("../../sdk/util/ram.zig");
pub const stream_budget = @import("stream_budget.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "minimax_h3",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"ddalcu/MiniMax-H3-MLX-Serve-4bit"},
};

pub const modality: abi.Modality = .video;

pub const model_types = [_][]const u8{"minimax_h3"};

pub const claims = sdk.mediaClaimsByType(&model_types);

pub const required_file = "transformer.safetensors";

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

/// True when the pack's `config.json` declares `task`. The partitions share every file and geometry number: only the
/// converter's declared task list tells them apart, and an FL2VA pack handed references would silently ignore them.
pub fn declaresTask(a: std.mem.Allocator, config_json: []const u8, task: []const u8) bool {
    var parsed = std.json.parseFromSlice(std.json.Value, a, config_json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const tasks = parsed.value.object.get("tasks") orelse return false;
    if (tasks != .array) return false;
    for (tasks.array.items) |t| {
        if (t == .string and std.mem.eql(u8, t.string, task)) return true;
    }
    return false;
}

/// The pack's geometry from its `config.json` (published values where a key is absent); a key that does not fit
/// the forward is refused by name.
pub fn geometry(a: std.mem.Allocator, config_json: []const u8) !h3.Geometry {
    var parsed = std.json.parseFromSlice(std.json.Value, a, config_json, .{}) catch return error.BadPackConfig;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadPackConfig;
    const root = parsed.value.object;
    var g: h3.Geometry = .{};
    try config_fields.fill(h3.Config, .{
        .{ "hidden_size", "hidden_size" },             .{ "num_layers", "num_layers" },
        .{ "token_refiner_num_layers", "token_refiner_num_layers" }, .{ "num_attention_heads", "num_attention_heads" },
        .{ "attention_head_dim", "attention_head_dim" }, .{ "ffn_hidden_size", "ffn_hidden_size" },
        .{ "latents_dim", "latents_dim" },             .{ "audio_latents_dim", "audio_latents_dim" },
        .{ "text_dim", "text_dim" },                   .{ "timestep_input_dim", "timestep_input_dim" },
        .{ "time_embed_hidden_size", "time_embed_hidden_size" }, .{ "time_embed_dim", "time_embed_dim" },
        .{ "rope_inv_freq_len", "rope_inv_freq_len" },
    }, try config_fields.section(root, "transformer"), &g.dit);
    try config_fields.fill(h3.TeConfig, .{
        .{ "hidden", "hidden" },     .{ "layers", "layers" },             .{ "heads", "heads" },
        .{ "kv_heads", "kv_heads" }, .{ "head_dim", "head_dim" },         .{ "intermediate", "intermediate" },
        .{ "theta", "theta" },
    }, try config_fields.section(root, "text_encoder"), &g.te);
    try config_fields.fill(@TypeOf(g.vae), .{ .{ "layers", "layers" }, .{ "heads", "heads" }, .{ "head_dim", "head_dim" } }, try config_fields.section(root, "video_vae"), &g.vae);
    if (root.get("two_time")) |v| {
        if (v != .object or root.get("pdd_steps") != null) return error.BadPackConfig;
        g.two_time = try h3.TwoTime.parse(v.object);
        try config_fields.fill(h3.Config, .{.{ "gate", "two_time_gate" }}, v.object, &g.dit);
        if (!(g.dit.two_time_gate > 0)) return error.BadPackConfig;
    }
    const d = g.dit;
    if (d.rotDim() > d.attention_head_dim or d.timestep_input_dim % 2 != 0 or d.text_dim != @as(u32, @intCast(g.te.hidden)) or
        @rem(g.te.heads, g.te.kv_heads) != 0 or g.vae.in_channels != d.latents_dim) return error.BadPackConfig;
    return g;
}

// ── the bills ──

/// The DiT's resident share once AdaLN precompute frees the modulation weights (~35% of the file on the shipped
/// packs), billed at 0.65 so a pack whose AdaLN share is smaller still fails safe.
pub const DIT_RESIDENT_PCT: u64 = 65;

/// What one denoising run holds above its weights, per sequence row (process footprint on an M5 Pro, 8.9k-37.7k
/// rows), and the floor every request carries.
pub const ROW_BYTES: u64 = 384 * 1024;
pub const REQUEST_BASE_BYTES: u64 = 1 << 30;

/// The DiT term. `precompute` is false for a resident DiT, whose modulation weights are never freed
/// and the whole file stays resident, so the shed size would under-bill by ~12 GiB into an uncatchable Metal OOM.
pub fn ditResidentBytes(dit_file: u64, precompute: bool) u64 {
    if (!precompute) return dit_file;
    return dit_file * DIT_RESIDENT_PCT / 100;
}

/// The staged residency plan as a bill: the text encoder is loaded, run and FREED before the DiT loads, and the DiT
/// is released before the VAEs load, so the peak is the BIGGEST stage, never a sum (the two VAEs are one stage).
/// The generating stages carry the smallest request's transients; each request prices its own (`requestRows`).
pub fn peakBytes(te: u64, dit_resident: u64, video_vae: u64, audio_vae: u64) u64 {
    const generating = @max(dit_resident, video_vae + audio_vae);
    if (te == 0 and generating == 0) return 0; // unknown dir: never block
    return @max(te, generating + REQUEST_BASE_BYTES);
}

/// Sequence rows one window puts through the DiT: video latents on the 32-pixel grid, stereo audio latents, and a
/// frame of rows per keyframe. Prompt and reference rows ride the margin.
pub fn requestRows(width: u32, height: u32, frames: u32, keyframes: u32) u64 {
    const shape = h3.temporalShape(frames);
    const frame_rows: u64 = (height / (h3.VAE_SPATIAL * h3.PATCH_H)) * (width / (h3.VAE_SPATIAL * h3.PATCH_W));
    return (shape.latent_t + keyframes) * frame_rows + 2 * @as(u64, shape.audio_t);
}

/// The request's activations: the per-step transients, plus the fast recipe's per-block attention cache
/// (`bcast_row_bytes` = layers x hidden x bf16) while that recipe is on.
pub fn activationBytes(rows: u64, bcast_row_bytes: u64) u64 {
    return REQUEST_BASE_BYTES + rows * (ROW_BYTES + bcast_row_bytes);
}

/// What H3 holds when it keeps every piece loaded between requests: the text encoder, the WHOLE DiT (the AdaLN
/// weights stay, since they serve any schedule), both VAEs, the LoRA and the request's activations. Zero when a size
/// is unknown, which never keeps anything.
pub fn residentBytes(te: u64, dit_file: u64, vaes: u64, lora: u64, activations: u64) u64 {
    if (te == 0 or dit_file == 0) return 0;
    return te + dit_file + vaes + lora + activations;
}

/// Memory the next request can still use: the tighter of host RAM that is free and the GPU working-set room. Both
/// exclude what the cache already holds. Zero when host RAM is unknown.
pub fn availBytes(host_avail: u64, gpu_limit: u64, gpu_active: u64) u64 {
    if (host_avail == 0) return 0;
    if (gpu_limit == 0) return host_avail;
    return @min(host_avail, gpu_limit -| gpu_active);
}

/// What a staged DiT run is checked against: the bytes it needs and the bytes that hold them. CUDA keeps file-loaded
/// weights in managed memory that pages to host RAM, so there the DiT is billed to RAM and only the activations to
/// the GPU.
pub fn canvasBill(dit: u64, activations: u64, host_avail: u64, gpu_limit: u64, gpu_active: u64, weights_page: bool) struct { need: u64, avail: u64 } {
    if (!weights_page) return .{ .need = dit + activations, .avail = availBytes(host_avail, gpu_limit, gpu_active) };
    if (dit > host_avail) return .{ .need = dit, .avail = host_avail };
    return .{ .need = activations, .avail = if (gpu_limit == 0) host_avail else gpu_limit -| gpu_active };
}

/// Staged DiT canvas gate: refuse when over budget unless the host passed `--skip-mem-preflight`.
pub fn refuseStagedCanvasBill(dit: u64, need: u64, avail: u64, skip_preflight: bool) bool {
    return dit > 0 and avail > 0 and need > avail and !skip_preflight;
}

/// Headroom kept free beyond the resident set: an eighth of the RAM it does not need, floored.
pub fn residentMargin(total_ram: u64) u64 {
    return @max(10 * 1024 * 1024 * 1024, total_ram / 16);
}

/// `MLX_SERVE_H3_RESIDENT=0` turns residency off (the A/B arm and the kill switch).
pub fn residentEnabled() bool {
    const raw = env.get(.MLX_SERVE_H3_RESIDENT) orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// Keep H3 resident only while it fits: what is free right now plus what the cache already holds must cover the
/// whole set and a margin. All or nothing, because a half-resident set breaks the staged plan's disjoint-stage peak.
/// `avail` excludes the cache's own bytes.
pub fn keepResident(avail: u64, cache_now: u64, need: u64, margin: u64) bool {
    return need != 0 and avail +| cache_now >= need +| margin;
}

/// The DiT's shards as loaded: int8 copies under `--w8a8`, packed while `--ane-video` reads them.
pub fn ditFileBytes(dir: *const abi.PackDir, m: *const abi.Machine) u64 {
    return pack_bytes.ditBytes(dir, m.w8a8 and !m.ane_video);
}

/// The staged plan's peak; the Turbo LoRA (when shipped) rides the DiT term at full size.
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    const te = dir.fileBytes("text_encoder.safetensors");
    const dit_file = ditFileBytes(dir, m);
    const lora = dir.fileBytes("turbo_lora.safetensors");
    const vv = dir.fileBytes("video_vae.safetensors");
    const av = dir.fileBytes("audio_vae.safetensors");
    const dit = ditResidentBytes(dit_file, true) + lora;
    return peakBytes(te, dit, vv, av);
}

/// What a video VAE encode holds beside the VAE and its lifted pool: one tile pass, and the clip's own copies for an
/// init_video clip (keyframes and references are small beside a pass).
pub fn encodeHeldBytes(width: u32, height: u32, frames: u32) u64 {
    return h3.encodePassBytes() + h3.encodeClipBytes(width, height, frames);
}

/// The pool an encode may lift to inside a plan that has `room` and holds `held` beside the lift, never past `billed`.
pub fn encodeLift(billed: u64, total_ram: u64, room: u64, held: u64) u64 {
    return @min(billed, h3.encodeLiftBytes(total_ram, room -| held));
}

/// The lift a request is billed for: what the staged encode stage (the video VAE and `held`) leaves of the memory
/// the engine saw free at load, less the margin kept for everything else. The step lifts at most this, so the bill
/// covers the pool the encode runs under.
pub fn billedEncodeLift(video_vae: u64, held: u64, m: *const abi.Machine) u64 {
    const room = availBytes(m.ram_available, m.gpu_working_set, 0) -| residentMargin(m.ram_total);
    return encodeLift(std.math.maxInt(u64), m.ram_total, room, video_vae + held);
}

/// Scheduler reserve for one request. The two arms price different things and never run together:
/// `dit_streaming` is refused by name with `init_video` (the request check), so a body takes one at most.
/// Neither arm set: the load bill covers the request (0), which is upstream's behaviour.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    if (body.len == 0) return 0;
    // Parsed the way `job.Body.parse` parses it, so the fields this bills are the fields the request
    // acts on: the last duplicate wins, and a canvas field that is not a non-negative integer keeps
    // its default instead of hiding a clip behind a bill of nothing.
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), body.slice(), .{}) catch return 0;
    if (parsed.value != .object) return 0;
    const o = parsed.value.object;
    if (initVideoCanvas(o)) |c| {
        // A streamed budget prices the streamed read phase, never a video-VAE encode stage: reserving
        // either arm here would be a guess, and the request check refuses the pair before it runs.
        if (bodyFlag(o, "dit_streaming")) return 0;
        return initVideoBill(dir, m, c);
    }
    return streamedBill(dir, m, body);
}

/// The canvas of a body that carries `init_video` (absent and null are no clip), read like the request
/// reads it (`u32Field`).
fn initVideoCanvas(o: std.json.ObjectMap) ?InitCanvas {
    const v = o.get("init_video") orelse return null;
    if (v == .null) return null;
    return .{
        .width = canvasField(o, "width", h3.DEFAULT_SIDE),
        .height = canvasField(o, "height", h3.DEFAULT_SIDE),
        .frames = canvasField(o, "num_frames", h3.DEFAULT_FRAMES),
    };
}

/// A canvas field as the step reads it: a non-negative integer, clamped, else the default.
fn canvasField(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = o.get(key) orelse return default;
    if (v != .integer or v.integer < 0) return default;
    return @intCast(@min(@as(u64, @intCast(v.integer)), std.math.maxInt(u32)));
}

/// A request with `init_video` reserves its encode stage too: the video VAE (its file bills the f32 encoder,
/// which is smaller), one pass, the clip and the billed lift.
fn initVideoBill(dir: *const abi.PackDir, m: *const abi.Machine, c: InitCanvas) u64 {
    const held = encodeHeldBytes(c.width, c.height, h3.temporalShape(c.frames).frame_count);
    const vae = dir.fileBytes("video_vae.safetensors");
    return @max(billLoad(dir, m), vae + held + billedEncodeLift(vae, held, m));
}

/// The pack's file sizes a plan prices.
pub const PackSizes = struct { te: u64, dit_file: u64, video_vae: u64, audio_vae: u64, turbo_lora: u64 };

pub const PlanIn = struct {
    sizes: PackSizes,
    /// The DiT term of the staged plan: AdaLN precompute on (not a two-time pack), the Turbo LoRA in use.
    precompute: bool,
    turbo: bool,
    /// Residency is allowed (`residentEnabled`, no `--ane-video`), and what the cache holds now.
    may_keep: bool,
    cache_now: u64,
    host_avail: u64,
    total_ram: u64,
    gpu_limit: u64,
    gpu_active: u64,
    weights_page: bool,
    activations: u64,
    /// What the request's encodes hold beside the lift (`encodeHeldBytes`); `init` when one is the init_video clip.
    encode_held: u64,
    init: bool,
    billed_lift: u64,
};

pub const Plan = struct {
    /// The resident set's bytes, or null for the staged plan.
    resident: ?u64 = null,
    /// The pool the encodes run under.
    lift: u64 = 0,
    refused: ?struct { what: enum { encode, canvas }, need: u64, avail: u64, dit: u64 = 0 } = null,
};

/// A request's memory plan before any stage loads (a Metal OOM mid-step is uncatchable): resident while the whole set,
/// the request and a margin fit; else staged, refused by name when its encode or DiT stage does not fit. The encode's
/// lift then takes what the plan leaves of live free memory less that margin, never past the billed lift.
pub fn plan(in: PlanIn) Plan {
    const sz = in.sizes;
    const avail = availBytes(in.host_avail, in.gpu_limit, in.gpu_active);
    const init_held = if (in.init) in.encode_held else 0;
    const need = residentBytes(sz.te, sz.dit_file, sz.video_vae + sz.audio_vae, sz.turbo_lora, @max(in.activations, init_held));
    const margin = residentMargin(in.total_ram);
    if (in.may_keep and keepResident(avail, in.cache_now, need, margin)) {
        const set = need - @max(in.activations, init_held);
        const lift = encodeLift(in.billed_lift, in.total_ram, (avail +| in.cache_now) -| margin, set + in.encode_held);
        // What the cache holds afterwards: the weights and the request's activations. The clip's f32 copies and the
        // encode's lift are freed when the request ends, so counting them would let the next request keep the set
        // on room that is not there.
        return .{ .resident = set + in.activations, .lift = lift };
    }
    if (in.init and avail > 0 and sz.video_vae + in.encode_held > avail)
        return .{ .refused = .{ .what = .encode, .need = sz.video_vae + in.encode_held, .avail = avail } };
    const dit = ditResidentBytes(sz.dit_file, in.precompute) + (if (in.turbo) sz.turbo_lora else 0);
    const bill = canvasBill(dit, in.activations, in.host_avail, in.gpu_limit, in.gpu_active, in.weights_page);
    if (dit > 0 and bill.avail > 0 and bill.need > bill.avail)
        return .{ .refused = .{ .what = .canvas, .need = bill.need, .avail = bill.avail, .dit = dit } };
    return .{ .lift = encodeLift(in.billed_lift, in.total_ram, avail -| margin, sz.video_vae + in.encode_held) };
}

const InitCanvas = struct { width: u32 = h3.DEFAULT_SIDE, height: u32 = h3.DEFAULT_SIDE, frames: u32 = h3.DEFAULT_FRAMES };

/// No reserve beyond the model's own estimate (legacy set none): the step itself refuses a canvas that does not fit,
/// by name, against live memory (`canvasBill`).
fn bodyFlag(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v == .bool and v.bool;
}

/// Non-negative integer, clamped to `u32`. A float is absent, matching `Body.uint`.
fn bodyU32(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = o.get(key) orelse return default;
    if (v != .integer or v.integer < 0) return default;
    const n: u64 = @intCast(v.integer);
    if (n > std.math.maxInt(u32)) return std.math.maxInt(u32);
    return @intCast(n);
}

fn bodyKeyframeCount(o: std.json.ObjectMap) u32 {
    var n: u32 = 0;
    inline for (.{ "first_frame_image", "last_frame_image" }) |key| {
        if (o.get(key)) |v| {
            if (v == .string and v.string.len > 0) n += 1;
        }
    }
    return n;
}

fn bodyLoraBytes(o: std.json.ObjectMap) u64 {
    const v = o.get("lora_paths") orelse return 0;
    if (v != .array) return 0;
    var n: u64 = 0;
    const io = std.Io.Threaded.global_single_threaded.io();
    for (v.array.items) |item| {
        if (item != .string or item.string.len == 0) continue;
        const f = std.Io.Dir.openFileAbsolute(io, item.string, .{}) catch continue;
        const st = f.stat(io) catch {
            f.close(io);
            continue;
        };
        f.close(io);
        n += st.size;
    }
    return n;
}

/// Same working set as `upscaler.workingSetBytes` (config.zig cannot import it).
fn upscaleWorkingSet(lat_h: u32, lat_w: u32, latent_t: u32) u64 {
    const w: u64 = 364 << 20;
    const frames: u64 = @min(@as(u64, latent_t), 32 + 48);
    const feat = frames * 640 * @as(u64, lat_h) * lat_w * 2;
    return w + feat * 6;
}

/// A reference set's own bill: the DiT rows its blocks add, and the read phase that encodes them.
pub const RefBill = struct {
    rows: u64 = 0,
    encode: stream_budget.RefEncode = .{},
};

/// Bytes a base64 payload decodes to, without decoding it: padding only appears on a whole 4-character
/// group, so anything left over is a trailing partial group.
fn base64Bytes(text: []const u8) u64 {
    const whole: u64 = text.len / 4 * 3;
    const rem: u64 = text.len % 4;
    const extra: u64 = if (rem >= 2) rem - 1 else 0;
    var pad: u64 = 0;
    while (pad < 2 and pad < text.len and text[text.len - 1 - pad] == '=') pad += 1;
    return whole + extra -| pad;
}

/// The head of a base64 payload, decoded: an image's own size header, or a WAV's `fmt ` chunk. A
/// JPEG's SOF marker sits behind its EXIF block, which a phone camera fills with a thumbnail, so
/// this reads far more than a PNG's 24-byte IHDR needs.
fn base64Head(text: []const u8, buf: []u8) ?[]const u8 {
    const chars = @min(text.len - text.len % 4, (buf.len / 3) * 4);
    if (chars == 0) return null;
    const out = buf[0 .. chars / 4 * 3];
    std.base64.standard.Decoder.decode(out, text[0..chars]) catch return null;
    return out;
}

/// An image payload's own pixel size, from the head of its base64 body.
fn refImageHeadSizeOf(text: []const u8) ?h3.Canvas {
    var buf: [256 << 10]u8 = undefined;
    const head = base64Head(text, &buf) orelse return null;
    return imageHeadSize(head);
}

/// The largest side a reference payload's own header may claim: the canvas arithmetic downstream
/// (`adaptCanvas`, `snap32`) takes a pixel extent, not a claim.
const MAX_HEAD_EXTENT: u32 = 65535;

/// An image payload's own pixel size from its header — PNG, JPEG or WebP, the three `job.imageUpload`
/// accepts. `null` for anything else, and for a JPEG whose SOF marker sits past `base64Head`'s window.
fn imageHeadSize(bytes: []const u8) ?h3.Canvas {
    const size: ?h3.Canvas = if (bytes.len >= 24 and std.mem.eql(u8, bytes[0..8], &[_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A }) and std.mem.eql(u8, bytes[12..16], "IHDR"))
        .{ .w = std.mem.readInt(u32, bytes[16..20], .big), .h = std.mem.readInt(u32, bytes[20..24], .big) }
    else if (bytes.len >= 4 and bytes[0] == 0xFF and bytes[1] == 0xD8)
        jpegHeadSize(bytes)
    else if (bytes.len >= 32 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "WEBP"))
        webpHeadSize(bytes)
    else
        null;
    const sz = size orelse return null;
    if (sz.w == 0 or sz.h == 0 or sz.w > MAX_HEAD_EXTENT or sz.h > MAX_HEAD_EXTENT) return null;
    return sz;
}

fn jpegHeadSize(bytes: []const u8) ?h3.Canvas {
    var pos: usize = 2;
    while (pos + 4 <= bytes.len) {
        if (bytes[pos] != 0xFF) {
            pos += 1;
            continue;
        }
        const marker = bytes[pos + 1];
        if (marker == 0xFF) {
            pos += 1;
            continue;
        }
        // Standalone markers carry no length; SOF0..SOF15 (less DHT, JPG, DAC) carries the size.
        if (marker == 0xD8 or marker == 0x01 or (marker >= 0xD0 and marker <= 0xD7)) {
            pos += 2;
            continue;
        }
        if (marker == 0xD9 or marker == 0xDA) return null;
        const size: usize = std.mem.readInt(u16, bytes[pos + 2 ..][0..2], .big);
        if (size < 2) return null;
        if ((marker >= 0xC0 and marker <= 0xCF) and marker != 0xC4 and marker != 0xC8 and marker != 0xCC) {
            if (pos + 9 > bytes.len) return null;
            const h = std.mem.readInt(u16, bytes[pos + 5 ..][0..2], .big);
            const w = std.mem.readInt(u16, bytes[pos + 7 ..][0..2], .big);
            return if (w == 0 or h == 0) null else .{ .w = w, .h = h };
        }
        pos += 2 + size;
    }
    return null;
}

fn webpHeadSize(bytes: []const u8) ?h3.Canvas {
    const kind = bytes[12..16];
    if (std.mem.eql(u8, kind, "VP8X") and bytes.len >= 30) {
        const w = @as(u32, bytes[24]) | (@as(u32, bytes[25]) << 8) | (@as(u32, bytes[26]) << 16);
        const h = @as(u32, bytes[27]) | (@as(u32, bytes[28]) << 8) | (@as(u32, bytes[29]) << 16);
        return if (w == 0 or h == 0) null else .{ .w = w + 1, .h = h + 1 };
    }
    if (std.mem.eql(u8, kind, "VP8 ") and bytes.len >= 30) {
        if (!(bytes[23] == 0x9D and bytes[24] == 0x01 and bytes[25] == 0x2A)) return null;
        const w = std.mem.readInt(u16, bytes[26..28], .little) & 0x3FFF;
        const h = std.mem.readInt(u16, bytes[28..30], .little) & 0x3FFF;
        return if (w == 0 or h == 0) null else .{ .w = w, .h = h };
    }
    // VP8L: a signature byte, then 14 bits of (width - 1) and 14 of (height - 1).
    if (std.mem.eql(u8, kind, "VP8L") and bytes.len >= 25 and bytes[20] == 0x2F) {
        const b = std.mem.readInt(u32, bytes[21..25], .little);
        return .{ .w = (b & 0x3FFF) + 1, .h = ((b >> 14) & 0x3FFF) + 1 };
    }
    return null;
}

/// 32 kHz sample frames a WAV payload becomes — the arithmetic `wav32kStereo` runs (decode, stereo,
/// linear resample) from the `fmt ` chunk and the payload's decoded length, without the samples. A
/// data chunk shorter than the payload is priced whole, so this is a ceiling.
fn refWavFrames32k(text: []const u8) ?u32 {
    var buf: [4 << 10]u8 = undefined;
    const head = base64Head(text, &buf) orelse return null;
    if (head.len < 44 or !std.mem.eql(u8, head[0..4], "RIFF") or !std.mem.eql(u8, head[8..12], "WAVE")) return null;
    var rate: u32 = 0;
    var channels: u16 = 0;
    var bits: u16 = 0;
    var data_at: ?u64 = null;
    var pos: usize = 12;
    while (pos + 8 <= head.len) {
        const id = head[pos .. pos + 4];
        const size: usize = std.mem.readInt(u32, head[pos + 4 ..][0..4], .little);
        const body = pos + 8;
        if (std.mem.eql(u8, id, "fmt ") and body + 16 <= head.len) {
            // `wav.decode` keeps scanning and takes the LAST `fmt ` it meets; a header that repeats
            // one is not a ceiling this bill can read, so it is not a payload it prices.
            if (channels != 0) return null;
            channels = std.mem.readInt(u16, head[body + 2 ..][0..2], .little);
            rate = std.mem.readInt(u32, head[body + 4 ..][0..4], .little);
            bits = std.mem.readInt(u16, head[body + 14 ..][0..2], .little);
        } else if (std.mem.eql(u8, id, "data")) {
            // Recorded, not returned from: `wav.decode` keeps scanning, so a `fmt ` AFTER the audio data
            // still overrides the length this bill derived from the first one.
            data_at = data_at orelse body;
        }
        if (size == 0) break;
        pos = body + size + (size & 1);
    }
    const at = data_at orelse return null;
    if (channels == 0 or rate < 8000 or bits == 0) return null;
    const stride: u64 = @as(u64, channels) * (@as(u64, bits) / 8);
    if (stride == 0) return null;
    const frames_in = (base64Bytes(text) -| at) / stride;
    // `resampleLinear` floors this same product but keeps at least one frame, so a truncated payload
    // (fewer frames than its header implies) still bills the one frame the decoder hands back.
    const frames_out = @max(1, frames_in * h3.SAMPLE_RATE / rate);
    return @intCast(@min(frames_out, std.math.maxInt(u32)));
}

/// One `ref_mod_paths` file's meta, from its own header: a safetensors file opens with an 8-byte
/// little-endian header length, so its latent geometry is readable without loading a tensor.
fn refModMeta(a: std.mem.Allocator, path: []const u8, bytes: *u64) ?refmod_meta.Meta {
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return null;
    defer f.close(io);
    bytes.* = (f.stat(io) catch return null).size;
    var len_buf: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &len_buf, 0) catch return null) != 8) return null;
    const len = std.mem.readInt(u64, &len_buf, .little);
    if (len == 0 or len > 4 << 20) return null;
    const buf = a.alloc(u8, @intCast(len)) catch return null;
    defer a.free(buf);
    if ((f.readPositionalAll(io, buf, 8) catch return null) != buf.len) return null;
    return refmod_meta.metaFromHeader(a, buf) catch null;
}

/// The references a body asks for, as the generation path resolves them, WITHOUT decoding a
/// payload: sizes from each image's or frame's own header, audio lengths from the WAV header,
/// ref-mod geometry from each file's `refmod_meta`, and `encoded[i]` false where a ref-mod latent
/// already exists. `null` when a payload's header cannot be read — the bill must never guess low.
fn bodyRefs(
    a: std.mem.Allocator,
    o: std.json.ObjectMap,
    gen_w: u32,
    gen_h: u32,
    gen_frames: u32,
    refs: *std.ArrayList(h3.ResolvedRef),
    encoded: *std.ArrayList(bool),
    mod_total: *u64,
) !void {
    mod_total.* = 0;
    if (o.get("ref_mod_paths")) |v| if (v == .array) for (v.array.items) |item| {
        if (item != .string) return error.UnpriceableRef;
        var mod_bytes: u64 = 0;
        const meta = refModMeta(a, item.string, &mod_bytes) orelse return error.UnpriceableRef;
        try refs.append(a, meta.toResolvedRef(0, 0));
        try encoded.append(a, false);
        // A RefMod is mapped whole before any streamed weight loads; its own bytes bound its tensors.
        mod_total.* +|= mod_bytes;
    };
    const mode: h3.RefImageSizing = if (o.get("ref_image_size")) |m|
        (if (m == .string and std.mem.eql(u8, m.string, "max")) .max else .match)
    else
        .match;
    if (o.get("ref_images")) |v| if (v == .array) for (v.array.items) |item| {
        if (item != .string) return error.UnpriceableRef;
        const src = refImageHeadSizeOf(item.string) orelse return error.UnpriceableRef;
        const c = h3.refImageCanvas(src.w, src.h, gen_w, gen_h, mode);
        try refs.append(a, .{
            .kind = .image,
            .ordinal = 0,
            .src_index = 0,
            .canvas = c,
            .latent_h = c.h / h3.VAE_SPATIAL,
            .latent_w = c.w / h3.VAE_SPATIAL,
        });
        try encoded.append(a, true);
    };
    if (o.get("ref_videos")) |v| if (v == .array) for (v.array.items) |item| {
        if (item != .object) return error.UnpriceableRef;
        const frames = item.object.get("frames") orelse return error.UnpriceableRef;
        if (frames != .array or frames.array.items.len == 0) return error.UnpriceableRef;
        const first = frames.array.items[0];
        if (first != .string) return error.UnpriceableRef;
        const src = refImageHeadSizeOf(first.string) orelse return error.UnpriceableRef;
        // A reference longer than the generation is cut before it snaps to the ladder: the output
        // cannot reach it (`h3.resolveRefs`).
        const n = @min(@as(u32, @intCast(frames.array.items.len)), gen_frames);
        const aligned = h3.alignRefFrameCount(n);
        if (aligned == 0) return error.UnpriceableRef;
        var audio_t: u32 = 0;
        if (item.object.get("audio")) |au| if (au == .string and au.string.len > 0) {
            audio_t = h3.audioLatentFrames(refWavFrames32k(au.string) orelse return error.UnpriceableRef);
        };
        const c = h3.refVideoCanvas(src.w, src.h);
        try refs.append(a, .{
            .kind = .video,
            .ordinal = 0,
            .src_index = 0,
            .canvas = c,
            .frames = aligned,
            .latent_t = h3.videoLatentT(aligned),
            .latent_h = c.h / h3.VAE_SPATIAL,
            .latent_w = c.w / h3.VAE_SPATIAL,
            .audio_t = audio_t,
        });
        try encoded.append(a, true);
    };
    if (o.get("ref_audios")) |v| if (v == .array) for (v.array.items) |item| {
        if (item != .string) return error.UnpriceableRef;
        const samples = refWavFrames32k(item.string) orelse return error.UnpriceableRef;
        try refs.append(a, .{ .kind = .audio, .ordinal = 0, .src_index = 0, .audio_t = h3.audioLatentFrames(samples) });
        try encoded.append(a, true);
    };
}

/// The read phase a resolved reference set costs (`stream_budget.RefEncode`): the VAE file and the
/// largest single reference's transient, the vision tower over its grid, and the audio VAE over the
/// longest clip. `encoded[i]` false = a ref-mod latent, which is already on disk: rows only.
pub fn refEncode(
    refs: []const h3.ResolvedRef,
    encoded: []const bool,
    video_vae_bytes: u64,
    audio_vae_bytes: u64,
) !stream_budget.RefEncode {
    var out: stream_budget.RefEncode = .{};
    var worst: u64 = 0;
    for (refs, encoded) |r, live| {
        if (!live) continue;
        // A reference that must be encoded opens a VAE; a pack that cannot show its size cannot be
        // priced, and the caller refuses by name rather than billing the encode as nothing.
        if ((r.kind != .audio and video_vae_bytes == 0) or (r.audio_t > 0 and audio_vae_bytes == 0))
            return error.MissingVae;
        // A reference video's soundtrack is encoded through the SAME audio VAE as a standalone clip.
        if (r.audio_t > 0) {
            out.audio_vae_bytes = @max(out.audio_vae_bytes, audio_vae_bytes);
            out.audio_frames = @max(out.audio_frames, @as(u64, r.audio_t) * (h3.SAMPLE_RATE / h3.AUDIO_LATENT_FPS));
        }
        if (r.kind == .audio) continue;
        const px = @as(u64, r.canvas.w) * @as(u64, r.canvas.h);
        const frames: u64 = if (r.kind == .image) 1 else @max(@as(u64, r.frames), 1);
        // A still is one frame through the conv; a video is repeat-padded to whole clips, so its f32
        // working set is the clip it read plus the padded one, and its conv pass is a whole clip.
        const video = frames > 1;
        const padded = if (video) (frames + stream_budget.VAE_CLIP_FRAMES - 1) / stream_budget.VAE_CLIP_FRAMES * stream_budget.VAE_CLIP_FRAMES else frames;
        // The tower sees the QWEN canvas (`vision.zig` `fitCanvas` of the VAE one): a still holds one
        // block, a video one block per `qwenFrameStride` frames.
        const fit = vision.fitCanvas(r.canvas.h, r.canvas.w);
        const fit_px = @as(u64, fit.h) * @as(u64, fit.w);
        const fit_frames = if (video) h3.qwenSampledFrames(@intCast(frames)) else 1;
        // Every reference's own pixels stay resident: the DiT canvas and the tower canvas, both bf16.
        out.pixels_bytes +|= px * frames * 3 * 2 + fit_px * fit_frames * 3 * 2;
        // The tower reads one block per 2 sampled frames and merges 2x2 patches, so each block contributes
        // `patches / 4` tokens, its delimiters and its own timestamp label; a still is one block of its
        // padded pair. Every block's tokens ride the presentation, so the count follows the CLIP's length.
        const patches = @as(u64, fit.h / vision.PATCH) * (fit.w / vision.PATCH);
        const blocks: u64 = if (video) (@as(u64, fit_frames) + 1) / 2 else 1;
        out.presentation_rows +|= blocks * (patches / (vision.MERGE * vision.MERGE) + VISION_BLOCK_ROWS) + REF_LABEL_ROWS;
        out.vision_rows = @max(out.vision_rows, patches);
        const cand: stream_budget.RefEncode = .{
            .vae_bytes = video_vae_bytes,
            .pixels_bytes = px * frames * 3 * 2,
            .f32_bytes = px * (frames + padded) * 3 * 4,
            .clip_frames = if (video) stream_budget.VAE_CLIP_FRAMES else @as(u32, 1),
            .canvas_px = px,
        };
        const transient = try stream_budget.refTransient(cand);
        if (transient > worst) {
            worst = transient;
            out.vae_bytes = cand.vae_bytes;
            out.f32_bytes = cand.f32_bytes;
            out.clip_frames = cand.clip_frames;
            out.canvas_px = cand.canvas_px;
        }
    }
    return out;
}

/// Tokens one vision block adds around its merged patches: the vision delimiters plus the timestamp label
/// that announces the block (`addLabel` before every block of a sampled clip). An allowance, not arithmetic.
pub const VISION_BLOCK_ROWS: u64 = 10;

/// Tokens a reference's own labels and delimiters add to the presentation, on top of its vision tokens:
/// the text encoder's real sequence, and so its mask and its DiT text segment, are that much longer than
/// the prompt alone. An allowance, not arithmetic — one render at the ceiling confirms it is not low.
pub const REF_LABEL_ROWS: u64 = 64;

/// What a request's reference inputs add to the streamed bill, from the BODY alone: the rows
/// `geometry.refCondRows` gives the same blocks the live path builds, and the read phase above.
/// Zero when the body carries no reference; `error.UnpriceableRef` when a payload's own header
/// cannot be read, which the caller must price as unknown rather than as nothing.
pub fn refBill(a: std.mem.Allocator, dir: *const abi.PackDir, o: std.json.ObjectMap, gen_w: u32, gen_h: u32, gen_frames: u32) !RefBill {
    var refs: std.ArrayList(h3.ResolvedRef) = .empty;
    defer refs.deinit(a);
    var encoded: std.ArrayList(bool) = .empty;
    defer encoded.deinit(a);
    var mod_bytes: u64 = 0;
    try bodyRefs(a, o, gen_w, gen_h, gen_frames, &refs, &encoded, &mod_bytes);
    if (refs.items.len == 0) return .{};
    var blocks: [h3.MAX_REF_TOTAL]h3.RefBlock = undefined;
    if (refs.items.len > blocks.len) return error.UnpriceableRef;
    for (refs.items, 0..) |r, i| blocks[i] = h3.refBlockFor(r);
    return .{
        .rows = h3.refCondRows(blocks[0..refs.items.len]),
        .encode = blk: {
            var e = try refEncode(refs.items, encoded.items, dir.fileBytes("video_vae.safetensors"), dir.fileBytes("audio_vae.safetensors"));
            e.mod_bytes = mod_bytes;
            break :blk e;
        },
    };
}

/// The scheduler and inference thread use the same header-derived phase calculation.
pub fn streamingBudget(dir: *const abi.PackDir, request: stream_budget.Request) !stream_budget.Estimate {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    return stream_budget.fromPack(arena.allocator(), dir, request);
}

/// Bytes the whole-file latent sidecars a request pins occupy: each is loaded and evaluated before the
/// DiT is planned, and a sidecar may carry more frames than the window holds. A path that cannot be
/// stat'ed bills nothing here and fails its own load by name.
pub fn sidecarBytes(o: std.json.ObjectMap) u64 {
    var n: u64 = 0;
    for ([_][]const u8{ "latent_init_path", "latent_prefix_path", "latent_suffix_path" }) |key| {
        const v = o.get(key) orelse continue;
        if (v != .string) continue;
        n +|= fileBytesAt(v.string);
    }
    return n;
}

fn fileBytesAt(path: []const u8) u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return 0;
    defer f.close(io);
    return (f.stat(io) catch return 0).size;
}

/// The streamed estimate's sequence rows: the target's own, the reference condition rows every step
/// carries, and the prompt's ceiling rows (a streamed request is refused above
/// `MAX_STREAM_PROMPT_TOKENS`). A total that cannot be held is billed as unknown, never wrapped.
fn billRows(target_rows: u64, ref_rows: u64) u64 {
    const with_refs = std.math.add(u64, target_rows, ref_rows) catch return std.math.maxInt(u64);
    return std.math.add(u64, with_refs, h3.MAX_STREAM_PROMPT_TOKENS) catch std.math.maxInt(u64);
}

/// The memory a streamed render holds beyond its arrays, from the machine snapshot the step reads too:
/// MLX's pool cap follows the same RAM figure the engine applied its cap from (`sdk/util/ram.zig`).
pub fn workingBytes(m: *const abi.Machine) u64 {
    return sdk_ram.streamWorkingBytes(env.span(.MLX_SERVE_CACHE_LIMIT), m.ram_total);
}

/// The streamed preflight: what the read phase and the per-block streaming hold, plus the fast
/// recipe's broadcast cache. Any other body reserves nothing (the step refuses a canvas that does not fit).
fn streamedBill(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) u64 {
    if (body.len == 0) return 0;
    var cfg_buf: [1 << 20]u8 = undefined;
    var why: abi.Verdict = .{};
    const cfg_json = dir.readFile("config.json", &cfg_buf, &why) orelse return 0;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = geometry(a, cfg_json) catch return 0;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body.slice(), .{}) catch return 0;
    defer parsed.deinit();
    if (parsed.value != .object) return 0;
    const o = parsed.value.object;
    if (!bodyFlag(o, "dit_streaming")) return 0;
    const width = bodyU32(o, "width", 256);
    const height = bodyU32(o, "height", 256);
    const frames = bodyU32(o, "num_frames", 56);
    const turbo = bodyFlag(o, "turbo");
    const audio_only = bodyFlag(o, "audio_only");
    const fast: ?bool = if (o.get("fast")) |v| (if (v == .bool) v.bool else null) else null;
    // Execution treats audio-only as distilled: it runs the fixed nine-point audio schedule and
    // switches the fast cache off. Billing the un-distilled recipe refuses requests that fit.
    const speed = h3.resolveSpeed(fast, turbo or audio_only);
    const bcast_row: u64 = if (speed.bcast_k > 0) @as(u64, g.dit.num_layers) * g.dit.hidden_size * 2 else 0;
    const shape = h3.temporalShape(frames);
    // References are priced from the body's own payload headers (`refBill`): their DiT rows ride
    // every step, and reading them opens a VAE. The prompt's ceiling rows ARE priced: a streamed
    // request is refused above MAX_STREAM_PROMPT_TOKENS tokens, so this is the most it can add.
    // A payload whose header cannot be read is billed as unknown (maxInt), never as nothing.
    const refs = refBill(a, dir, o, width, height, shape.frame_count) catch return std.math.maxInt(u64);
    const rows = billRows(requestRows(width, height, shape.frame_count, bodyKeyframeCount(o)), refs.rows);
    var steps = std.math.clamp(bodyU32(o, "steps", if (turbo) 4 else 30), 1, 100);
    if (o.get("refine_sigmas")) |v| {
        if (v == .array and v.array.items.len > 1) steps = @max(steps, @as(u32, @intCast(v.array.items.len - 1)));
    }
    // Audio-only IGNORES 'steps' and 'fast': the execution path snaps to AUDIO_ONLY_STEPS.
    if (audio_only) steps = h3.AUDIO_ONLY_STEPS;
    var lora = dir.fileBytes("turbo_lora.safetensors");
    if (!turbo) lora = 0;
    lora += bodyLoraBytes(o);
    const up = std.math.add(u64, if (o.get("latent_upscale") != null) upscaleWorkingSet(height / h3.VAE_SPATIAL, width / h3.VAE_SPATIAL, shape.latent_t) else 0, sidecarBytes(o)) catch return std.math.maxInt(u64);
    const estimate = streamingBudget(dir, .{ .num_layers = g.dit.num_layers, .hidden_size = g.dit.hidden_size, .steps = steps, .rows = rows, .width = width, .height = height, .frames = shape.frame_count, .lora_bytes = lora, .bcast_row_bytes = bcast_row, .auxiliary_bytes = up, .te = stream_budget.teDims(g.te), .refs = refs.encode, .working_bytes = workingBytes(m) }) catch return std.math.maxInt(u64);
    return estimate.reserve_bytes;
}

test "billRequest: dit_streaming fast bills the broadcast cache above turbo" {
    const Cfg = struct {
        fn exists(_: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
            const n = rel.slice();
            return std.mem.eql(u8, n, "config.json") or std.mem.endsWith(u8, n, ".safetensors");
        }
        fn read(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (!std.mem.eql(u8, rel.slice(), "config.json")) return abi.Verdict.refuse(.failed, "missing");
            const src = "{}";
            if (src.len > cap) return abi.Verdict.refuse(.too_large, "config");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn header(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            const src = if (std.mem.eql(u8, rel.slice(), "text_encoder.safetensors")) "{}" else
                \\{"blocks.0.attn.qkv_proj.weight":{"data_offsets":[0,2147483648]},"blocks.1.attn.qkv_proj.weight":{"data_offsets":[2147483648,4294967296]},"blocks.2.attn.qkv_proj.weight":{"data_offsets":[4294967296,6442450944]}}
            ;
            if (src.len > cap) return .refuse(.too_large, "header");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn list(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (rel.slice().len != 0) return abi.Verdict.refuse(.failed, "no folder");
            const names = "transformer.safetensors\x00text_encoder.safetensors\x00video_vae.safetensors\x00audio_vae.safetensors\x00";
            if (names.len > cap) return abi.Verdict.refuse(.too_large, "list");
            @memcpy(buf[0..names.len], names);
            len.* = names.len;
            return .ok;
        }
        fn fileBytes(_: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
            const n = rel.slice();
            if (std.mem.eql(u8, n, "transformer.safetensors")) return 30 << 30;
            if (std.mem.eql(u8, n, "text_encoder.safetensors")) return 20 << 30;
            if (std.mem.eql(u8, n, "video_vae.safetensors")) return 4 << 30;
            if (std.mem.eql(u8, n, "audio_vae.safetensors")) return 1 << 30;
            return 0;
        }
    };
    const dir: abi.PackDir = .{
        .ctx = null,
        .exists = Cfg.exists,
        .read = Cfg.read,
        .safetensors_header = Cfg.header,
        .list = Cfg.list,
        .file_bytes = Cfg.fileBytes,
    };
    const machine: abi.Machine = .{};
    const fast = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864,"height":480,"num_frames":56}
    ));
    const turbo = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"turbo":true,"width":864,"height":480,"num_frames":56}
    ));
    const plain = billRequest(&dir, &machine, abi.Str.of(
        \\{"width":864,"height":480,"num_frames":56}
    ));
    try std.testing.expect(fast > turbo);
    try std.testing.expect(fast > 0 and turbo > 0);
    try std.testing.expectEqual(@as(u64, 0), plain);
    const keyed = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864,"height":480,"num_frames":56,"first_frame_image":"x"}
    ));
    const junk_ref = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864,"height":480,"num_frames":56,"ref_images":["a"]}
    ));
    const up = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864,"height":480,"num_frames":56,"latent_upscale":{"factor":2}}
    ));
    try std.testing.expect(keyed > fast);
    // A reference payload whose own header cannot be read is billed as UNKNOWN, never as nothing: a
    // reserve that guessed low would let the job past admission and into an uncatchable OOM.
    try std.testing.expectEqual(std.math.maxInt(u64), junk_ref);
    const png_ref = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864,"height":480,"num_frames":56,"ref_images":["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mMQEREBAAB8AD2sffR3AAAAAElFTkSuQmCC"]}
    ));
    try std.testing.expect(png_ref > fast);
    try std.testing.expect(up > fast);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = try geometry(arena.allocator(), "{}");
    const speed = h3.resolveSpeed(true, false);
    const bcast: u64 = if (speed.bcast_k > 0) @as(u64, g.dit.num_layers) * g.dit.hidden_size * 2 else 0;
    const shape = h3.temporalShape(56);
    const rows = requestRows(864, 480, shape.frame_count, 0);
    // The bill carries the prompt's ceiling rows on top of the canvas rows.
    const preflight = try streamingBudget(&dir, .{ .num_layers = g.dit.num_layers, .hidden_size = g.dit.hidden_size, .rows = rows + h3.MAX_STREAM_PROMPT_TOKENS, .width = 864, .height = 480, .frames = shape.frame_count, .bcast_row_bytes = bcast, .working_bytes = workingBytes(&machine) });
    try std.testing.expectEqual(preflight.reserve_bytes, fast);
    const fractional = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864.5,"height":480,"num_frames":56}
    ));
    const huge = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":1e100,"height":480,"num_frames":56}
    ));
    const clamped = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":5000000000,"height":480,"num_frames":56}
    ));
    try std.testing.expect(fractional != fast);
    try std.testing.expectEqual(fractional, huge);
    try std.testing.expect(clamped != fast);
}

test "billRequest: an audio-only request is billed at the nine-step distilled recipe execution runs" {
    // Same fake streamed pack as above: the headers price, the payloads are never read.
    const Cfg = struct {
        fn exists(_: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
            const n = rel.slice();
            return std.mem.eql(u8, n, "config.json") or std.mem.endsWith(u8, n, ".safetensors");
        }
        fn read(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (!std.mem.eql(u8, rel.slice(), "config.json")) return abi.Verdict.refuse(.failed, "missing");
            const src = "{}";
            if (src.len > cap) return abi.Verdict.refuse(.too_large, "config");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn header(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            const src = if (std.mem.eql(u8, rel.slice(), "text_encoder.safetensors")) "{}" else
                \\{"blocks.0.attn.qkv_proj.weight":{"data_offsets":[0,2147483648]},"blocks.1.attn.qkv_proj.weight":{"data_offsets":[2147483648,4294967296]},"blocks.2.attn.qkv_proj.weight":{"data_offsets":[4294967296,6442450944]}}
            ;
            if (src.len > cap) return .refuse(.too_large, "header");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn list(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (rel.slice().len != 0) return abi.Verdict.refuse(.failed, "no folder");
            const names = "transformer.safetensors\x00text_encoder.safetensors\x00video_vae.safetensors\x00audio_vae.safetensors\x00";
            if (names.len > cap) return abi.Verdict.refuse(.too_large, "list");
            @memcpy(buf[0..names.len], names);
            len.* = names.len;
            return .ok;
        }
        fn fileBytes(_: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
            const n = rel.slice();
            if (std.mem.eql(u8, n, "transformer.safetensors")) return 30 << 30;
            if (std.mem.eql(u8, n, "text_encoder.safetensors")) return 20 << 30;
            if (std.mem.eql(u8, n, "video_vae.safetensors")) return 4 << 30;
            if (std.mem.eql(u8, n, "audio_vae.safetensors")) return 1 << 30;
            return 0;
        }
    };
    const dir: abi.PackDir = .{
        .ctx = null,
        .exists = Cfg.exists,
        .read = Cfg.read,
        .safetensors_header = Cfg.header,
        .list = Cfg.list,
        .file_bytes = Cfg.fileBytes,
    };
    const machine: abi.Machine = .{};
    // Execution snaps audio-only to AUDIO_ONLY_STEPS and treats it as distilled, so the fast
    // broadcast cache is off. Billing must price that same recipe, not 30 steps with the cache.
    const audio = billRequest(&dir, &machine, .of("{\"dit_streaming\":true,\"audio_only\":true,\"width\":864,\"height\":480,\"num_frames\":56}"));
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = try geometry(arena.allocator(), "{}");
    const shape = h3.temporalShape(56);
    const rows = requestRows(864, 480, shape.frame_count, 0);
    const executed = try streamingBudget(&dir, .{
        .num_layers = g.dit.num_layers,
        .hidden_size = g.dit.hidden_size,
        .steps = h3.AUDIO_ONLY_STEPS,
        .rows = rows + h3.MAX_STREAM_PROMPT_TOKENS,
        .width = 864,
        .height = 480,
        .frames = shape.frame_count,
        .working_bytes = workingBytes(&machine),
    });
    try std.testing.expectEqual(executed.reserve_bytes, audio);
    // And it stays under what an un-snapped 30-step fast request bills.
    try std.testing.expect(audio < billRequest(&dir, &machine, .of("{\"dit_streaming\":true,\"fast\":true,\"width\":864,\"height\":480,\"num_frames\":56}")));
}

test "billRequest: the streamed reserve prices the prompt rows the step accepts" {
    // The streamed step refuses a prompt longer than this many tokens, so the reserve has to
    // carry that many prompt rows (they live in the DiT sequence and its attention cache).
    const prompt_rows: u64 = 4096;
    const Cfg = struct {
        fn exists(_: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
            const n = rel.slice();
            return std.mem.eql(u8, n, "config.json") or std.mem.endsWith(u8, n, ".safetensors");
        }
        fn read(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (!std.mem.eql(u8, rel.slice(), "config.json")) return abi.Verdict.refuse(.failed, "missing");
            const src = "{}";
            if (src.len > cap) return abi.Verdict.refuse(.too_large, "config");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn header(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            const src = if (std.mem.eql(u8, rel.slice(), "text_encoder.safetensors")) "{}" else
                \\{"blocks.0.attn.qkv_proj.weight":{"data_offsets":[0,2147483648]},"blocks.1.attn.qkv_proj.weight":{"data_offsets":[2147483648,4294967296]},"blocks.2.attn.qkv_proj.weight":{"data_offsets":[4294967296,6442450944]}}
            ;
            if (src.len > cap) return .refuse(.too_large, "header");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn list(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (rel.slice().len != 0) return abi.Verdict.refuse(.failed, "no folder");
            const names = "transformer.safetensors\x00text_encoder.safetensors\x00video_vae.safetensors\x00audio_vae.safetensors\x00";
            if (names.len > cap) return abi.Verdict.refuse(.too_large, "list");
            @memcpy(buf[0..names.len], names);
            len.* = names.len;
            return .ok;
        }
        fn fileBytes(_: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
            const n = rel.slice();
            if (std.mem.eql(u8, n, "transformer.safetensors")) return 30 << 30;
            if (std.mem.eql(u8, n, "text_encoder.safetensors")) return 20 << 30;
            if (std.mem.eql(u8, n, "video_vae.safetensors")) return 4 << 30;
            if (std.mem.eql(u8, n, "audio_vae.safetensors")) return 1 << 30;
            return 0;
        }
    };
    const dir: abi.PackDir = .{
        .ctx = null,
        .exists = Cfg.exists,
        .read = Cfg.read,
        .safetensors_header = Cfg.header,
        .list = Cfg.list,
        .file_bytes = Cfg.fileBytes,
    };
    const machine: abi.Machine = .{};
    const bill = billRequest(&dir, &machine, .of("{\"dit_streaming\":true,\"fast\":true,\"width\":864,\"height\":480,\"num_frames\":56}"));
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = try geometry(arena.allocator(), "{}");
    const bcast: u64 = @as(u64, g.dit.num_layers) * g.dit.hidden_size * 2;
    const shape = h3.temporalShape(56);
    const priced = try streamingBudget(&dir, .{
        .num_layers = g.dit.num_layers,
        .hidden_size = g.dit.hidden_size,
        .rows = requestRows(864, 480, shape.frame_count, 0) + prompt_rows,
        .width = 864,
        .height = 480,
        .frames = shape.frame_count,
        .bcast_row_bytes = bcast,
        .working_bytes = workingBytes(&machine),
    });
    try std.testing.expectEqual(priced.reserve_bytes, bill);
    // The prompt rows are not free: dropping them under-prices the denoise pass.
    const without = try streamingBudget(&dir, .{
        .num_layers = g.dit.num_layers,
        .hidden_size = g.dit.hidden_size,
        .rows = requestRows(864, 480, shape.frame_count, 0),
        .width = 864,
        .height = 480,
        .frames = shape.frame_count,
        .bcast_row_bytes = bcast,
        .working_bytes = workingBytes(&machine),
    });
    try std.testing.expect(without.reserve_bytes < bill);
}

test "billRequest: unreadable streamed headers never publish an unpriced reserve" {
    const fixture = @import("../../sdk/testing/fixture.zig");
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{}" }} };
    const dir = mem.packDir();
    const machine: abi.Machine = .{};
    try std.testing.expectEqual(std.math.maxInt(u64), billRequest(&dir, &machine, .of("{\"dit_streaming\":true}")));
}

test "h3 staged-residency peak bills the BIGGEST stage, never a sum of disjoint ones" {
    const GB: u64 = 1024 * 1024 * 1024;
    const act = REQUEST_BASE_BYTES;
    // Three disjoint stages: the TE is freed before the DiT loads, the DiT is
    // freed before the VAEs load. Billing any two together refuses a Mac that
    // would work — the VAEs used to be added to the DiT term.
    try std.testing.expectEqual(35 * GB + act, peakBytes(28 * GB, 35 * GB, 5 * GB, 1 * GB));
    // The two VAEs DO coexist (the video decoder is still resident when the
    // audio one loads), so they are one stage.
    try std.testing.expectEqual(9 * GB + act, peakBytes(4 * GB, 3 * GB, 5 * GB, 4 * GB));
    // The TE stage carries no generation transients — one forward over a few
    // hundred prompt rows. Adding them to it is what refused the 8-bit pack.
    try std.testing.expectEqual(48 * GB, peakBytes(48 * GB, 35 * GB, 5 * GB, 1 * GB));
    // All-unknown must stay 0: the preflight treats 0 as "unknown, never block".
    try std.testing.expectEqual(@as(u64, 0), peakBytes(0, 0, 0, 0));

    // The real 8-bit pack on a 48 GB Mac (auto cap 29.95 GiB): 26.28 TE,
    // 32.83 DiT + 0.73 turbo, 4.85 + 0.56 VAEs. Measured process peak 26 GB.
    const MB: u64 = 1024 * 1024;
    const real = peakBytes(
        26_910 * MB,
        ditResidentBytes(33_618 * MB, true) + 747 * MB,
        4_966 * MB,
        573 * MB,
    );
    try std.testing.expect(real < 29 * GB); // fits the 48 GB Mac's auto cap
    try std.testing.expect(real > 24 * GB); // and stays above the measured peak

    // The 4-bit pack's files: the text encoder is the biggest stage (measured 14.23 GB resident
    // vs the DiT's 11.44 at 832x480 x 22 frames), not the DiT plus a worst-case canvas.
    const te4: u64 = 15_804_791_921;
    try std.testing.expectEqual(te4, peakBytes(te4, ditResidentBytes(18_698_813_290, true) + 779_849_816, 5_207_808_496, 605_254_808));
}

test "streamingBudget: phase peak below full TE staged peak for 8-bit sizes" {
    const GB: u64 = 1 << 30;
    const f: stream_budget.Footprint = .{ .non_block_bytes = 14777059904, .adaln_bytes = 13858876416, .max_adaln_bytes = 276562944, .streamed_blocks = 50, .block_stream_bytes = 409436160, .te_layer_bytes = 518083072, .te_embed_bytes = 1555824640, .video_vae_bytes = 5207808496, .audio_vae_bytes = 605254808 };
    const e = try stream_budget.estimate(f, .{ .rows = 7071, .width = 864, .height = 480, .frames = 56, .steps = 6, .lora_bytes = 779849816 });
    try std.testing.expect(e.peak_bytes < peakBytes(26 * GB, ditResidentBytes(18 * GB, true), 5 * GB, GB));
    try std.testing.expect(e.peak_bytes < 12 * GB);
    try std.testing.expect(e.peak_bytes > 2 * GB);
}

test "h3 request rows: latent frames on the 32-pixel grid, stereo audio, one frame of rows per keyframe" {
    try std.testing.expectEqual(@as(u64, 12846), requestRows(768, 448, 124, 0)); // live: 12854 rows with 8 prompt tokens
    try std.testing.expectEqual(@as(u64, 37710), requestRows(1344, 768, 124, 0)); // live: 37719 with 9
    try std.testing.expectEqual(@as(u64, 12846 + 2 * 336), requestRows(768, 448, 124, 2));
}

test "h3 request bill stays above the measured peaks and refuses the canvas that died (#764)" {
    const GB: u64 = 1 << 30;
    const dit = ditResidentBytes(18_698_813_290, true); // the 4-bit FL2VA pack
    const lora: u64 = 779_849_816;
    const bcast: u64 = 50 * 5376 * 2;
    // Process peaks measured on an M5 Pro 48 GB at 124 frames.
    try std.testing.expect(dit + lora + activationBytes(37718, 0) >= 26 * GB); // 1344x768 turbo: 26 GB
    try std.testing.expect(dit + lora + activationBytes(37718, 0) < 28 * GB);
    try std.testing.expect(dit + activationBytes(19292, bcast) >= 28 * GB); // 960x544 fast recipe: 28 GB
    try std.testing.expect(dit + activationBytes(19292, bcast) < 31 * GB); // and a 48 GB Mac with 31.5 GB free still serves it
    // 1536x672 with two keyframes under the fast recipe died with 32.58 GB available.
    try std.testing.expect(dit + activationBytes(requestRows(1536, 672, 124, 2), bcast) > 33 * GB);
}

test "h3 residency is priced on the request's activations, so a warm set yields to a big canvas (#764)" {
    const GB: u64 = 1 << 30;
    const te: u64 = 15_804_791_921; // the 4-bit FL2VA pack's files
    const dit_file: u64 = 18_698_813_290;
    const vaes: u64 = 5_207_808_496 + 605_254_808;
    const lora: u64 = 779_849_816;
    const bcast: u64 = 50 * 5376 * 2;
    const margin = residentMargin(64 * GB);
    // A 64 GB Mac with 60 GB free keeps the set warm for a small turbo run...
    const small = residentBytes(te, dit_file, vaes, lora, activationBytes(requestRows(768, 448, 124, 0), 0));
    try std.testing.expect(keepResident(60 * GB, 0, small, margin));
    // ...and releases it for a 1344x768 fast-recipe request; the flat term kept it and the run OOMed.
    const big = residentBytes(te, dit_file, vaes, lora, activationBytes(requestRows(1344, 768, 124, 0), bcast));
    try std.testing.expect(!keepResident(60 * GB, 0, big, margin));
    try std.testing.expect(keepResident(60 * GB, 0, residentBytes(te, dit_file, vaes, lora, activationBytes(0, 0)), margin));
}

test "h3 DiT term sheds the AdaLN weights precompute frees — unless it is off" {
    const GB: u64 = 1024 * 1024 * 1024;
    // Measured: the 8-bit pack's 32.83 GiB transformer.safetensors settles at
    // 20.19 GiB resident once precomputeAdaln frees the 13B modulation
    // weights, so the file size over-bills the DiT by ~12 GiB.
    const eight_bit: u64 = 32 * GB;
    try std.testing.expect(ditResidentBytes(eight_bit, true) < eight_bit);
    try std.testing.expect(ditResidentBytes(eight_bit, true) >= 20 * GB);
    // A resident DiT never frees them, so the whole file stays
    // resident and billing the shed size would be an uncatchable OOM.
    try std.testing.expectEqual(eight_bit, ditResidentBytes(eight_bit, false));
}

test "h3 residency: keeps the whole set only while it fits, counting what the cache already holds" {
    const gb: u64 = 1024 * 1024 * 1024;
    const need = residentBytes(28 * gb, 35 * gb, 6 * gb, gb, 6 * gb);
    try std.testing.expectEqual(76 * gb, need); // te + dit + vaes + lora + the 6 GiB activation term
    const margin = 12 * gb;
    try std.testing.expect(keepResident(150 * gb, 0, need, margin)); // a big Mac
    try std.testing.expect(keepResident(88 * gb, 0, need, margin)); // exactly enough
    try std.testing.expect(!keepResident(80 * gb, 0, need, margin)); // 128 GB class with other models loaded
    // The cache's own bytes are available to the next request, or a resident set would evict itself.
    try std.testing.expect(keepResident(20 * gb, 70 * gb, need, margin));
    // An unknown size never claims residency.
    try std.testing.expect(!keepResident(500 * gb, 0, residentBytes(0, 35 * gb, 6 * gb, 0, 6 * gb), margin));
    try std.testing.expect(!keepResident(500 * gb, 0, residentBytes(28 * gb, 0, 6 * gb, 0, 6 * gb), margin));
}

test "h3 residency: free memory is the tighter of host RAM and the GPU working-set room" {
    const gb: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(100 * gb, availBytes(100 * gb, 192 * gb, 40 * gb)); // host binds
    try std.testing.expectEqual(30 * gb, availBytes(100 * gb, 192 * gb, 162 * gb)); // GPU room binds
    try std.testing.expectEqual(100 * gb, availBytes(100 * gb, 0, 40 * gb)); // no GPU limit known
    try std.testing.expectEqual(@as(u64, 0), availBytes(0, 192 * gb, 0)); // host unknown never keeps
    try std.testing.expectEqual(@as(u64, 0), availBytes(100 * gb, 192 * gb, 200 * gb)); // over the limit
}

test "refuseStagedCanvasBill: over budget refuses only without skip; dit==0 or avail==0 never refuses" {
    const gb: u64 = 1 << 30;
    try std.testing.expect(refuseStagedCanvasBill(1, 20 * gb, 10 * gb, false));
    try std.testing.expect(!refuseStagedCanvasBill(1, 20 * gb, 10 * gb, true));
    try std.testing.expect(!refuseStagedCanvasBill(1, 8 * gb, 10 * gb, false));
    try std.testing.expect(!refuseStagedCanvasBill(1, 8 * gb, 10 * gb, true));
    try std.testing.expect(!refuseStagedCanvasBill(0, 20 * gb, 10 * gb, false));
    try std.testing.expect(!refuseStagedCanvasBill(1, 20 * gb, 0, false));
}

test "canvasBill: unified memory bills DiT + activations; CUDA bills the DiT to RAM, activations to the GPU" {
    const gb: u64 = 1 << 30;
    const mac = canvasBill(12 * gb, 6 * gb, 20 * gb, 16 * gb, 1 * gb, false);
    try std.testing.expectEqual(18 * gb, mac.need);
    try std.testing.expectEqual(15 * gb, mac.avail);
    // 16 GB card, 21 GB RAM free: 832x480 x 124 frames (12 GB DiT, 6.4 GB rows) fits.
    const cuda = canvasBill(12 * gb, 6 * gb, 21 * gb, 16 * gb, 1 * gb, true);
    try std.testing.expectEqual(6 * gb, cuda.need);
    try std.testing.expectEqual(15 * gb, cuda.avail);
    // A DiT bigger than free RAM is what binds there.
    const ram = canvasBill(25 * gb, 6 * gb, 21 * gb, 16 * gb, 1 * gb, true);
    try std.testing.expect(ram.need > ram.avail);
}

test "h3 residency: the margin scales with RAM and never drops below 10 GiB" {
    const gb: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(10 * gb, residentMargin(64 * gb));
    try std.testing.expectEqual(16 * gb, residentMargin(256 * gb));
}

test "declaresTask reads the pack's own task list" {
    const a = std.testing.allocator;
    // The converter writes the partition's task list; ref2va and fl2va share
    // every geometry number, so the DiT file is the ONLY thing that differs and
    // this is the only way to tell an FL2VA pack from a REF2VA one.
    try std.testing.expect(declaresTask(a, "{\"model_type\":\"minimax_h3\",\"tasks\":[\"t2va\",\"ref2va\"]}", "ref2va"));
    try std.testing.expect(!declaresTask(a, "{\"model_type\":\"minimax_h3\",\"tasks\":[\"t2va\",\"fl2va\"]}", "ref2va"));
    // FastH3 Omni generates from references only: no t2va.
    try std.testing.expect(!declaresTask(a, "{\"model_type\":\"minimax_h3\",\"tasks\":[\"ref2va\"]}", "t2va"));
    try std.testing.expect(declaresTask(a, "{\"model_type\":\"minimax_h3\",\"tasks\":[\"t2va\",\"fl2va\"]}", "t2va"));
    // Absent / malformed / wrong-typed → NOT ref2va. A pack that cannot say it
    // supports references must not be handed them: it would generate happily
    // and ignore every one of them.
    try std.testing.expect(!declaresTask(a, "{\"model_type\":\"minimax_h3\"}", "ref2va"));
    try std.testing.expect(!declaresTask(a, "{\"tasks\":\"ref2va\"}", "ref2va"));
    try std.testing.expect(!declaresTask(a, "not json", "ref2va"));
    // A substring match on the whole file would pass on the README-ish text a
    // config can legally carry; only the task LIST counts.
    try std.testing.expect(!declaresTask(a, "{\"note\":\"ref2va\",\"tasks\":[\"t2va\",\"fl2va\"]}", "ref2va"));
}

test "h3 two-time packs: the schedule and gate come from config.json; a grid that cannot be sampled, a default past the grids or a PDD contract beside it is refused" {
    const a = std.testing.allocator;
    const good = "{\"two_time\":{\"gate\":0.25,\"default_steps\":2,\"sigma_grids\":{\"2\":[1.0,0.4,0.0],\"4\":[1,0.7,0.3,0.1,0]}}}";
    const g = try geometry(a, good);
    try std.testing.expectEqual(@as(f32, 0.25), g.dit.two_time_gate);
    try std.testing.expectEqualSlices(f64, &.{ 1.0, 0.4, 0.0 }, g.two_time.?.grid(2).?);
    try std.testing.expect(g.two_time.?.grid(3) == null);
    try std.testing.expect((try geometry(a, "{}")).two_time == null);
    for ([_][]const u8{
        "{\"two_time\":{\"gate\":0.25,\"default_steps\":6,\"sigma_grids\":{\"2\":[1.0,0.4,0.0]}}}",
        "{\"two_time\":{\"gate\":0.25,\"default_steps\":2,\"sigma_grids\":{\"2\":[1.0,0.4,0.1]}}}",
        "{\"two_time\":{\"gate\":0.25,\"default_steps\":2,\"sigma_grids\":{\"2\":[1.0,0.0,0.4]}}}",
        "{\"two_time\":{\"default_steps\":2,\"sigma_grids\":{\"2\":[1.0,0.4,0.0]}}}",
        "{\"two_time\":{\"gate\":0.25,\"default_steps\":4294967298,\"sigma_grids\":{\"2\":[1.0,0.4,0.0]}}}",
        "{\"pdd_steps\":32,\"pdd_step_indices\":[0,32],\"grid_max_t\":0.999,\"two_time\":{\"gate\":0.25,\"default_steps\":2,\"sigma_grids\":{\"2\":[1.0,0.4,0.0]}}}",
    }) |bad| try std.testing.expectError(error.BadPackConfig, geometry(a, bad));
}

test "h3 init_video bill: a request with a clip reserves its encode stage and the lift its headroom holds" {
    const GB: u64 = 1 << 30;
    const mem: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{.{ .name = "video_vae.safetensors", .bytes = "12345678" }} };
    const d = mem.packDir();
    const body = "{\"prompt\":\"a \\\"b\\\"\",\"width\":1344,\"height\":768,\"num_frames\":124,\"init_video\":{\"frames\":[\"iVBO\\/R\",\"x\"],\"audio\":\"UklG\"},\"init_step\":3}";
    const held = encodeHeldBytes(1344, 768, 124);
    // Room for the whole lift, for part of it (64 GB, 56 GB free, less the 10 GB margin), and for none of it.
    try std.testing.expectEqual(8 + held + 2 * h3.encodePassBytes(), billRequest(&d, &.{ .ram_total = 256 * GB, .ram_available = 240 * GB }, .of(body)));
    try std.testing.expectEqual(8 + held + (46 * GB - 8 - held), billRequest(&d, &.{ .ram_total = 64 * GB, .ram_available = 56 * GB }, .of(body)));
    try std.testing.expectEqual(8 + held, billRequest(&d, &.{ .ram_total = 36 * GB, .ram_available = 30 * GB }, .of(body)));
    // The GPU working set bounds the room like live RAM does.
    try std.testing.expectEqual(8 + held + (46 * GB - 8 - held), billRequest(&d, &.{ .ram_total = 64 * GB, .ram_available = 60 * GB, .gpu_working_set = 56 * GB }, .of(body)));
    // A small-RAM Mac, or RAM the host could not read, bills no pool lift: it never gets one.
    try std.testing.expectEqual(8 + held, billRequest(&d, &.{ .ram_total = 16 * GB, .ram_available = 15 * GB }, .of(body)));
    try std.testing.expectEqual(8 + held, billRequest(&d, &.{ .ram_total = 256 * GB }, .of(body)));
    const default_held = encodeHeldBytes(h3.DEFAULT_SIDE, h3.DEFAULT_SIDE, h3.DEFAULT_FRAMES);
    try std.testing.expectEqual(8 + default_held + 2 * h3.encodePassBytes(), billRequest(&d, &.{ .ram_total = 256 * GB, .ram_available = 240 * GB }, .of("{\"init_video\":{\"frames\":[]}}")));
    try std.testing.expectEqual(@as(u64, 0), billRequest(&d, &.{ .ram_total = 256 * GB, .ram_available = 240 * GB }, .of("{\"width\":1344,\"init_video\":null}")));
    try std.testing.expectEqual(@as(u64, 0), billRequest(&d, &.{ .ram_total = 256 * GB, .ram_available = 240 * GB }, .of("{\"width\":1344,\"height\":768}")));
}

test "h3 init_video encode stage outweighs a small canvas's DiT stage and stays above the measured peak" {
    const GB: u64 = 1 << 30;
    // The HyperFlow Flash REF2VA 8-bit pack: a two-time DiT keeps its whole file and runs no attention cache.
    const vae: u64 = 5_207_808_496;
    const dit = ditResidentBytes(14_971_410_087, false);
    try std.testing.expect(vae + encodeHeldBytes(256, 256, 22) > dit + activationBytes(requestRows(256, 256, 22, 0), 0));
    // A real 1344x768 x 124 encode on a 256 GB Mac: 1.0 GB of f32 encoder, then 36.3 GB more process footprint.
    const held = encodeHeldBytes(1344, 768, 124);
    try std.testing.expect(vae + held + billedEncodeLift(vae, held, &.{ .ram_total = 256 * GB, .ram_available = 240 * GB }) > 37 * GB + 300 * (GB >> 10));
}

/// The HyperFlow Flash REF2VA 8-bit pack's files.
const flash8: PackSizes = .{ .te = 16_460_999_117, .dit_file = 14_971_410_087, .video_vae = 5_207_808_496, .audio_vae = 605_254_808, .turbo_lora = 0 };

fn flashPlan(total: u64, free: u64, cache_now: u64, w: u32, h: u32, frames: u32, init: bool) struct { p: Plan, in: PlanIn, billed: u64, held: u64 } {
    const held = if (init) encodeHeldBytes(w, h, frames) else h3.encodePassBytes();
    const billed = billedEncodeLift(flash8.video_vae, held, &.{ .ram_total = total, .ram_available = free });
    const in: PlanIn = .{
        .sizes = flash8,
        .precompute = false,
        .turbo = false,
        .may_keep = true,
        .cache_now = cache_now,
        .host_avail = free,
        .total_ram = total,
        .gpu_limit = 0,
        .gpu_active = 0,
        .weights_page = false,
        .activations = activationBytes(requestRows(w, h, frames, 0), 0),
        .encode_held = held,
        .init = init,
        .billed_lift = billed,
    };
    return .{ .held = held, .billed = billed, .in = in, .p = plan(in) };
}

test "h3 plan: the encode lifts into what the plan leaves of free memory less the margin, never past its bill" {
    const GB: u64 = 1 << 30;
    for ([_]u64{ 36, 48, 64, 96, 128, 256 }) |t| for ([_]u64{ 4, 8, 16, 32 }) |used| for ([_]u64{ 0, 1 }) |warm| {
        if (used >= t) continue;
        const total = t * GB;
        const free = total - used * GB;
        const r = flashPlan(total, free, 0, 1344, 768, 124, true);
        const warm_cache = if (warm == 1) (r.p.resident orelse continue) else 0;
        const q = flashPlan(total, free - warm_cache, warm_cache, 1344, 768, 124, true);
        try std.testing.expect(q.p.lift <= q.billed);
        try std.testing.expect(q.p.lift <= 2 * h3.encodePassBytes());
        const margin = residentMargin(total);
        if (q.p.refused) |f| {
            try std.testing.expect(f.what != .encode or flash8.video_vae + q.held > free - warm_cache);
        } else if (q.p.resident) |bytes| {
            try std.testing.expect(bytes <= free -| margin);
        } else if (q.p.lift > 0) {
            try std.testing.expect(flash8.video_vae + q.held + q.p.lift + margin <= free);
        }
    };
}

test "h3 plan: the resident set's bytes leave out the init clip and the encode lift" {
    const GB: u64 = 1 << 30;
    // 256 GB Mac, nothing else running: resident either way, and the init request really gets a lift.
    const plain = flashPlan(256 * GB, 240 * GB, 0, 1344, 768, 124, false);
    const clip = flashPlan(256 * GB, 240 * GB, 0, 1344, 768, 124, true);
    try std.testing.expect(plain.p.resident != null and clip.p.resident != null);
    try std.testing.expect(clip.p.lift > 0);
    // The cache keeps weights + activations after either request; the clip and the lift are gone by then.
    try std.testing.expectEqual(plain.p.resident.?, clip.p.resident.?);
    try std.testing.expectEqual(residentBytes(flash8.te, flash8.dit_file, flash8.video_vae + flash8.audio_vae, 0, clip.in.activations), clip.p.resident.?);
}

test "h3 plan: other apps' memory shrinks the lift, and an encode that cannot fit even unlifted is refused" {
    const GB: u64 = 1 << 30;
    // 64 GB Mac, 768x768 x 124, staged (the resident set does not fit): room past the stage and the margin.
    const idle = flashPlan(64 * GB, 60 * GB, 0, 768, 768, 124, true);
    const busy = flashPlan(64 * GB, 44 * GB, 0, 768, 768, 124, true);
    try std.testing.expect(idle.p.resident == null and busy.p.resident == null);
    try std.testing.expectEqual(60 * GB - 10 * GB - flash8.video_vae - idle.held, idle.p.lift);
    try std.testing.expectEqual(44 * GB - 10 * GB - flash8.video_vae - busy.held, busy.p.lift);
    // With the margin gone, no lift; the encode still runs while its stage fits.
    const tight = flashPlan(64 * GB, flash8.video_vae + idle.held + 5 * GB, 0, 768, 768, 124, true);
    try std.testing.expect(tight.p.refused == null);
    try std.testing.expectEqual(@as(u64, 0), tight.p.lift);
    const none = flashPlan(64 * GB, flash8.video_vae + idle.held - 1, 0, 768, 768, 124, true);
    try std.testing.expect(none.p.refused.?.what == .encode);
    try std.testing.expectEqual(flash8.video_vae + idle.held, none.p.refused.?.need);
    // Memory freed since load never lifts past what the request was billed for.
    const late = flashPlan(64 * GB, 60 * GB, 0, 768, 768, 124, true);
    try std.testing.expect(late.p.lift > busy.billed);
    var in = late.in;
    in.billed_lift = busy.billed;
    try std.testing.expectEqual(busy.billed, plan(in).lift);
    // Without init_video the same memory refuses nothing on the encode's account.
    try std.testing.expect(flashPlan(64 * GB, flash8.video_vae + idle.held - 1, 0, 768, 768, 124, false).p.refused == null);
}

test "refBill: a WAV whose header repeats its fmt block is not priced" {
    // `wav.decode` scans the whole RIFF and keeps the LAST format it meets, so a `fmt ` that follows the
    // audio data overrides the length a first-chunk read derived: the bill must not call that a ceiling.
    const a = std.testing.allocator;
    var riff = std.ArrayList(u8).empty;
    defer riff.deinit(a);
    const fmt = struct {
        fn add(list: *std.ArrayList(u8), al: std.mem.Allocator, channels: u16, rate: u32) !void {
            try list.appendSlice(al, "fmt ");
            try list.appendSlice(al, &[_]u8{ 16, 0, 0, 0, 1, 0 });
            try list.appendSlice(al, &[_]u8{ @truncate(channels), @truncate(channels >> 8) });
            try list.appendSlice(al, &[_]u8{ @truncate(rate), @truncate(rate >> 8), @truncate(rate >> 16), @truncate(rate >> 24) });
            try list.appendSlice(al, &[_]u8{ 0, 0, 0, 0, 4, 0, 16, 0 });
        }
    };
    try riff.appendSlice(a, "RIFF");
    try riff.appendSlice(a, &[_]u8{ 0, 0, 0, 0 });
    try riff.appendSlice(a, "WAVE");
    try fmt.add(&riff, a, 2, 48000);
    try riff.appendSlice(a, "data");
    try riff.appendSlice(a, &[_]u8{ 0, 4, 0, 0 });
    try riff.appendNTimes(a, 0, 1024);
    try fmt.add(&riff, a, 1, 8000);
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(riff.items.len));
    defer a.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, riff.items);
    try std.testing.expect(refWavFrames32k(b64) == null);
    // One `fmt ` block alone is priced, and its frame count follows the decoder's own floor.
    var plain = std.ArrayList(u8).empty;
    defer plain.deinit(a);
    try plain.appendSlice(a, "RIFF");
    try plain.appendSlice(a, &[_]u8{ 0, 0, 0, 0 });
    try plain.appendSlice(a, "WAVE");
    try fmt.add(&plain, a, 2, 48000);
    try plain.appendSlice(a, "data");
    try plain.appendSlice(a, &[_]u8{ 0, 0, 0, 0 });
    try plain.appendNTimes(a, 0, 48000);
    const plain_b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(plain.items.len));
    defer a.free(plain_b64);
    _ = std.base64.standard.Encoder.encode(plain_b64, plain.items);
    // 48000 bytes of stereo PCM16 at 48 kHz is 12000 frames, i.e. 8000 frames at 32 kHz.
    try std.testing.expectEqual(@as(u32, 8000), refWavFrames32k(plain_b64).?);
}

test "billRequest: reference rows and read phase come from the payloads' own geometry" {
    // The bill reads each payload's header the way the live path reads its pixels: an image's canvas
    // follows `ref_image_size`, a video's its own /32 canvas and its aligned frame count, an audio's
    // its WAV header, a ref-mod's its `refmod_meta`. Nothing here decodes a frame.
    const a = std.testing.allocator;
    const png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mMQEREBAAB8AD2sffR3AAAAAElFTkSuQmCC";
    // One 32 kHz stereo latent frame: 800 samples of PCM16, base64 as a request carries it.
    const pcm = try a.alloc(f32, 1600);
    defer a.free(pcm);
    @memset(pcm, 0);
    const wav_bytes = try wav.encodePcm16(a, pcm, 32000, 2);
    defer a.free(wav_bytes);
    const wav_b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(wav_bytes.len));
    defer a.free(wav_b64);
    _ = std.base64.standard.Encoder.encode(wav_b64, wav_bytes);
    // A RefMod is a safetensors file: 8 little-endian bytes of header length, then the JSON header its
    // `__metadata__.refmod_meta` rides in.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const refmod_header =
        \\{"latent":{"data_offsets":[0,1]},"__metadata__":{"refmod_meta":"{\"kind\":\"video\",\"latent_t\":2,\"latent_h\":4,\"latent_w\":4}"}}
    ;
    var refmod: std.ArrayList(u8) = .empty;
    defer refmod.deinit(a);
    try refmod.appendNTimes(a, 0, 8);
    std.mem.writeInt(u64, refmod.items[0..8], refmod_header.len, .little);
    try refmod.appendSlice(a, refmod_header);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ref.safetensors", .data = refmod.items });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(std.testing.io, &path_buf);

    // A fake streamed pack: the VAE sizes are what the read phase opens, the headers price the DiT.
    const Cfg = struct {
        fn exists(_: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
            return std.mem.eql(u8, rel.slice(), "config.json") or std.mem.endsWith(u8, rel.slice(), ".safetensors");
        }
        fn read(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (!std.mem.eql(u8, rel.slice(), "config.json")) return abi.Verdict.refuse(.failed, "missing");
            const src = "{}";
            if (src.len > cap) return abi.Verdict.refuse(.too_large, "config");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn header(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            const src = if (std.mem.eql(u8, rel.slice(), "text_encoder.safetensors")) "{}" else
                \\{"blocks.0.attn.qkv_proj.weight":{"data_offsets":[0,2147483648]}}
            ;
            if (src.len > cap) return .refuse(.too_large, "header");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn list(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (rel.slice().len != 0) return abi.Verdict.refuse(.failed, "no folder");
            const names = "transformer.safetensors\x00text_encoder.safetensors\x00video_vae.safetensors\x00audio_vae.safetensors\x00";
            if (names.len > cap) return abi.Verdict.refuse(.too_large, "list");
            @memcpy(buf[0..names.len], names);
            len.* = names.len;
            return .ok;
        }
        fn fileBytes(_: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
            const n = rel.slice();
            if (std.mem.eql(u8, n, "video_vae.safetensors")) return 4 << 30;
            if (std.mem.eql(u8, n, "audio_vae.safetensors")) return 1 << 30;
            if (std.mem.eql(u8, n, "transformer.safetensors")) return 30 << 30;
            if (std.mem.eql(u8, n, "text_encoder.safetensors")) return 20 << 30;
            return 0;
        }
    };
    const dir: abi.PackDir = .{
        .ctx = null,
        .exists = Cfg.exists,
        .read = Cfg.read,
        .safetensors_header = Cfg.header,
        .list = Cfg.list,
        .file_bytes = Cfg.fileBytes,
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();
    const body = try std.fmt.allocPrint(ar,
        \\{{"dit_streaming":true,"width":64,"height":64,"num_frames":56,"ref_images":["{s}"],
        \\ "ref_videos":[{{"frames":["{s}","{s}","{s}","{s}","{s}"],"audio":"{s}"}}],"ref_audios":["{s}"]}}
    , .{ png, png, png, png, png, png, wav_b64, wav_b64 });
    var parsed = try std.json.parseFromSlice(std.json.Value, ar, body, .{});
    defer parsed.deinit();
    const bill = try refBill(ar, &dir, parsed.value.object, 64, 64, 56);
    // 1x1 payloads all land on the 32-pixel canvas floor: 1 DiT row each, a 5-frame reference video is
    // one latent frame's worth (2 latents at 1 row), and each audio clip is one latent audio frame's
    // worth of 2 rows.
    try std.testing.expectEqual(@as(u64, 7), bill.rows);
    // Every live reference opens the VAE it encodes through, so the read phase is billed: a video's
    // conv pass is a whole clip (17 frames) and it keeps two f32 copies, a still one.
    try std.testing.expectEqual(@as(u64, 4 << 30), bill.encode.vae_bytes);
    try std.testing.expectEqual(@as(u64, 1 << 30), bill.encode.audio_vae_bytes);
    try std.testing.expectEqual(@as(u32, 17), bill.encode.clip_frames);

    // A pinned latent sidecar is a whole file loaded and evaluated before the DiT is planned, so it is
    // part of the auxiliary reserve a streamed request must carry.
    var pin_bytes: [4096]u8 = @splat(0);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pin.safetensors", .data = &pin_bytes });
    const pin_body = try std.fmt.allocPrint(ar, "{{\"latent_init_path\":\"{s}/pin.safetensors\"}}", .{path_buf[0..path_len]});
    const pin_parsed = try std.json.parseFromSlice(std.json.Value, ar, pin_body, .{});
    defer pin_parsed.deinit();
    try std.testing.expectEqual(@as(u64, 4096), sidecarBytes(pin_parsed.value.object));

    // A ref-mod latent adds rows only, from its own meta: 2 latent frames on a 4x4 latent grid, i.e.
    // 2 x (2x2) DiT rows.
    const modded = try std.fmt.allocPrint(ar, "{{\"ref_mod_paths\":[\"{s}/ref.safetensors\"]}}", .{path_buf[0..path_len]});
    const mod_parsed = try std.json.parseFromSlice(std.json.Value, ar, modded, .{});
    defer mod_parsed.deinit();
    const mod_bill = try refBill(ar, &dir, mod_parsed.value.object, 512, 512, 56);
    try std.testing.expectEqual(@as(u64, 8), mod_bill.rows);
    try std.testing.expectEqual(@as(u64, 0), mod_bill.encode.vae_bytes);
    try std.testing.expectEqual(@as(u64, 0), mod_bill.encode.vision_rows);
    // ...and the file it maps is priced: a RefMod's tensors are bounded by its own bytes, which a latent
    // grid too small to give one DiT row says nothing about.
    try std.testing.expectEqual(@as(u64, @intCast(refmod.items.len)), try stream_budget.refPhaseBytes(mod_bill.encode));

    // A reference VIDEO's presentation is one vision block per TWO sampled frames, so its token count
    // follows the clip's length rather than a single grid: a 5-frame clip is one block of a 1x1 payload's
    // 16 patches (4 merged tokens), a 56-frame clip is five sampled frames, i.e. three blocks.
    var vid = std.ArrayList(u8).empty;
    defer vid.deinit(ar);
    try vid.appendSlice(ar, "{\"ref_videos\":[{\"frames\":[");
    for (0..60) |i| {
        if (i != 0) try vid.append(ar, ',');
        try vid.appendSlice(ar, try std.fmt.allocPrint(ar, "\"{s}\"", .{png}));
    }
    try vid.appendSlice(ar, "]}]}");
    const vid_parsed = try std.json.parseFromSlice(std.json.Value, ar, vid.items, .{});
    defer vid_parsed.deinit();
    const vid_bill = try refBill(ar, &dir, vid_parsed.value.object, 64, 64, 56);
    // alignRefFrameCount(56) = 56, sampled = 5, blocks = 3; a 1x1 payload fits a 32x32 canvas of 16 patches.
    try std.testing.expectEqual(3 * (16 / (vision.MERGE * vision.MERGE) + VISION_BLOCK_ROWS) + REF_LABEL_ROWS, vid_bill.encode.presentation_rows);

    // An unreadable payload and a payload that claims an impossible size are both unpriceable: the bill
    // must never guess low. A body with no references bills nothing at all.
    // A PNG whose IHDR claims a zero side: header arithmetic on it would divide by zero.
    var zero_side: [24]u8 = @splat(0);
    @memcpy(zero_side[0..8], &[_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A });
    @memcpy(zero_side[12..16], "IHDR");
    std.mem.writeInt(u32, zero_side[16..20], 0, .big);
    std.mem.writeInt(u32, zero_side[20..24], 4, .big);
    const zero_b64 = try ar.alloc(u8, std.base64.standard.Encoder.calcSize(zero_side.len));
    _ = std.base64.standard.Encoder.encode(zero_b64, &zero_side);
    const unpriceable = [_][]const u8{
        "{\"ref_images\":[\"not base64 at all\"]}",
        try std.fmt.allocPrint(ar, "{{\"ref_images\":[\"{s}\"]}}", .{zero_b64}),
    };
    for (unpriceable) |raw| {
        const p = try std.json.parseFromSlice(std.json.Value, ar, raw, .{});
        defer p.deinit();
        try std.testing.expectError(error.UnpriceableRef, refBill(ar, &dir, p.value.object, 64, 64, 56));
    }
    const none = try refBill(ar, &dir, (try std.json.parseFromSlice(std.json.Value, ar, "{}", .{})).value.object, 64, 64, 56);
    try std.testing.expectEqual(@as(u64, 0), none.rows);
    try std.testing.expectEqual(@as(u64, 0), try stream_budget.refPhaseBytes(none.encode));
}

test "billRequest: init_video reserves its encode stage, dit_streaming reserves the streamed preflight, and each arm refuses to price the other" {
    const Cfg = struct {
        fn exists(_: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
            const n = rel.slice();
            return std.mem.eql(u8, n, "config.json") or std.mem.endsWith(u8, n, ".safetensors");
        }
        fn read(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (!std.mem.eql(u8, rel.slice(), "config.json")) return abi.Verdict.refuse(.failed, "missing");
            const src = "{}";
            if (src.len > cap) return abi.Verdict.refuse(.too_large, "config");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn header(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            const src = if (std.mem.eql(u8, rel.slice(), "text_encoder.safetensors")) "{}" else
                \\{"blocks.0.attn.qkv_proj.weight":{"data_offsets":[0,2147483648]},"blocks.1.attn.qkv_proj.weight":{"data_offsets":[2147483648,4294967296]},"blocks.2.attn.qkv_proj.weight":{"data_offsets":[4294967296,6442450944]}}
            ;
            if (src.len > cap) return .refuse(.too_large, "header");
            @memcpy(buf[0..src.len], src);
            len.* = src.len;
            return .ok;
        }
        fn list(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
            if (rel.slice().len != 0) return abi.Verdict.refuse(.failed, "no folder");
            const names = "transformer.safetensors\x00text_encoder.safetensors\x00video_vae.safetensors\x00audio_vae.safetensors\x00";
            if (names.len > cap) return abi.Verdict.refuse(.too_large, "list");
            @memcpy(buf[0..names.len], names);
            len.* = names.len;
            return .ok;
        }
        fn fileBytes(_: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
            const n = rel.slice();
            if (std.mem.eql(u8, n, "transformer.safetensors")) return 30 << 30;
            if (std.mem.eql(u8, n, "text_encoder.safetensors")) return 20 << 30;
            if (std.mem.eql(u8, n, "video_vae.safetensors")) return 4 << 30;
            if (std.mem.eql(u8, n, "audio_vae.safetensors")) return 1 << 30;
            return 0;
        }
    };
    const dir: abi.PackDir = .{
        .ctx = null,
        .exists = Cfg.exists,
        .read = Cfg.read,
        .safetensors_header = Cfg.header,
        .list = Cfg.list,
        .file_bytes = Cfg.fileBytes,
    };
    const machine: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 48 << 30 };
    // Neither arm: the load bill covers the request, which is upstream's behaviour.
    const neither = billRequest(&dir, &machine, abi.Str.of("{\"width\":256,\"height\":256,\"num_frames\":5}"));
    try std.testing.expectEqual(@as(u64, 0), neither);
    // An explicit null is no clip.
    const nulled = billRequest(&dir, &machine, abi.Str.of("{\"init_video\":null,\"width\":256,\"height\":256,\"num_frames\":5}"));
    try std.testing.expectEqual(@as(u64, 0), nulled);
    // init_video only: the encode stage bills at least the video VAE plus one pass and the clip.
    const clip = billRequest(&dir, &machine, abi.Str.of("{\"init_video\":{\"frames\":[\"QUJD\"]},\"width\":256,\"height\":256,\"num_frames\":5}"));
    try std.testing.expect(clip >= (4 << 30) + encodeHeldBytes(256, 256, h3.temporalShape(5).frame_count));
    try std.testing.expect(clip >= billLoad(&dir, &machine));
    // The arm covers the video VAE and what the encode holds for THIS canvas: `held` is what grows
    // with the clip, and the lift is capped so the sum stays payable.
    const held_short = encodeHeldBytes(256, 256, h3.temporalShape(5).frame_count);
    const held_wide = encodeHeldBytes(1024, 1024, h3.temporalShape(5).frame_count);
    try std.testing.expect(held_wide > held_short);
    try std.testing.expect(clip >= (4 << 30) + held_short);
    const wide_clip = billRequest(&dir, &machine, abi.Str.of("{\"init_video\":{\"frames\":[\"QUJD\"]},\"width\":1024,\"height\":1024,\"num_frames\":5}"));
    try std.testing.expect(wide_clip >= (4 << 30) + held_wide);
    // dit_streaming only: the streamed preflight, never the encode stage.
    const streamed = billRequest(&dir, &machine, abi.Str.of("{\"dit_streaming\":true,\"width\":256,\"height\":256,\"num_frames\":5}"));
    try std.testing.expect(streamed > 0);
    // A canvas field that is not a non-negative integer keeps its default, exactly as the step reads
    // it, so a clip behind one is still billed the encode stage.
    try std.testing.expectEqual(clip, billRequest(&dir, &machine, abi.Str.of("{\"init_video\":{\"frames\":[\"QUJD\"]},\"width\":[256],\"height\":{},\"num_frames\":\"5\"}")));
    // A long escaped string ahead of the clip does not hide the clip either.
    var esc: std.ArrayList(u8) = .empty;
    defer esc.deinit(std.testing.allocator);
    try esc.appendSlice(std.testing.allocator, "{\"prompt\":\"");
    for (0..400) |_| try esc.appendSlice(std.testing.allocator, "\\n");
    try esc.appendSlice(std.testing.allocator, "\",\"init_video\":{\"frames\":[\"QUJD\"]},\"width\":256,\"height\":256,\"num_frames\":5}");
    try std.testing.expectEqual(clip, billRequest(&dir, &machine, abi.Str.of(esc.items)));
    // The last duplicate wins, as `job.Body.parse` reads it: a clip that ends null is no clip.
    const dup = billRequest(&dir, &machine, abi.Str.of("{\"init_video\":{\"frames\":[\"QUJD\"]},\"init_video\":null,\"width\":256,\"height\":256,\"num_frames\":5}"));
    try std.testing.expectEqual(@as(u64, 0), dup);
    // Both: neither arm prices the other, and the request check refuses the pair by name. A reserve
    // here would be the guess that lets the job past admission.
    const both = billRequest(&dir, &machine, abi.Str.of("{\"dit_streaming\":true,\"init_video\":{\"frames\":[\"QUJD\"]},\"width\":256,\"height\":256,\"num_frames\":5}"));
    try std.testing.expectEqual(@as(u64, 0), both);
}
