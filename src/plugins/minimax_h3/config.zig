//! MiniMax-H3's claims, caps and bills, MLX-free: a `minimax_h3` config.json; the partition (FL2VA, REF2VA, FastH3
//! Omni) from its declared `tasks`; the staged residency plan and each request's own activations as bills.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const env = @import("../../env.zig");
const sdk = @import("../../sdk/root.zig");
const pack_bytes = @import("../../sdk/media/pack_bytes.zig");
const config_fields = @import("../../sdk/media/config_fields.zig");
const h3 = @import("geometry.zig");
pub const stream_budget = @import("stream_budget.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "minimax_h3",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"ddalcu/MiniMax-H3-MLX-Serve-4bit"},
};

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
        if (v != .object) return error.BadPackConfig;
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

/// The scheduler and inference thread use the same header-derived phase calculation.
pub fn streamingBudget(dir: *const abi.PackDir, request: stream_budget.Request) !stream_budget.Estimate {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    return stream_budget.fromPack(arena.allocator(), dir, request);
}

/// Scheduler reserve. Legacy bodies reserve nothing (the step refuses a canvas that does not fit).
/// `dit_streaming` reserves the streamed preflight, plus the fast recipe's broadcast cache.
pub fn billRequest(dir: *const abi.PackDir, _: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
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
    // References, ref audio, and ref-mod files are refused by the step: their
    // own geometry is not knowable from this body, so they are not priced here.
    // The prompt's ceiling rows ARE priced: a streamed request is refused above
    // MAX_STREAM_PROMPT_TOKENS tokens, so this is the most it can add.
    const rows = requestRows(width, height, shape.frame_count, bodyKeyframeCount(o)) + h3.MAX_STREAM_PROMPT_TOKENS;
    var steps = std.math.clamp(bodyU32(o, "steps", if (turbo) 4 else 30), 1, 100);
    if (o.get("refine_sigmas")) |v| {
        if (v == .array and v.array.items.len > 1) steps = @max(steps, @as(u32, @intCast(v.array.items.len - 1)));
    }
    // Audio-only IGNORES 'steps' and 'fast': the execution path snaps to AUDIO_ONLY_STEPS.
    if (audio_only) steps = h3.AUDIO_ONLY_STEPS;
    var lora = dir.fileBytes("turbo_lora.safetensors");
    if (!turbo) lora = 0;
    lora += bodyLoraBytes(o);
    const up = if (o.get("latent_upscale") != null) upscaleWorkingSet(height / h3.VAE_SPATIAL, width / h3.VAE_SPATIAL, shape.latent_t) else 0;
    const estimate = streamingBudget(dir, .{ .num_layers = g.dit.num_layers, .hidden_size = g.dit.hidden_size, .steps = steps, .rows = rows, .width = width, .height = height, .frames = shape.frame_count, .lora_bytes = lora, .bcast_row_bytes = bcast_row, .auxiliary_bytes = up, .te = stream_budget.teDims(g.te) }) catch return std.math.maxInt(u64);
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
    const refs = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864,"height":480,"num_frames":56,"ref_images":["a"]}
    ));
    const up = billRequest(&dir, &machine, abi.Str.of(
        \\{"dit_streaming":true,"fast":true,"width":864,"height":480,"num_frames":56,"latent_upscale":{"factor":2}}
    ));
    try std.testing.expect(keyed > fast);
    // A reference is not priced. The step refuses it; a larger bill here would be a guess.
    try std.testing.expectEqual(fast, refs);
    try std.testing.expect(up > fast);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = try geometry(arena.allocator(), "{}");
    const speed = h3.resolveSpeed(true, false);
    const bcast: u64 = if (speed.bcast_k > 0) @as(u64, g.dit.num_layers) * g.dit.hidden_size * 2 else 0;
    const shape = h3.temporalShape(56);
    const rows = requestRows(864, 480, shape.frame_count, 0);
    // The bill carries the prompt's ceiling rows on top of the canvas rows.
    const preflight = try streamingBudget(&dir, .{ .num_layers = g.dit.num_layers, .hidden_size = g.dit.hidden_size, .rows = rows + h3.MAX_STREAM_PROMPT_TOKENS, .width = 864, .height = 480, .frames = shape.frame_count, .bcast_row_bytes = bcast });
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
        .rows = rows,
        .width = 864,
        .height = 480,
        .frames = shape.frame_count,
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

test "h3 two-time packs: the schedule and gate come from config.json, and a grid that cannot be sampled is refused" {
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
    }) |bad| try std.testing.expectError(error.BadPackConfig, geometry(a, bad));
}
