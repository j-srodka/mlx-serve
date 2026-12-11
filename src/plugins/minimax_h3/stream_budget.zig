//! MLX-free, header-derived streaming phases shared by scheduler billing and admission.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const keys = @import("stream_keys.zig");

pub const gib: u64 = 1 << 30;
pub const max_unique_t = @import("geometry.zig").MAX_UNIQUE_T;
/// Every streamed request is priced for the prompt ceiling `generateOne` enforces.
pub const prompt_tokens: u64 = @import("geometry.zig").MAX_STREAM_PROMPT_TOKENS;

/// The text encoder's geometry, as far as its transient memory depends on it: `inner` is heads x head_dim and
/// `kv_inner` kv_heads x head_dim, the q/k/v projection widths. The defaults are the shipped pack's Qwen3
/// (`config.json` `text_encoder`), so a caller that names none is priced for that encoder, not for nothing.
pub const TeDims = struct {
    hidden: u32 = 5120,
    intermediate: u32 = 25600,
    inner: u32 = 8192,
    kv_inner: u32 = 1024,
    bytes_per_elem: u32 = 2,
};

/// The encoder's own dims, from the pack's `config.json` — the same source `TextEncoder.load` reads.
pub fn teDims(cfg: @import("geometry.zig").TeConfig) TeDims {
    const head_dim: u32 = @intCast(@max(cfg.head_dim, 1));
    const heads: u32 = @intCast(@max(cfg.heads, 1));
    const kv_heads: u32 = @intCast(@max(cfg.kv_heads, 1));
    return .{
        .hidden = @intCast(@max(cfg.hidden, 1)),
        .intermediate = @intCast(@max(cfg.intermediate, 1)),
        .inner = heads * head_dim,
        .kv_inner = kv_heads * head_dim,
    };
}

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
    te: TeDims = .{},
    /// The reference inputs' own read phase (`RefEncode`): zero when the request carries none.
    refs: RefEncode = .{},
    /// Bytes the render holds beyond its arrays on every pass — MLX's reclaimable buffer pool plus the
    /// driver's own allocations (`ram.streamWorkingBytes`). Billed per pass, never scaled by the request.
    working_bytes: u64 = 0,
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
    /// The vision tower's own tensors in the text encoder (`visual.*`): live only when the
    /// presentation carries a vision block, which is what `visionPhaseBytes` prices.
    te_vision_bytes: u64 = 0,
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

/// What READING a request's reference inputs holds at once, from the references' own geometry.
///
/// The two VAEs and the vision tower are opened, driven and FREED before the text encoder loads
/// (`h3.generateOne` step 1.5), so this is a phase of its own: the encode pass is the larger of the
/// text encoder's and this one, never their sum. A `ref_mod_paths` latent skips both encoders — it
/// adds rows only, and leaves every field here zero.
pub const RefEncode = struct {
    /// Live visual references: `loadWeightsSingleFile` maps the WHOLE VAE file, decoder included, and
    /// copies the encoder's own tensors out of it (reading only that prefix is not what the loader does).
    vae_bytes: u64 = 0,
    /// EVERY live reference's resident pixels — bf16 at its VAE canvas and at the Qwen canvas the tower
    /// reads. `RefMedia` owns both until the request is torn down, so they ADD, they do not compare.
    pixels_bytes: u64 = 0,
    /// The largest single reference's f32 working set: `encoderInput`'s whole-clip copy, plus (a video)
    /// the clip `encodeVideo` repeat-pads to a whole `CLIP_LENGTH` before its temporal walk.
    f32_bytes: u64 = 0,
    /// Frames one spatial conv pass holds (`CLIP_LENGTH`; one for a still) and that clip's canvas.
    clip_frames: u32 = 0,
    canvas_px: u64 = 0,
    /// The vision tower: one vision block's forward over the grid. Its weights are the pack's
    /// `visual.*` tensors (`Footprint.te_vision_bytes`); zero rows means no tower at all.
    vision_rows: u64 = 0,
    /// EVERY live reference's vision tokens: they are spliced into the presentation, so they lengthen
    /// the text segment — and the DiT sequence the prompt rows stand in for — by their own count.
    presentation_rows: u64 = 0,
    /// Live audio references AND the soundtracks a live reference video carries: the audio VAE file and
    /// the longest clip, in 32 kHz stereo frames.
    audio_vae_bytes: u64 = 0,
    audio_frames: u64 = 0,
    /// RefMod files are mapped whole during the preflight, before any streamed weight loads; what they
    /// hold is a latent tensor, not geometry, so their own bytes are the bound.
    mod_bytes: u64 = 0,
};

/// The VAE encoder's widest live level (`vae.zig` `ENC_CH` 128 at `TILE_SIZE` 256): level 0 has no
/// time-down, so a clip's whole frame count runs through it at the tile's full resolution.
pub const VAE_ENC_CH: u64 = 128;
pub const VAE_TILE_PX: u64 = 256 * 256;
/// Taps one input channel contributes to a 3D conv output: MLX lowers `conv3d` to per-tap 2D convs whose
/// implicit-GEMM patch matrix holds one (kD, kH, kW) window per output pixel — 3 x 3 x 3 here.
pub const VAE_CONV_TAPS: u64 = 27;
/// Frames one VAE encode pass folds (`vae.zig` `CLIP_LENGTH`); a still is one frame of one clip.
pub const VAE_CLIP_FRAMES: u32 = 17;
/// A vision tower row's live bytes: its SwiGLU trio (`vision.zig` `VIT_INTER` 4304) and its widening
/// residual/norm buffers (`VIT_HIDDEN` 1152), f32 or bf16 activations at 2 bytes. The tower's
/// attention is the same fused envelope as the text encoder's: MLX never materializes the
/// heads x rows x rows scores (`teTransientBytes`), and H3's tower geometry is fixed by the pack
/// contract (`mage_flow.H3_VIT`), not by a knob a request can widen.
pub const VIT_ROW_BYTES: u64 = 2 * (3 * 4304 + 4 * 1152);
/// One 32 kHz stereo sample's live bytes through the audio encoder's conv stack: it opens at 64 full-rate
/// channels and a residual unit keeps its input while its convolution output exists, so two whole-rate
/// buffers of 2 channels x 64 x 4 B are live at once. Geometry, not a guess — the snake and intermediate
/// stages ride the same buffers; one measured render confirms the count.
pub const AUDIO_ENCODE_PER_SAMPLE: u64 = 2 * 2 * 64 * 4 * 2;

/// The read phase's transient at its widest moment: the reference's own pixels, its f32 clip copies AND
/// the patch matrix of the conv that clip walks are all live together, so they ADD.
///
/// The patch matrix is what dominates a long reference video, and it is per CLIP, not per request: one
/// 17-frame clip's level-0 conv holds `17 x 65536 x 27 x 128` f32 taps, ~15.4 GB against a 0.4 GB
/// working set of arrays. Measured on a 48 GB Mac (`footprint` plus MLX's own peak): a 22-frame 768-px
/// encode peaked at 14.5 GB of MLX-active and a 107-frame one at 17.8 GB — the same clip-sized figure,
/// so this term does NOT scale with the request's frame count.
pub fn refTransient(r: RefEncode) !u64 {
    const taps = try std.math.mul(u64, try std.math.mul(u64, r.clip_frames, VAE_TILE_PX), VAE_ENC_CH * 4 * VAE_CONV_TAPS);
    return std.math.add(u64, try std.math.add(u64, r.pixels_bytes, r.f32_bytes), taps);
}

/// The reference read phase: the VAE file the load opens, the transient it drives, and any RefMod file
/// the preflight maps. A caller whose live reference has no VAE size to give refuses instead
/// (`config.refEncode`): a reference is never free.
pub fn refPhaseBytes(r: RefEncode) !u64 {
    // The load maps the whole file, then the encoder copies its own tensors out and the map is released
    // BEFORE the first tile (`h3.generateOne`); the walk itself is the clip copies plus the patch matrix.
    // One phase, two moments: the high-water is the larger, never their sum.
    const load = r.vae_bytes;
    const walk = try refTransient(r);
    return std.math.add(u64, @max(load, walk), r.mod_bytes);
}

/// The vision tower as the text encoder's phase holds it: its weights, plus one block's forward.
pub fn visionPhaseBytes(f: Footprint, r: RefEncode) !u64 {
    if (r.vision_rows == 0) return 0;
    const forward = try std.math.mul(u64, r.vision_rows, VIT_ROW_BYTES);
    return std.math.add(u64, f.te_vision_bytes, forward);
}

/// The audio VAE's read phase.
pub fn audioPhaseBytes(r: RefEncode) !u64 {
    if (r.audio_frames == 0) return 0;
    return std.math.add(u64, r.audio_vae_bytes, try std.math.mul(u64, r.audio_frames, AUDIO_ENCODE_PER_SAMPLE));
}

/// Four unique timestep pairs per step; f32 tables cover LoRA-promoted outputs too.
fn tableBytes(r: Request) !u64 {
    const time_rows = try std.math.mul(u64, max_unique_t, r.steps);
    const columns = try std.math.mul(u64, 18 * @as(u64, r.num_layers) + 2, r.hidden_size);
    return std.math.mul(u64, try std.math.mul(u64, time_rows, columns), 4);
}

/// The text encoder's transient at the priced prompt ceiling, one forward of `rows` tokens — the prompt
/// plus every vision token a live reference splices into the presentation.
///
/// A Qwen3 layer (`sdk/blocks/text_encoders/qwen3.zig` `layerForward`) holds, per token, at its widest moment:
///   - the SwiGLU MLP trio — `silu(gate(hn))`, `up(hn)` and their product — 3 x intermediate;
///   - the residual/norm hidden states (`xn`, `h1`, `hn`, the closing add) — 4 x hidden;
///   - q, k, v and the attention output — 2 x inner + 2 x kv_inner;
/// plus the additive causal mask, one row per token: tokens x tokens.
/// The score matrix is NOT billed, because this bound only holds inside the fused envelope: MLX is verified to fuse
/// `g.sdpa` at the shipped encoder's head_dim 128, where no heads x tokens x tokens array materializes, and
/// `plugin.step` refuses a streamed request by name for any other head width rather than reserve this figure for
/// a pack whose attention falls back to the unfused (score-materializing) path. The MLP trio below is the term the
/// old 0.30 GiB flat allowance could not have covered at 25600 wide.
fn teTransientBytes(d: TeDims, rows: u64) !u64 {
    const per_token = blk: {
        const h = try std.math.mul(u64, d.hidden, 4);
        const q = try std.math.mul(u64, d.inner, 2);
        const kv = try std.math.mul(u64, d.kv_inner, 2);
        const mlp = try std.math.mul(u64, d.intermediate, 3);
        break :blk try std.math.add(u64, try std.math.add(u64, h, q), try std.math.add(u64, kv, mlp));
    };
    const activations = try std.math.mul(u64, per_token, rows);
    const mask = try std.math.mul(u64, rows, rows);
    return std.math.mul(u64, try std.math.add(u64, activations, mask), d.bytes_per_elem);
}

pub fn estimate(f: Footprint, r: Request) !Estimate {
    const gb: f64 = @floatFromInt(gib);
    const tables = try tableBytes(r);
    // Default pipeline: up to three slots, each with an MLX array and CPU staging copy. The cast holds the
    // multiplication at u64: `@min` with a comptime bound narrows to the smallest type that fits it (u2 here),
    // where `2 * 3` is an overflow in Debug and a silent 2 in a release build.
    const slots = try std.math.mul(u64, 2 * @as(u64, @min(3, f.streamed_blocks)), f.block_stream_bytes);
    const rest = try std.math.sub(u64, f.non_block_bytes, f.adaln_bytes);
    // Reference pixel buffers outlive the phases that fill them, so every pass carries them.
    const held = r.refs.pixels_bytes;
    // Reference vision tokens ride the presentation, so the text encoder and the DiT sequence both run
    // longer than the prompt ceiling the callers price.
    const rows = try std.math.add(u64, r.rows, r.refs.presentation_rows);
    const text_rows = try std.math.add(u64, prompt_tokens, r.refs.presentation_rows);
    const shared = try std.math.add(u64, try std.math.add(u64, try std.math.add(u64, rest, slots), held), try std.math.add(u64, r.lora_bytes, tables));
    // TE and all its layer weights are freed before modulation precompute starts. The encoder streams its
    // layers, but the PROMPT is one forward at the accepted ceiling (`MAX_STREAM_PROMPT_TOKENS`), whose
    // activation transient is derived from the encoder's own geometry — the old flat 0.30 GiB presumed a
    // prompt far shorter than the ceiling a streamed request may now carry. A prompt carrying reference
    // vision blocks holds the vision tower's weights and one block's forward on top of that.
    const te_live = try std.math.add(u64, try std.math.add(u64, f.te_layer_bytes, f.te_embed_bytes), try std.math.add(u64, try teTransientBytes(r.te, text_rows), try visionPhaseBytes(f, r.refs)));
    // Reference READ phases: each opens its VAE, drives it and frees everything before the text encoder
    // loads, so the encode pass is the largest single phase — never a sum of them.
    const encode_arrays = @max(try std.math.add(u64, te_live, held), @max(try refPhaseBytes(r.refs), try audioPhaseBytes(r.refs)));
    // The working set is resident through every pass: MLX parks freed buffers in its pool up to the cap and
    // the driver holds its own allocations, neither of which any array in this budget owns.
    const working = r.working_bytes;
    const encode_bytes = try std.math.add(u64, encode_arrays, working);
    const encode = @as(f64, @floatFromInt(encode_bytes)) / gb * 1.10;
    // Precompute evaluates and frees ONE block's AdaLN before touching the next.
    const precompute = (@as(f64, @floatFromInt(try std.math.add(u64, try std.math.add(u64, shared, f.max_adaln_bytes), working))) / gb + 0.30) * 1.10;
    const broadcast = try std.math.mul(u64, rows, r.bcast_row_bytes);
    const denoise = (@as(f64, @floatFromInt(try std.math.add(u64, try std.math.add(u64, shared, broadcast), working))) / gb + 0.185 * @as(f64, @floatFromInt(rows)) / 1000.0) * 1.10;
    // Both VAEs can coexist at audio decode; the full f32 RGB volume remains live.
    const pixels = try std.math.mul(u64, r.width, r.height);
    const rgb = try std.math.mul(u64, try std.math.mul(u64, pixels, r.frames), 12);
    const decode_weights = try std.math.add(u64, try std.math.add(u64, try std.math.add(u64, try std.math.add(u64, f.video_vae_bytes, f.audio_vae_bytes), rgb), held), working);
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
        } else if (std.mem.startsWith(u8, entry.key_ptr.*, "visual.") or std.mem.startsWith(u8, entry.key_ptr.*, "model.visual.")) {
            f.te_vision_bytes = try std.math.add(u64, f.te_vision_bytes, n);
        } else if (std.mem.startsWith(u8, entry.key_ptr.*, "model.")) {
            f.te_embed_bytes = try std.math.add(u64, f.te_embed_bytes, n);
        }
    }
    for (layers) |n| f.te_layer_bytes = @max(f.te_layer_bytes, n);
    return estimate(f, r);
}

test "admission: the streamed encode phase covers the text encoder's transient at the prompt ceiling" {
    // The shipped pack's Qwen3: hidden 5120, intermediate 25600, inner 8192, kv inner 1024, bf16.
    // Computed HERE from those dims, not through the estimate, so the assertion cannot agree with
    // the pricing by construction. The old flat 0.30 GiB allowance did not cover the MLP trio.
    const tokens: u64 = 4096;
    const dims = TeDims{ .hidden = 5120, .intermediate = 25600, .inner = 8192, .kv_inner = 1024 };
    const mlp_trio = 3 * tokens * dims.intermediate * 2; // silu(gate(hn)), up(hn), their product
    const hidden_sized = 4 * tokens * dims.hidden * 2; // xn, h1, hn, the closing add
    const attn_sized = (2 * dims.inner + 2 * dims.kv_inner) * tokens * 2; // q, k, v, attn out
    const mask = tokens * tokens * 2; // additive causal mask, one row per token
    const claimed = mlp_trio + hidden_sized + attn_sized + mask;
    // Three 25600-wide MLP buffers at 4096 tokens are 0.586 GiB, twice the allowance it replaced.
    try std.testing.expect(mlp_trio > gib / 2);
    try std.testing.expect(claimed > 3 * gib / 10);

    const f: Footprint = .{
        .non_block_bytes = 14777059904,
        .adaln_bytes = 13858876416,
        .max_adaln_bytes = 276562944,
        .streamed_blocks = 50,
        .block_stream_bytes = 409436160,
        .te_layer_bytes = 518083072,
        .te_embed_bytes = 1555824640,
        .video_vae_bytes = 5207808496,
        .audio_vae_bytes = 605254808,
    };
    const padded = try estimate(f, .{ .rows = 7071, .width = 864, .height = 480, .frames = 56, .steps = 6, .lora_bytes = 779849816, .te = dims });
    // Compared BEFORE the estimate's 1.10 safety factor: the 10% margin alone must not be what covers a term, or
    // dropping the mask (32 MiB) or the attention buffers would still pass.
    const encode_bytes = padded.encode_gib / 1.10 * @as(f64, @floatFromInt(gib));
    // The phase prices the layer's weights, the embedding and every buffer the layer holds at once.
    const needed = f.te_layer_bytes + f.te_embed_bytes + claimed;
    try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(needed)), encode_bytes, 1.0);
    // Each component is load-bearing: dropping any one of them breaks that equality by more than a float ulp.
    try std.testing.expect(encode_bytes - @as(f64, @floatFromInt(f.te_layer_bytes + f.te_embed_bytes + claimed - mask)) > 1e6);
    try std.testing.expect(encode_bytes - @as(f64, @floatFromInt(f.te_layer_bytes + f.te_embed_bytes + claimed - attn_sized)) > 1e6);
    // And the transient is priced from the geometry: a wider encoder prices wider.
    var wider = dims;
    wider.intermediate *= 2;
    const wide = try estimate(f, .{ .rows = 7071, .width = 864, .height = 480, .frames = 56, .steps = 6, .lora_bytes = 779849816, .te = wider });
    try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(mlp_trio)) / @as(f64, @floatFromInt(gib)) * 1.10, wide.encode_gib - padded.encode_gib, 1e-9);
}

test "admission: an encode-dominated TE geometry cannot hide behind the decode term" {
    // A configurable pack with a very wide MLP: its three weights are 8.05 GB and its 4096-token
    // trio is 6.44 GiB, so no DiT/VAE/decode term can stand in for the encoder's own transient.
    const dims = TeDims{ .hidden = 5120, .intermediate = 262144, .inner = 8192, .kv_inner = 1024 };
    const tokens: u64 = 4096;
    const mlp_trio = 3 * tokens * dims.intermediate * 2;
    const mlp_weights = 3 * @as(u64, dims.intermediate) * dims.hidden * 2;
    try std.testing.expectEqual(6 * gib, mlp_trio);
    const f: Footprint = .{ .te_layer_bytes = mlp_weights + 2 * gib, .te_embed_bytes = gib };
    // A small canvas keeps precompute, denoise and decode out of the way, as a dense pack's would not.
    const e = try estimate(f, .{ .rows = 64, .width = 64, .height = 64, .frames = 5, .steps = 6, .te = dims });
    try std.testing.expectEqualStrings("encode", e.peak_pass);
    const encode_bytes = e.encode_gib * @as(f64, @floatFromInt(gib));
    try std.testing.expect(encode_bytes > @as(f64, @floatFromInt(f.te_layer_bytes + f.te_embed_bytes + mlp_trio)));
    try std.testing.expect(e.decode_gib < e.encode_gib / 4);
    try std.testing.expect(e.denoise_gib < e.encode_gib / 4);
    try std.testing.expect(e.precompute_gib < e.encode_gib / 4);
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

test "admission: a reference read phase is priced from the references' own geometry" {
    // A live image reference at 864x480: the walk holds its own bf16 pixels, one frame of f32 NHWC copy
    // and that frame's patch matrix, which together stay under the whole-file map the load opens.
    const taps = VAE_TILE_PX * VAE_ENC_CH * 4 * VAE_CONV_TAPS;
    const image: RefEncode = .{ .vae_bytes = 5207808496, .pixels_bytes = 864 * 480 * 3 * 2, .f32_bytes = 864 * 480 * 3 * 4, .clip_frames = 1, .canvas_px = 864 * 480 };
    // A still's walk (0.9 GB) is smaller than the map the load opens, so the map is the phase.
    try std.testing.expectEqual(@as(u64, 5207808496), try refPhaseBytes(image));
    try std.testing.expectEqual(913434624, 864 * 480 * (3 * 2 + 3 * 4) + taps);
    // A video's frames ride the same patch matrix one 17-frame clip at a time, and its f32 copies grow
    // with the whole clip: they ADD to the pixels rather than standing in for them.
    const frames: u64 = 320;
    const video: RefEncode = .{ .vae_bytes = 5207808496, .pixels_bytes = 1024 * 768 * frames * 3 * 2, .f32_bytes = 1024 * 768 * frames * 3 * 4 * 2, .clip_frames = 17, .canvas_px = 1024 * 768 };
    try std.testing.expectEqual(1024 * 768 * frames * (3 * 2 + 3 * 4 * 2) + 17 * taps, try refPhaseBytes(video));
    // A 17-frame clip's patch matrix (~15.4 GB) is the figure a long reference costs; the whole-file map
    // it replaces is a fifth of it, so a video read phase is priced by the walk.
    try std.testing.expect(17 * taps > 15_000_000_000);
    // A stored latent skips the encoder entirely, so its phase is the walk of nothing.
    const latent_only: RefEncode = .{ .pixels_bytes = 1024, .f32_bytes = 2048 };
    try std.testing.expectEqual(@as(u64, 3072), try refPhaseBytes(latent_only));
    // A ref-mod latent is already on disk: no VAE, no phase.
    try std.testing.expectEqual(@as(u64, 0), try refPhaseBytes(.{}));
    // The vision tower's weights and one block's forward ride the TEXT ENCODER's phase.
    const f: Footprint = .{ .te_vision_bytes = 762559840 };
    try std.testing.expectEqual(@as(u64, 0), try visionPhaseBytes(f, .{}));
    const tower: RefEncode = .{ .vision_rows = 30 * 54 };
    try std.testing.expectEqual(762559840 + 1620 * VIT_ROW_BYTES, try visionPhaseBytes(f, tower));
    // The audio VAE and its longest clip's conv stack.
    const audio: RefEncode = .{ .audio_vae_bytes = 605254808, .audio_frames = 300 * 32000 };
    try std.testing.expectEqual(605254808 + 300 * 32000 * AUDIO_ENCODE_PER_SAMPLE, try audioPhaseBytes(audio));
}

test "admission: the estimate carries a reference read phase without moving a plain one" {
    const f: Footprint = .{
        .non_block_bytes = 14777059904,
        .adaln_bytes = 13858876416,
        .max_adaln_bytes = 276562944,
        .streamed_blocks = 50,
        .block_stream_bytes = 409436160,
        .te_layer_bytes = 518083072,
        .te_embed_bytes = 1555824640,
        .te_vision_bytes = 762559840,
        .video_vae_bytes = 5207808496,
        .audio_vae_bytes = 605254808,
    };
    const r: Request = .{ .rows = 7071, .width = 864, .height = 480, .frames = 56, .steps = 6 };
    const plain = try estimate(f, r);
    // A ref-mod-only request prices rows (the caller adds them) and nothing else.
    var modded = r;
    modded.refs = .{};
    try std.testing.expectEqual(plain.peak_bytes, (try estimate(f, modded)).peak_bytes);
    // A live reference adds its read phase to the encode pass.
    var live = r;
    live.refs = .{ .vae_bytes = f.video_vae_bytes, .pixels_bytes = 1024 * 768 * 3 * 2 * 17, .f32_bytes = 1024 * 768 * 3 * 4 * 2 * 17, .clip_frames = 17, .canvas_px = 1024 * 768, .vision_rows = 30 * 54 };
    const with_refs = try estimate(f, live);
    try std.testing.expect(with_refs.encode_gib > plain.encode_gib);
    // The reference read phase alone (before the 1.10 margin) is the larger of the load's map and the walk.
    const phase = @as(f64, @floatFromInt(try refPhaseBytes(live.refs))) / @as(f64, @floatFromInt(gib));
    try std.testing.expectApproxEqAbs(phase * 1.10, with_refs.encode_gib, 1e-9);
    // And the reference pixel buffers are held through every later pass, so they are billed there too.
    var held = r;
    held.refs = .{ .pixels_bytes = 1 << 30 };
    const heavier = try estimate(f, held);
    try std.testing.expect(heavier.precompute_gib > plain.precompute_gib);
    try std.testing.expect(heavier.decode_gib > plain.decode_gib);
}
