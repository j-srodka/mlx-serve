//! MiniMax-H3's geometry and the request arithmetic its bills share with the forward, MLX-free: the frame ladder,
//! the DiT / text-encoder / video-VAE geometry, the speed recipe.

const std = @import("std");
const env = @import("../../env.zig");
const pool_rule = @import("../../sdk/media/pool.zig");
const vision = @import("vision.zig");

pub const FPS: u32 = 24;
/// A request's canvas side and `num_frames` when it names none.
pub const DEFAULT_SIDE: u32 = 256;
pub const DEFAULT_FRAMES: u32 = 56;
pub const AUDIO_ONLY_STEPS: u32 = 9;

/// The longest prompt a STREAMED request may carry, in tokens. The streamed reserve prices this many
/// prompt rows (the TE's causal mask and the DiT rows they become), so a longer prompt would exceed
/// what the scheduler reserved; `generateOne` refuses it before the text encoder's weights load.
pub const MAX_STREAM_PROMPT_TOKENS: u32 = 4096;
/// The only text-encoder head width the streamed estimate's fused-attention assumption holds for: MLX verifies
/// fusion at 128, the shipped pack's Qwen3 (`config.json` `text_encoder.head_dim`). A wider head takes MLX's
/// unfused fallback, which materializes the heads x tokens x tokens scores that `teTransientBytes` does not bill.
pub const STREAM_TE_HEAD_DIM: u32 = 128;

pub fn streamTeHeadDimRefusal(head_dim: c_int) bool {
    return head_dim != @as(c_int, @intCast(STREAM_TE_HEAD_DIM));
}

pub const MAX_UNIQUE_T = 4;
/// The audio VAE's rate: `audio.zig` `SAMPLE_RATE`, the rate every reference clip is resampled to.
pub const SAMPLE_RATE: u32 = 32000;
pub const AUDIO_LATENT_FPS: u32 = 40;
/// Spatial compression: VAE 16x, then the DiT's 2x2 patch → 32x effective.
pub const VAE_SPATIAL: u32 = 16;
pub const PATCH_H: u32 = 2;
pub const PATCH_W: u32 = 2;
/// The video VAE's ratios (16x spatial, 4x temporal).
pub const VAE_RATIO: u32 = 16;
pub const VAE_RATIO_T: u32 = 4;
/// The video VAE works in 17-frame clips and 256-px spatial tiles; the encoder's widest activation is 128 f32 channels.
pub const VAE_CLIP: u32 = 17;
pub const VAE_TILE: u32 = 256;
const ENC_WIDE_BYTES: u64 = 128 * 4;
/// Copies of that widest activation one encoder tile pass holds at its peak. A smaller tile holds less, so the full
/// tile bounds every canvas.
pub const ENC_PASS_COPIES: u64 = 28;

/// The peak of one encoder tile pass above what the encode already holds.
pub fn encodePassBytes() u64 {
    return ENC_PASS_COPIES * VAE_TILE * VAE_TILE * VAE_CLIP * ENC_WIDE_BYTES;
}

/// The pool an encode runs under: room for what one tile pass frees and the next allocates again, as much of it as
/// `headroom` holds. MLX hands a cached buffer only to a request of about its size, so that takes twice the pass's peak.
pub fn encodeLiftBytes(total_ram: u64, headroom: u64) u64 {
    return pool_rule.liftBytes(2 * encodePassBytes(), total_ram, headroom);
}

/// The whole-clip f32 copies an encode holds beside its passes: the pixels, the encoder's input and its padded clips.
pub fn encodeClipBytes(width: u32, height: u32, frames: u32) u64 {
    const padded: u64 = (@as(u64, frames) + VAE_CLIP - 1) / VAE_CLIP * VAE_CLIP;
    return 4 * padded * width * height * 3 * 4;
}

/// Snap UP to the model's 17k+5 grid. 40 -> 56, 200 -> 209, 363 -> 379.
pub fn alignFrameCount(n: u32) u32 {
    // Saturates near the u32 limit, where no ladder rung exists; the transport cap refuses it.
    return n +| (22 - n % 17) % 17;
}

/// Latent frames for an aligned source-frame count.
pub fn videoLatentT(frame_count: u32) u32 {
    if (frame_count <= 5) return 2;
    return ((frame_count - 5) / 17) * 5 + 2;
}

pub const TemporalShape = struct { frame_count: u32, latent_t: u32, audio_t: u32 };

/// Aligned frame count + its latent-frame and audio-latent counts.
pub fn temporalShape(length: u32) TemporalShape {
    // 2^24 frames is past what the transport cap admits at any canvas, and keeps audio_t in range.
    const frame_count = alignFrameCount(std.math.clamp(length, 5, 1 << 24));
    const fc: f64 = @floatFromInt(frame_count);
    // audio_t = round(frame_count / 24 * 40) = round(frame_count * 5 / 3). The
    // reference uses Python's banker's rounding, but frame_count*5/3 can only
    // have fraction 0, 1/3 or 2/3 — never exactly 1/2 — so the two agree and
    // plain rounding is safe here. adaptCanvas is NOT so lucky; see below.
    const audio_t = @round(fc / @as(f64, @floatFromInt(FPS)) * @as(f64, @floatFromInt(AUDIO_LATENT_FPS)));
    return .{
        .frame_count = frame_count,
        .latent_t = videoLatentT(frame_count),
        .audio_t = @intFromFloat(audio_t),
    };
}

pub const Config = struct {
    hidden_size: u32 = 5376,
    num_layers: u32 = 50,
    token_refiner_num_layers: u32 = 2,
    num_attention_heads: u32 = 56,
    attention_head_dim: u32 = 128,
    ffn_hidden_size: u32 = 14336,
    latents_dim: u32 = 24,
    audio_latents_dim: u32 = 32,
    text_dim: u32 = 5120,
    timestep_input_dim: u32 = 256,
    time_embed_hidden_size: u32 = 5376,
    time_embed_dim: u32 = 2688,
    rope_inv_freq_len: u32 = 16,
    norm_eps: f32 = 1e-5,
    qk_norm_eps: f32 = 1e-5,
    final_norm_eps: f32 = 1e-5,
    /// A two-time (HyperFlow) DiT's mix of its endpoint embedding: `temb = te(t) + gate * (ee(r) - te(t))`; 0 = one time.
    two_time_gate: f32 = 0,

    pub fn innerDim(self: Config) u32 {
        return self.num_attention_heads * self.attention_head_dim;
    }
    /// Rotary width: 3 axes x inv_freq_len, doubled by the split-half pairing.
    /// 96 of head_dim 128 — the remaining 32 dims per head pass through.
    pub fn rotDim(self: Config) u32 {
        return self.rope_inv_freq_len * 3 * 2;
    }
    pub fn videoPatchDim(self: Config) u32 {
        return self.latents_dim * PATCH_H * PATCH_W;
    }
};

pub const TeConfig = struct {
    hidden: c_int = 5120,
    heads: c_int = 64,
    kv_heads: c_int = 8,
    head_dim: c_int = 128,
    intermediate: c_int = 25600,
    layers: u32 = 50,
    theta: f64 = 5_000_000.0,
    eps: f32 = 1e-6,
};

/// The pack's geometry (`config.json`'s `transformer`, `text_encoder` and `video_vae` sections; the published values
/// where a key is absent).
pub const Geometry = struct {
    dit: Config = .{},
    te: TeConfig = .{},
    vae: DecCfg = .{},
    /// A two-time few-step DiT's schedule (`config.json` `two_time`); null for the base model.
    two_time: ?TwoTime = null,
};

/// A two-time DiT's trained schedules: raw (unshifted) sigma grids by step count, each shifted per modality when
/// sampled, and the step count a request without `steps` runs.
pub const TwoTime = struct {
    default_steps: u32,
    grids: [MAX_GRIDS][MAX_STEPS + 1]f64 = undefined,
    steps: [MAX_GRIDS]u32 = undefined,
    n_grids: u32 = 0,

    pub const MAX_GRIDS = 8;
    pub const MAX_STEPS = 32;

    /// The raw grid for `steps` forwards (`steps + 1` points from 1 to 0), or null when none was trained.
    pub fn grid(self: *const TwoTime, steps: u32) ?[]const f64 {
        for (self.steps[0..self.n_grids], 0..) |n, i| if (n == steps) return self.grids[i][0 .. n + 1];
        return null;
    }

    /// `sigma_grids` maps a step count to its grid; a grid that does not fall from 1 to 0, or a default without one,
    /// is refused.
    pub fn parse(o: std.json.ObjectMap) error{BadPackConfig}!TwoTime {
        const d = o.get("default_steps") orelse return error.BadPackConfig;
        const g = o.get("sigma_grids") orelse return error.BadPackConfig;
        if (d != .integer or d.integer < 1 or d.integer > MAX_STEPS or g != .object) return error.BadPackConfig;
        var tt = TwoTime{ .default_steps = @intCast(d.integer) };
        var it = g.object.iterator();
        while (it.next()) |e| {
            const n = std.fmt.parseInt(u32, e.key_ptr.*, 10) catch return error.BadPackConfig;
            const pts = e.value_ptr.*;
            if (n < 1 or n > MAX_STEPS or tt.n_grids == MAX_GRIDS or pts != .array or pts.array.items.len != n + 1) return error.BadPackConfig;
            const row = &tt.grids[tt.n_grids];
            for (pts.array.items, 0..) |v, i| {
                row[i] = switch (v) {
                    .float => |f| f,
                    .integer => |x| @floatFromInt(x),
                    else => return error.BadPackConfig,
                };
                if (i > 0 and !(row[i] < row[i - 1])) return error.BadPackConfig;
            }
            if (row[0] != 1.0 or row[n] != 0.0) return error.BadPackConfig;
            tt.steps[tt.n_grids] = n;
            tt.n_grids += 1;
        }
        if (tt.grid(tt.default_steps) == null) return error.BadPackConfig;
        return tt;
    }
};

pub const SpeedConfig = struct { step_cache: f64, bcast_k: u32 };

/// The eyeball verdict on the same-seed capstone pair made the
/// fast recipe (velocity cache 0.05 + attention broadcast k=2 — 2.83x at the
/// trained config) DEFAULT-ON, with `"fast": false` on the request as the
/// off switch for final renders ("non fast just a smidge better").
///
/// Turbo and the fast recipe are ALTERNATIVES, not a stack: at 4-8 steps the
/// velocity cache's slow-drift premise is false (every step is a giant leap)
/// and the broadcast gates cover most of the schedule anyway, so `turbo`
/// forces both off regardless of `fast`.
/// A PDD student is `distilled` the same way.
pub fn resolveSpeed(fast: ?bool, distilled: bool) SpeedConfig {
    const want_fast = !distilled and (fast orelse true);
    return .{
        .step_cache = if (want_fast) 0.05 else 0,
        .bcast_k = if (want_fast) 2 else 0,
    };
}

/// A registered variable's value; unset and empty both read as null.
pub fn envStr(comptime name: []const u8) ?[]const u8 {
    const raw = env.named(name) orelse return null;
    const slice = std.mem.sliceTo(raw, 0);
    return if (slice.len == 0) null else slice;
}

/// Decoder geometry (ViT3DDecoder defaults, confirmed against the checkpoint).
pub const DecCfg = struct {
    layers: u32 = 36,
    heads: u32 = 32,
    head_dim: u32 = 64,
    in_channels: u32 = 24,
    out_channels: u32 = 3,
    patch_size: u32 = VAE_RATIO,
    patch_size_t: u32 = VAE_RATIO_T,
    rope_theta: f64 = 100.0,
    rope_dim_ratio: f64 = 0.75,
    /// (t, h, w) for the video decoder; the image decoder's 2D ViT ropes (h, w) only.
    rope_axes: u32 = 3,
    num_register_tokens: u32 = 4,
    eps: f32 = 1e-5,

    /// MiniMax-H3-Image's 2D ViT decoder (`AutoencoderKLMiniMaxH3Image`).
    pub const image: DecCfg = .{ .layers = 24, .heads = 16, .head_dim = 64, .patch_size_t = 1, .rope_dim_ratio = 0.5, .rope_axes = 2 };

    pub fn dim(self: DecCfg) u32 {
        return self.heads * self.head_dim;
    }
    /// RotaryEmbeddingND(dim_head * rope_dim_ratio) over `rope_axes` axes: the inv_freq
    /// arange step is 2*n_dim/dim, so the count is ceil(dim / (2*n_dim)).
    pub fn ropeFreqs(self: DecCfg) u32 {
        const rd: u32 = @intFromFloat(@as(f64, @floatFromInt(self.head_dim)) * self.rope_dim_ratio);
        return (rd + 2 * self.rope_axes - 1) / (2 * self.rope_axes);
    }
    /// Rotated width per head: axes x freqs x 2 (split-half pairing).
    pub fn rotDim(self: DecCfg) u32 {
        return self.ropeFreqs() * self.rope_axes * 2;
    }
    pub fn outPatchDim(self: DecCfg) u32 {
        return self.out_channels * self.patch_size_t * self.patch_size * self.patch_size;
    }
};

// ── Reference geometry (ref2va inputs -> canvases, latent grids, condition rows) ───────────
//
// Pure arithmetic, here rather than in `h3.zig` so the scheduler's bill can price a reference set
// from the request alone: `config.billRequest` must reach no MLX, and the row and transient terms it
// publishes have to be the SAME arithmetic the live path spends.

pub const CANVAS_MULTIPLE: u32 = 32;
pub const BASE_SHORT_EDGE: u32 = 768;
pub const MAX_PIXELS: u32 = 768 * 1344;

pub const Canvas = struct { w: u32, h: u32 };

/// 768-short-edge canvas under the 768*1344 area cap, each axis rounded to 32.
/// Note this UPSCALES a small input (640x480 -> 1024x768): it normalizes to the
/// model's native short edge. Applied to ref2va REFERENCE videos only — the
/// target canvas comes straight from the request.
pub fn adaptCanvas(w: u32, h: u32) Canvas {
    const fw: f64 = @floatFromInt(w);
    const fh: f64 = @floatFromInt(h);
    const ratio = fw / fh;
    const base: f64 = @floatFromInt(BASE_SHORT_EDGE);
    var nom_w: f64 = if (ratio >= 1.0) base * ratio else base;
    var nom_h: f64 = if (ratio >= 1.0) base else base / ratio;

    const cap: f64 = @floatFromInt(MAX_PIXELS);
    if (nom_w * nom_h > cap) {
        const s = @sqrt(cap / (nom_w * nom_h));
        nom_w *= s;
        nom_h *= s;
    }
    const m: f64 = @floatFromInt(CANVAS_MULTIPLE);
    return .{
        .w = @max(CANVAS_MULTIPLE, @as(u32, @intFromFloat(vision.roundHalfEven(nom_w / m) * m))),
        .h = @max(CANVAS_MULTIPLE, @as(u32, @intFromFloat(vision.roundHalfEven(nom_h / m) * m))),
    };
}

/// ref2va reference-image sizing. `match` scales (DOWN only) to the
/// generation's pixel AREA; `max` scales to a 2048 short edge for identity
/// fidelity. Reference tokens ride through EVERY sampling step, so `max` is
/// several times slower — that is a user-facing fact, not an implementation
/// detail, and the request docs say so.
pub const RefImageSizing = enum { match, max };
pub const REF_IMAGE_SHORT_EDGE: u32 = 2048;

fn snap32(v: f64) u32 {
    const m: f64 = @floatFromInt(CANVAS_MULTIPLE);
    const r = vision.roundHalfEven(v / m) * m;
    return @max(CANVAS_MULTIPLE, @as(u32, @intFromFloat(r)));
}

/// The canvas a reference IMAGE is resized to before it is VAE-encoded and fed
/// to the vision tower. Never upscales (`min(1.0, …)`) — inventing detail for
/// a reference is worse than giving the model fewer tokens.
pub fn refImageCanvas(w: u32, h: u32, gen_w: u32, gen_h: u32, mode: RefImageSizing) Canvas {
    const fw: f64 = @floatFromInt(w);
    const fh: f64 = @floatFromInt(h);
    const scale = switch (mode) {
        .match => @min(1.0, @sqrt((@as(f64, @floatFromInt(gen_w)) * @as(f64, @floatFromInt(gen_h))) / (fw * fh))),
        .max => @min(1.0, @as(f64, @floatFromInt(REF_IMAGE_SHORT_EDGE)) / @as(f64, @floatFromInt(@min(w, h)))),
    };
    return .{ .w = snap32(fw * scale), .h = snap32(fh * scale) };
}

/// The canvas a reference VIDEO is resized to. `adaptCanvas` normalizes to the
/// model's 768 short edge, which UPSCALES a small clip; the reference node
/// declines that and falls back to plain /32 rounding, so a reference video is
/// never enlarged.
pub fn refVideoCanvas(w: u32, h: u32) Canvas {
    const c = adaptCanvas(w, h);
    if (w * h < c.w * c.h) {
        return .{ .w = snap32(@floatFromInt(w)), .h = snap32(@floatFromInt(h)) };
    }
    return c;
}

pub const MAX_REF_IMAGES: usize = 9;
pub const MAX_REF_VIDEOS: usize = 3;
pub const MAX_REF_AUDIOS: usize = 3;
/// MiniMax's own limit is 12 files ACROSS all types, which the three per-type
/// caps do not express — they sum to 15, so a set can clear every one of them
/// and still be a set the model was never given.
pub const MAX_REF_TOTAL: usize = 12;

/// The reference node's floor: below 5 frames (~0.2 s at 24 fps) there is not
/// one latent frame to condition on.
pub const MIN_REF_VIDEO_FRAMES: u32 = 5;

/// Snap DOWN to the same ladder, with the model's 5-frame floor. A ref2va
/// reference video is TRIMMED rather than padded — the reference node drops
/// frames off the end (`while n % 17 != 5: n -= 1`) because inventing frames
/// for a reference would condition on content the user never supplied.
pub fn alignRefFrameCount(n: u32) u32 {
    if (n < 5) return 0; // below the floor: not a usable reference
    var v = n;
    while (v % 17 != 5) v -= 1;
    return v;
}

/// Latent audio frames for a sample count — the encoder right-pads to a whole
/// frame, so this rounds UP.
pub fn audioLatentFrames(samples: u32) u32 {
    const hop: u32 = 800; // minimax_h3_audio.HOP_LENGTH
    return (samples + hop - 1) / hop;
}

/// One reference as the REQUEST describes it, before anything is decoded.
pub const RefInput = struct {
    kind: enum { image, video, audio },
    /// image / video: the supplied pixel dimensions.
    w: u32 = 0,
    h: u32 = 0,
    /// video: how many source frames were supplied (at 24 fps).
    frames: u32 = 0,
    /// audio (standalone, or a video's soundtrack): samples AT THE VAE's
    /// 32 kHz rate, i.e. after any resample.
    audio_samples: u32 = 0,
    /// video only: index into the request's `ref_video_audios`, if one was
    /// supplied for this video.
    soundtrack_samples: ?u32 = null,
};

/// A reference resolved to everything the layout, the presentation and the
/// encoders need.
pub const ResolvedRef = struct {
    kind: enum { image, video, audio },
    /// 1-based and PER TYPE: the prompt says `<Picture 2>` for the second
    /// image even if a video came between them.
    ordinal: u32,
    /// Index back into the request's own per-type list, so the caller can find
    /// the bytes it must decode.
    src_index: usize,
    canvas: Canvas = .{ .w = 0, .h = 0 },
    /// video: frames after snapping DOWN to the 17k+5 ladder.
    frames: u32 = 0,
    latent_t: u32 = 0,
    latent_h: u32 = 0,
    latent_w: u32 = 0,
    /// Latent audio frames: a video's soundtrack or a standalone audio.
    audio_t: u32 = 0,
    /// The `<Audio j>` ordinal a video's soundtrack takes — a soundtrack is
    /// LABELLED like a standalone audio and shares its counter.
    audio_ordinal: u32 = 0,
};

/// One ref2va reference block, in REQUEST order. The reference orders them
/// images → videos → standalone audio, and a video's soundtrack packs
/// immediately BEFORE its own video rows (sharing the block's cursor origin),
/// which is why a soundtracked video is one block and not two.
pub const RefBlock = struct {
    kind: enum { image, audio, video },
    /// image / video: the block's OWN latent grid, which need not match the
    /// target's — every reference carries its own aspect.
    latent_h: u32 = 0,
    latent_w: u32 = 0,
    /// video only.
    latent_t: u32 = 0,
    /// Audio latent frames: a video block's soundtrack, or a standalone audio.
    /// Zero means the block contributes no audio rows at all.
    audio_t: u32 = 0,
};

/// The DiT block a resolved reference becomes. `resolveRefs` builds its own
/// `blocks` through this, so the generation path can go ref -> block without a
/// second mapping that could drift from it.
pub fn refBlockFor(r: ResolvedRef) RefBlock {
    return switch (r.kind) {
        .image => .{ .kind = .image, .latent_h = r.latent_h, .latent_w = r.latent_w },
        .audio => .{ .kind = .audio, .audio_t = r.audio_t },
        .video => .{
            .kind = .video,
            .latent_t = r.latent_t,
            .latent_h = r.latent_h,
            .latent_w = r.latent_w,
            .audio_t = r.audio_t,
        },
    };
}

/// Rows one latent frame of a reference block contributes.
/// Source-frame indices Qwen sees for a reference video: every 12th frame, i.e. 2 fps out of 24.
pub fn qwenFrameStride() u32 {
    return FPS / 2;
}

/// Frames the vision tower actually reads: the ladder's frames cut to the 2 fps stride, rounded up.
pub fn qwenSampledFrames(aligned_frames: u32) u32 {
    const stride = qwenFrameStride();
    return (aligned_frames + stride - 1) / stride;
}

pub fn refFrameRows(b: RefBlock) u32 {
    return (b.latent_h / PATCH_H) * (b.latent_w / PATCH_W);
}

/// DiT rows ref2va blocks add beyond the target-only `config.requestRows` estimate.
///
/// Widened to u64 and saturating: a `ref_mod_paths` header is not capped, and a u32 product of a large
/// grid by a large `latent_t` wraps to a TINY bill — the reserve and the step estimate would agree on a
/// number the conditioning rows then blow past.
pub fn refCondRows(refs: []const RefBlock) u64 {
    var n: u64 = 0;
    for (refs) |b| {
        // Saturating everywhere: a ref-mod header is unvalidated, and a wrapped product would bill a
        // huge block as a tiny one.
        const rows = @as(u64, b.latent_h / PATCH_H) *| @as(u64, b.latent_w / PATCH_W);
        switch (b.kind) {
            .image => n +|= rows,
            .audio => {
                if (b.audio_t > 0) n +|= @as(u64, b.audio_t) *| 2;
            },
            .video => {
                if (b.audio_t > 0) n +|= @as(u64, b.audio_t) *| 2;
                n +|= @as(u64, b.latent_t) *| rows;
            },
        }
    }
    return n;
}

// ── tests ──

test "h3 encode lift: twice the tile pass where the headroom holds it, less where not, never on a small-RAM Mac" {
    const GB: u64 = 1 << 30;
    try std.testing.expectEqual(2 * encodePassBytes(), encodeLiftBytes(36 * GB, 200 * GB));
    try std.testing.expectEqual(5 * GB, encodeLiftBytes(36 * GB, 5 * GB));
    try std.testing.expectEqual(@as(u64, 0), encodeLiftBytes(16 * GB, 200 * GB));
}
