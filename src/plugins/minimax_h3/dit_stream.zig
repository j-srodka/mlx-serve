//! Phosphene-style DiT block weight streaming: header-only tensor ranges, fixed slot pool, preadv workers.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const io_expert = @import("../../sdk/weights/streamed/expert/io.zig");
const mage_flow = @import("../mage_flow/mage_flow.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");

const MfLinear = mage_flow.MfLinear;
const S = mlx.mlx_stream;
const testing = std.testing;
const stream_io = std.Io.Threaded.global_single_threaded.io();

/// Test-only. Production leaves both fields null.
var init_fault: struct {
    slot_inserts: ?usize = null,
    spawn_index: ?usize = null,
} = .{};
const TensorMap = std.StringHashMapUnmanaged;

fn tensorKey(a: std.mem.Allocator, part: []const u8, param: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}\x1f{s}", .{ part, param });
}

const SlotReadiness = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = true,
    failed: bool = false,

    fn reset(self: *SlotReadiness) void {
        self.mu.lockUncancelable(stream_io);
        self.done = false;
        self.failed = false;
        self.mu.unlock(stream_io);
    }

    fn set(self: *SlotReadiness) void {
        self.mu.lockUncancelable(stream_io);
        self.done = true;
        self.cond.broadcast(stream_io);
        self.mu.unlock(stream_io);
    }

    fn setFailed(self: *SlotReadiness) void {
        self.mu.lockUncancelable(stream_io);
        self.failed = true;
        self.done = true;
        self.cond.broadcast(stream_io);
        self.mu.unlock(stream_io);
    }

    fn wait(self: *SlotReadiness) bool {
        self.mu.lockUncancelable(stream_io);
        defer self.mu.unlock(stream_io);
        while (!self.done) self.cond.waitUncancelable(stream_io, &self.mu);
        return self.failed;
    }
};

pub const Part = enum { qkv, out, fc1, fc2 };
pub const Param = enum { weight, scales, biases, bias };

pub const FileDtype = enum { u32, bf16, f32, other };

pub const TensorSpec = struct {
    shape: [2]u64,
    dtype: FileDtype,
    offset: u64,
    nbytes: u64,
};

pub const Policy = struct {
    prefetch: u32 = 1,
    workers: u32 = 4,
    nocache: bool = true,
    pipeline: bool = true,
    resident_blocks: []const u32 = &.{},
    resident_parts: []const Part = &.{},

    pub fn slotCount(self: Policy, streamed_blocks: u32) u32 {
        if (streamed_blocks == 0) return 0;
        const pipe: u32 = if (self.pipeline) 1 else 0;
        const n = self.prefetch + 1 + pipe;
        return @min(n, streamed_blocks);
    }
};

pub const Index = struct {
    arena: std.heap.ArenaAllocator,
    tensors: std.StringArrayHashMapUnmanaged(TensorSpec),

    pub fn deinit(self: *Index) void {
        self.arena.deinit();
    }

    pub fn get(self: *const Index, key: []const u8) ?TensorSpec {
        return self.tensors.get(key);
    }
};

/// Header-only scan of one DiT safetensors file (no tensor bytes read).
pub fn scanHeader(a: std.mem.Allocator, abs_path: []const u8) !Index {
    const pathz = try a.dupeSentinel(u8, abs_path, 0);
    defer a.free(pathz);
    const fd = io_expert.openUncached(pathz.ptr, null) catch return error.DitStreamFile;
    defer fd.close();

    var lenb: [8]u8 = undefined;
    if (fd.size < 8 or std.c.pread(fd.fd, &lenb, 8, 0) != 8) return error.DitStreamTruncated;
    const hlen = std.mem.readInt(u64, &lenb, .little);
    if (hlen > fd.size - 8 or hlen > 256 << 20) return error.DitStreamTruncated;
    const hbuf = try a.alloc(u8, @intCast(hlen));
    defer a.free(hbuf);
    if (std.c.pread(fd.fd, hbuf.ptr, hbuf.len, 8) != @as(isize, @intCast(hlen))) return error.DitStreamTruncated;

    // The map and its keys live in `idx.arena`. Allocating on a local arena and
    // then copying it leaves `idx` with a snapshot that does not own those bytes.
    var idx: Index = .{ .arena = std.heap.ArenaAllocator.init(a), .tensors = .empty };
    errdefer idx.deinit();
    const ar = idx.arena.allocator();
    const hdr = std.json.parseFromSliceLeaky(std.json.Value, ar, hbuf, .{}) catch return error.DitStreamHeader;
    if (hdr != .object) return error.DitStreamHeader;

    const base: u64 = 8 + hlen;
    var it = hdr.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        const v = kv.value_ptr.*;
        if (v != .object) return error.DitStreamHeader;
        const spec = try metaToSpec(ar, v, base, fd.size);
        const gop = try idx.tensors.getOrPut(ar, kv.key_ptr.*);
        gop.key_ptr.* = try ar.dupe(u8, kv.key_ptr.*);
        gop.value_ptr.* = spec;
    }
    return idx;
}

/// Block-streamed DiT packs must ship affine block quant linears; VSA/bf16/factored layouts are refused by name.
pub fn refuseUnsupportedPack(a: std.mem.Allocator, idx: *const Index, num_layers: u32, vsa: bool, two_time: bool) ?[]const u8 {
    if (vsa) return "dit_streaming does not support VSA (FastH3 Omni) packs";
    if (two_time) return "dit_streaming does not support factored two-time packs";
    var plan = planStreamed(a, idx, num_layers, .{}) catch return "dit_streaming could not plan this checkpoint";
    defer plan.deinit(a);
    for (plan.streamed) |b| {
        for (plan.by_block[b].items) |t| {
            if (t.spec.dtype != .u32 and std.mem.eql(u8, t.param, "weight")) return "dit_streaming requires affine-quantized DiT blocks (8-bit packs); this checkpoint uses an unsupported weight dtype";
        }
    }
    return null;
}

pub const StreamTensor = struct { part_path: []const u8, param: []const u8, spec: TensorSpec };
pub const BlockPlan = std.ArrayListUnmanaged(StreamTensor);

pub const Plan = struct {
    /// block index -> tensors to stream for that block
    by_block: []BlockPlan,
    streamed: []u32,
    block_stream_bytes: u64,
    non_block_bytes: u64,
    dit_total_bytes: u64,
    policy: Policy,

    pub fn deinit(self: *Plan, a: std.mem.Allocator) void {
        for (self.by_block) |*bp| bp.deinit(a);
        a.free(self.by_block);
        a.free(self.streamed);
    }
};

pub fn planStreamed(a: std.mem.Allocator, idx: *const Index, num_layers: u32, policy: Policy) !Plan {
    var by_block = try a.alloc(BlockPlan, num_layers);
    for (by_block) |*bp| bp.* = .empty;
    var streamed: std.ArrayListUnmanaged(u32) = .empty;
    var block_stream_bytes: u64 = 0;
    var non_block_bytes: u64 = 0;
    var dit_total: u64 = 0;

    var resident_blocks = std.AutoHashMap(u32, void).init(a);
    defer resident_blocks.deinit();
    for (policy.resident_blocks) |b| try resident_blocks.put(b, {});

    var resident_parts = std.AutoHashMap(Part, void).init(a);
    defer resident_parts.deinit();
    for (policy.resident_parts) |p| try resident_parts.put(p, {});

    var it = idx.tensors.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        const nbytes = e.value_ptr.nbytes;
        dit_total += nbytes;
        const bk = parseBlockKey(key) orelse {
            non_block_bytes += nbytes;
            continue;
        };
        if (bk.block >= num_layers) continue;
        if (resident_blocks.contains(bk.block)) {
            non_block_bytes += nbytes;
            continue;
        }
        if (resident_parts.contains(bk.part)) {
            non_block_bytes += nbytes;
            continue;
        }
        if (!isStreamParam(bk.param)) continue;
        const part_path = partPath(bk.part);
        try by_block[bk.block].append(a, .{
            .part_path = part_path,
            .param = paramName(bk.param),
            .spec = e.value_ptr.*,
        });
    }

    for (0..num_layers) |bi| {
        const b: u32 = @intCast(bi);
        if (by_block[bi].items.len == 0) continue;
        try streamed.append(a, b);
        var max_block: u64 = 0;
        for (by_block[bi].items) |t| max_block += t.spec.nbytes;
        block_stream_bytes = @max(block_stream_bytes, max_block);
    }

    return .{
        .by_block = by_block,
        .streamed = try streamed.toOwnedSlice(a),
        .block_stream_bytes = block_stream_bytes,
        .non_block_bytes = non_block_bytes,
        .dit_total_bytes = dit_total,
        .policy = policy,
    };
}

pub fn skipStreamedKey(key: []const u8, plan: *const Plan) bool {
    const bk = parseBlockKey(key) orelse return false;
    if (bk.block >= plan.by_block.len) return false;
    if (plan.by_block[bk.block].items.len == 0) return false;
    if (!isStreamParam(bk.param)) return false;
    return true;
}

var load_skip_plan: ?*const Plan = null;

pub fn setLoadSkipPlan(p: ?*const Plan) void {
    load_skip_plan = p;
}

pub fn loadSkipKey(key: []const u8) bool {
    const p = load_skip_plan orelse return false;
    return skipStreamedKey(key, p);
}

pub const SlotArrays = struct {
    arrays: TensorMap(mlx.mlx_array),
    staging: TensorMap([]u8),
    block: ?u32 = null,
    in_use: bool = false,
    read_done: SlotReadiness = .{},
};

pub const BlockStreamer = struct {
    allocator: std.mem.Allocator,
    path: [:0]u8,
    fd: io_expert.UncachedFd,
    plan: Plan,
    slots: []SlotArrays,
    template: TensorMap(TensorSpec),
    key_arena: std.heap.ArenaAllocator,
    slot_bytes: u64,
    workers: []std.Thread,
    work: std.Io.Condition = .init,
    work_lock: std.Io.Mutex = .init,
    shutdown: bool = false,
    pending: std.ArrayListUnmanaged(struct { block: u32, slot: *SlotArrays }) = .empty,
    bytes_read: u64 = 0,
    wait_ns: u64 = 0,
    read_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    workers_started: usize = 0,

    pub fn init(a: std.mem.Allocator, dit_path: []const u8, num_layers: u32, policy: Policy, s: S) !*BlockStreamer {
        var header = try scanHeader(a, dit_path);
        defer header.deinit();
        // One owner. `handed` is set only after `self` holds every resource, so the
        // early frees and `deinit` never run on the same handles.
        var plan = try planStreamed(a, &header, num_layers, policy);
        var handed = false;
        errdefer if (!handed) plan.deinit(a);
        const pathz = try a.dupeSentinel(u8, dit_path, 0);
        errdefer if (!handed) a.free(pathz);
        const fd = try io_expert.openUncached(pathz.ptr, null);
        errdefer if (!handed) fd.close();

        var key_arena = std.heap.ArenaAllocator.init(a);
        errdefer if (!handed) key_arena.deinit();
        const kar = key_arena.allocator();
        var template: TensorMap(TensorSpec) = .empty;
        errdefer if (!handed) template.deinit(kar);
        for (plan.streamed) |b| {
            for (plan.by_block[b].items) |t| {
                const k = try tensorKey(kar, t.part_path, t.param);
                const gop = try template.getOrPut(kar, k);
                if (!gop.found_existing) gop.value_ptr.* = t.spec else if (!specsEqual(gop.value_ptr.*, t.spec)) return error.DitStreamShapeMismatch;
            }
        }

        const nslots = policy.slotCount(@intCast(plan.streamed.len));
        const slots = try a.alloc(SlotArrays, nslots);
        errdefer if (!handed) a.free(slots);
        for (slots) |*sl| sl.* = .{ .arrays = .empty, .staging = .empty, .read_done = .{ .done = true } };
        errdefer if (!handed) for (slots) |*sl| freeSlotArrays(a, sl);

        var slot_bytes: u64 = 0;
        var inserts: usize = 0;
        var kit = template.keyIterator();
        while (kit.next()) |key| {
            const spec = template.get(key.*).?;
            slot_bytes += spec.nbytes;
            for (slots) |*sl| {
                if (init_fault.slot_inserts) |n| if (inserts == n) return error.DitStreamInitFault;
                const arr = try zerosForSpec(spec, s);
                const dup_k = a.dupe(u8, key.*) catch |e| {
                    _ = mlx.mlx_array_free(arr);
                    return e;
                };
                sl.arrays.put(a, dup_k, arr) catch |e| {
                    a.free(dup_k);
                    _ = mlx.mlx_array_free(arr);
                    return e;
                };
                const stage = a.alloc(u8, @intCast(spec.nbytes)) catch |e| return e;
                const dup_k2 = a.dupe(u8, key.*) catch |e| {
                    a.free(stage);
                    return e;
                };
                sl.staging.put(a, dup_k2, stage) catch |e| {
                    a.free(dup_k2);
                    a.free(stage);
                    return e;
                };
                inserts += 1;
            }
        }

        const nw = if (nslots > 0) @min(policy.workers, @as(u32, 4)) else 0;
        const workers = if (nw > 0) try a.alloc(std.Thread, nw) else @as([]std.Thread, &.{});
        errdefer if (!handed and nw > 0) a.free(workers);
        const self = try a.create(BlockStreamer);
        self.* = .{
            .allocator = a,
            .path = pathz,
            .fd = fd,
            .plan = plan,
            .slots = slots,
            .template = template,
            .key_arena = key_arena,
            .slot_bytes = slot_bytes,
            .workers = workers,
            .workers_started = 0,
        };
        handed = true;
        // Join is registered before the first spawn. A later failure joins whoever started.
        errdefer self.deinit();
        for (self.workers, 0..) |*t, i| {
            if (init_fault.spawn_index) |n| if (i == n) return error.DitStreamInitFault;
            t.* = try std.Thread.spawn(.{}, workerMain, .{self});
            self.workers_started += 1;
        }
        var primed: u32 = 0;
        while (primed < nslots and primed < self.plan.streamed.len) : (primed += 1) {
            try self.scheduleRead(self.plan.streamed[primed], &self.slots[primed]);
        }
        return self;
    }

    fn joinWorkers(self: *BlockStreamer) void {
        self.work_lock.lockUncancelable(stream_io);
        self.shutdown = true;
        self.work.broadcast(stream_io);
        self.work_lock.unlock(stream_io);
        for (self.workers[0..self.workers_started]) |t| t.join();
        self.workers_started = 0;
    }

    fn freeSlotArrays(a: std.mem.Allocator, sl: *SlotArrays) void {
        var it = sl.arrays.iterator();
        while (it.next()) |e| {
            _ = mlx.mlx_array_free(e.value_ptr.*);
            a.free(e.key_ptr.*);
        }
        sl.arrays.deinit(a);
        var st = sl.staging.iterator();
        while (st.next()) |e| {
            a.free(e.value_ptr.*);
            a.free(e.key_ptr.*);
        }
        sl.staging.deinit(a);
    }

    pub fn deinit(self: *BlockStreamer) void {
        self.joinWorkers();
        self.allocator.free(self.workers);
        self.pending.deinit(self.allocator);
        for (self.slots) |*sl| {
            var it = sl.arrays.iterator();
            while (it.next()) |e| {
                _ = mlx.mlx_array_free(e.value_ptr.*);
                self.allocator.free(e.key_ptr.*);
            }
            sl.arrays.deinit(self.allocator);
            var st = sl.staging.iterator();
            while (st.next()) |e| {
                self.allocator.free(e.value_ptr.*);
                self.allocator.free(e.key_ptr.*);
            }
            sl.staging.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        // template buckets were grown with the key arena, not `self.allocator`.
        self.template.deinit(self.key_arena.allocator());
        self.key_arena.deinit();
        self.plan.deinit(self.allocator);
        self.fd.close();
        self.allocator.free(self.path);
        self.allocator.destroy(self);
    }

    pub fn acquire(self: *BlockStreamer, block: u32) !void {
        if (block >= self.plan.by_block.len or self.plan.by_block[block].items.len == 0) return;
        const slot = try self.slotFor(block);
        var sw = io_util.Stopwatch.init(stream_io);
        if (slot.read_done.wait()) return error.DitStreamRead;
        const waited: u64 = sw.read();
        self.wait_ns += waited;
        try self.uploadSlot(block, slot);
        self.bytes_read += self.slotBytesFor(block);
        slot.in_use = true;
        self.queuePrefetch(block);
    }

    pub fn release(self: *BlockStreamer, block: u32) void {
        if (block >= self.plan.by_block.len or self.plan.by_block[block].items.len == 0) return;
        if (self.slotForSync(block)) |slot| {
            slot.block = null;
            slot.in_use = false;
        }
    }

    pub fn tensorsFor(self: *BlockStreamer, block: u32) ?*const SlotArrays {
        return self.slotForSync(block);
    }

    pub fn logDenoiseStats(self: *const BlockStreamer) void {
        const gib = @as(f64, @floatFromInt(self.bytes_read)) / (1024.0 * 1024.0 * 1024.0);
        log.info("[minimax-h3] dit stream: {:.2} GiB read, wait {:.1} ms, read {:.1} ms\n", .{
            gib,
            @as(f64, @floatFromInt(self.wait_ns)) / 1e6,
            @as(f64, @floatFromInt(self.read_ns.load(.monotonic))) / 1e6,
        });
    }

    fn slotBytesFor(self: *const BlockStreamer, block: u32) u64 {
        var n: u64 = 0;
        for (self.plan.by_block[block].items) |t| n += t.spec.nbytes;
        return n;
    }

    fn slotFor(self: *BlockStreamer, block: u32) !*SlotArrays {
        if (self.slotForSync(block)) |s| return s;
        const free = self.freeSlot() orelse return error.DitStreamNoSlot;
        try self.scheduleRead(block, free);
        return free;
    }

    fn slotForSync(self: *BlockStreamer, block: u32) ?*SlotArrays {
        for (self.slots) |*sl| if (sl.block == block) return sl;
        return null;
    }

    fn freeSlot(self: *BlockStreamer) ?*SlotArrays {
        for (self.slots) |*sl| if (sl.block == null and !sl.in_use) return sl;
        return null;
    }

    fn scheduleRead(self: *BlockStreamer, block: u32, slot: *SlotArrays) !void {
        slot.block = block;
        slot.read_done.reset();
        self.work_lock.lockUncancelable(stream_io);
        self.pending.append(self.allocator, .{ .block = block, .slot = slot }) catch {
            slot.block = null;
            slot.read_done.setFailed();
            self.work_lock.unlock(stream_io);
            return error.OutOfMemory;
        };
        self.work.broadcast(stream_io);
        self.work_lock.unlock(stream_io);
    }

    fn queuePrefetch(self: *BlockStreamer, after: u32) void {
        var nxt = after;
        var left = self.slots.len - 1;
        while (left > 0) : (left -= 1) {
            nxt = self.nextStreamed(nxt) orelse break;
            if (nxt == after) break;
            if (self.slotForSync(nxt) != null) break;
            const free = self.freeSlot() orelse break;
            self.scheduleRead(nxt, free) catch {
                free.read_done.setFailed();
                break;
            };
        }
    }

    fn nextStreamed(self: *const BlockStreamer, block: u32) ?u32 {
        for (self.plan.streamed) |b| if (b > block) return b;
        return if (self.plan.streamed.len > 0) self.plan.streamed[0] else null;
    }

    fn workerMain(self: *BlockStreamer) void {
        while (true) {
            self.work_lock.lockUncancelable(stream_io);
            while (self.pending.items.len == 0 and !self.shutdown) self.work.waitUncancelable(stream_io, &self.work_lock);
            if (self.shutdown and self.pending.items.len == 0) {
                self.work_lock.unlock(stream_io);
                return;
            }
            const job = self.pending.orderedRemove(0);
            self.work_lock.unlock(stream_io);

            var sw = io_util.Stopwatch.init(stream_io);
            self.readBlock(job.block, job.slot) catch {
                job.slot.read_done.setFailed();
                continue;
            };
            _ = self.read_ns.fetchAdd(sw.read(), .monotonic);
            job.slot.read_done.set();
        }
    }

    fn readBlock(self: *BlockStreamer, block: u32, slot: *SlotArrays) !void {
        for (self.plan.by_block[block].items) |t| {
            const k = try tensorKey(self.allocator, t.part_path, t.param);
            defer self.allocator.free(k);
            const stage = slot.staging.get(k) orelse return error.DitStreamStaging;
            if (stage.len != t.spec.nbytes) return error.DitStreamStaging;
            var done: u64 = 0;
            while (done < t.spec.nbytes) {
                const n = std.c.pread(self.fd.fd, stage.ptr + done, stage.len - done, @intCast(t.spec.offset + done));
                if (n <= 0) return error.DitStreamRead;
                done += @intCast(n);
            }
        }
    }

    /// MLX upload runs on the inference thread (acquire), not on preadv workers.
    fn uploadSlot(self: *BlockStreamer, block: u32, slot: *SlotArrays) !void {
        for (self.plan.by_block[block].items) |t| {
            const k = try tensorKey(self.allocator, t.part_path, t.param);
            defer self.allocator.free(k);
            const stage = slot.staging.get(k) orelse return error.DitStreamStaging;
            const arr = slot.arrays.get(k) orelse return error.DitStreamStaging;
            try uploadBytes(arr, stage, t.spec);
        }
    }
};

/// Copy staging bytes into an already-eval'd slot array (unified memory). Do not
/// wrap a fresh `mlx_array_new_data` and free the host buffer: eval does not
/// always copy before return, and a CPU-stream replace hung the first denoise.
fn uploadBytes(arr: mlx.mlx_array, bytes: []const u8, spec: TensorSpec) !void {
    try mlx.check(mlx.mlx_array_eval(arr));
    const n = mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr);
    if (n != bytes.len or n != spec.nbytes) return error.DitStreamStaging;
    const p = mlx.mlx_array_data_uint8(arr) orelse return error.DitStreamStaging;
    @memcpy(@constCast(p)[0..n], bytes);
}

fn specsEqual(a: TensorSpec, b: TensorSpec) bool {
    return a.nbytes == b.nbytes and a.dtype == b.dtype and a.shape[0] == b.shape[0] and a.shape[1] == b.shape[1];
}

/// Metadata-only quant linear; arrays stay null until `streamAttachBlock`.
/// Full-size zeros here kept a whole DiT of GPU buffers, so streaming never
/// dropped residency and the first denoise eval hung.
pub fn placeholderLinear(_: std.mem.Allocator, w: TensorSpec, sc: TensorSpec, bi: TensorSpec, in_features: u32, dtype: mlx.mlx_dtype, _: S) !MfLinear {
    _ = bi;
    const w_cols: u32 = @intCast(w.shape[1]);
    const s_cols: u32 = @intCast(sc.shape[1]);
    const bits: u32 = @intCast(@divExact(32 * w_cols, in_features));
    const gs: u32 = @intCast(@divExact(in_features, s_cols));
    const none = mlx.mlx_array{ .ctx = null };
    return .{
        .quantized = true,
        .w = none,
        .scales = none,
        .biases = none,
        .dtype = dtype,
        .bits = bits,
        .group_size = gs,
    };
}

pub fn specFor(items: []const StreamTensor, part: []const u8, param: []const u8) ?TensorSpec {
    for (items) |t| if (std.mem.eql(u8, t.part_path, part) and std.mem.eql(u8, t.param, param)) return t.spec;
    return null;
}

fn zerosForSpec(spec: TensorSpec, stream: S) !mlx.mlx_array {
    const dt: mlx.mlx_dtype = switch (spec.dtype) {
        .u32 => .uint32,
        .bf16 => .bfloat16,
        .f32 => .float32,
        .other => return error.DitStreamDtype,
    };
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&o, &[_]c_int{ @intCast(spec.shape[0]), @intCast(spec.shape[1]) }, 2, dt, stream));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

const ParsedKey = struct { block: u32, part: Part, param: Param };

fn parseBlockKey(key: []const u8) ?ParsedKey {
    if (!std.mem.startsWith(u8, key, "blocks.")) return null;
    var rest = key["blocks.".len..];
    const dot = std.mem.indexOf(u8, rest, ".") orelse return null;
    const block = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    rest = rest[dot + 1 ..];
    const picked: struct { prefix: []const u8, part: Part } = if (std.mem.startsWith(u8, rest, "attn.qkv_proj."))
        .{ .prefix = "attn.qkv_proj.", .part = .qkv }
    else if (std.mem.startsWith(u8, rest, "attn.out_proj."))
        .{ .prefix = "attn.out_proj.", .part = .out }
    else if (std.mem.startsWith(u8, rest, "mlp.fc1."))
        .{ .prefix = "mlp.fc1.", .part = .fc1 }
    else if (std.mem.startsWith(u8, rest, "mlp.fc2."))
        .{ .prefix = "mlp.fc2.", .part = .fc2 }
    else
        return null;
    const part = picked.part;
    const param_str = rest[picked.prefix.len..];
    const param: Param = if (std.mem.eql(u8, param_str, "weight"))
        .weight
    else if (std.mem.eql(u8, param_str, "scales"))
        .scales
    else if (std.mem.eql(u8, param_str, "biases"))
        .biases
    else if (std.mem.eql(u8, param_str, "bias"))
        .bias
    else
        return null;
    return .{ .block = block, .part = part, .param = param };
}

fn isStreamParam(p: Param) bool {
    return p == .weight or p == .scales or p == .biases;
}

fn partPath(part: Part) []const u8 {
    return switch (part) {
        .qkv => "attn.qkv_proj",
        .out => "attn.out_proj",
        .fc1 => "mlp.fc1",
        .fc2 => "mlp.fc2",
    };
}

fn paramName(p: Param) []const u8 {
    return switch (p) {
        .weight => "weight",
        .scales => "scales",
        .biases => "biases",
        .bias => "bias",
    };
}

fn metaToSpec(a: std.mem.Allocator, v: std.json.Value, base: u64, file_size: u64) !TensorSpec {
    _ = a;
    if (v != .object) return error.DitStreamHeader;
    const dt = v.object.get("dtype") orelse return error.DitStreamHeader;
    const shape = v.object.get("shape") orelse return error.DitStreamHeader;
    const offs = v.object.get("data_offsets") orelse return error.DitStreamHeader;
    if (dt != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.DitStreamHeader;
    const file_dtype: FileDtype = if (std.mem.eql(u8, dt.string, "U32"))
        .u32
    else if (std.mem.eql(u8, dt.string, "BF16"))
        .bf16
    else if (std.mem.eql(u8, dt.string, "F32"))
        .f32
    else
        .other;
    const o = offs.array.items;
    if (o[0] != .integer or o[1] != .integer or o[0].integer < 0 or o[1].integer < o[0].integer) return error.DitStreamHeader;
    const start = base + @as(u64, @intCast(o[0].integer));
    const len: u64 = @intCast(o[1].integer - o[0].integer);
    if (start + len > file_size) return error.DitStreamTruncated;
    const sh: [2]u64 = if (shape.array.items.len == 2) shp: {
        var out: [2]u64 = undefined;
        for (shape.array.items, &out) |x, *d| {
            d.* = if (x == .integer and x.integer >= 0) @intCast(x.integer) else return error.DitStreamHeader;
        }
        break :shp out;
    } else blk: {
        var prod: u64 = 1;
        for (shape.array.items) |x| {
            const dim = if (x == .integer and x.integer >= 0) @as(u64, @intCast(x.integer)) else return error.DitStreamHeader;
            prod *|= dim;
        }
        break :blk .{ @max(prod, 1), 1 };
    };
    return .{ .shape = sh, .dtype = file_dtype, .offset = start, .nbytes = len };
}

test "dit stream: planStreamed marks block linears, not norms" {
    const a = testing.allocator;
    var idx: Index = .{ .arena = std.heap.ArenaAllocator.init(a), .tensors = .empty };
    defer idx.deinit();
    const ar = idx.arena.allocator();
    try idx.tensors.put(ar, "blocks.0.attn.qkv_proj.weight", .{ .shape = .{ 10, 20 }, .dtype = .u32, .offset = 100, .nbytes = 800 });
    try idx.tensors.put(ar, "blocks.0.norm1.weight", .{ .shape = .{ 1, 256 }, .dtype = .bf16, .offset = 900, .nbytes = 512 });
    try idx.tensors.put(ar, "video_patch_proj.weight", .{ .shape = .{ 4, 4 }, .dtype = .f32, .offset = 2000, .nbytes = 64 });

    var plan = try planStreamed(a, &idx, 2, .{});
    defer plan.deinit(a);
    try testing.expectEqual(@as(usize, 1), plan.streamed.len);
    try testing.expectEqual(@as(u32, 0), plan.streamed[0]);
    try testing.expect(plan.by_block[0].items.len == 1);
    try testing.expectEqual(@as(u64, 800), plan.block_stream_bytes);
    try testing.expectEqual(@as(u64, 576), plan.non_block_bytes);
}

test "dit stream: parseBlockKey reads param after dotted part paths" {
    const k = "blocks.0.attn.qkv_proj.weight";
    const p = parseBlockKey(k) orelse return error.TestExpectedEqual;
    try testing.expectEqual(@as(u32, 0), p.block);
    try testing.expect(p.part == .qkv);
    try testing.expect(p.param == .weight);
}

test "dit stream: skipStreamedKey matches planned tensors only" {
    const a = testing.allocator;
    var idx: Index = .{ .arena = std.heap.ArenaAllocator.init(a), .tensors = .empty };
    defer idx.deinit();
    const ar = idx.arena.allocator();
    try idx.tensors.put(ar, "blocks.1.mlp.fc2.scales", .{ .shape = .{ 8, 4 }, .dtype = .bf16, .offset = 0, .nbytes = 64 });
    var plan = try planStreamed(a, &idx, 3, .{});
    defer plan.deinit(a);
    try testing.expect(skipStreamedKey("blocks.1.mlp.fc2.scales", &plan));
    try testing.expect(!skipStreamedKey("blocks.1.mlp.fc2.bias", &plan));
    try testing.expect(!skipStreamedKey("blocks.0.mlp.fc2.scales", &plan));
}

fn writeMiniSafetensors(tmp: *std.testing.TmpDir, hdr_json: []const u8, data_pad: usize) ![]const u8 {
    const io = std.testing.io;
    const a = testing.allocator;
    var lenb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lenb, hdr_json.len, .little);
    var body = try a.alloc(u8, 8 + hdr_json.len + data_pad);
    defer a.free(body);
    @memcpy(body[0..8], &lenb);
    @memcpy(body[8 .. 8 + hdr_json.len], hdr_json);
    @memset(body[8 + hdr_json.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "t.safetensors", .data = body });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &pbuf);
    return try std.fmt.allocPrint(a, "{s}/t.safetensors", .{pbuf[0..root_len]});
}

test "dit stream: scanHeader indexes TE and non-block tensors" {
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr =
        \\{"model.layers.2.w":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]},"model.embed.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[32,48]},"blocks.0.attn.qkv_proj.weight":{"dtype":"U32","shape":[8,4],"data_offsets":[48,176]},"video_patch_proj.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[176,192]}}
    ;
    const path = try writeMiniSafetensors(&tmp, hdr, 192);
    defer a.free(path);
    var idx = try scanHeader(a, path);
    defer idx.deinit();
    try testing.expect(idx.tensors.count() == 4);
    try testing.expect(idx.get("model.embed.weight") != null);
    var plan = try planStreamed(a, &idx, 2, .{});
    defer plan.deinit(a);
    try testing.expect(plan.non_block_bytes >= 48);
}

test "dit stream: acquire fails after a truncated read" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr =
        \\{"blocks.0.attn.qkv_proj.weight":{"dtype":"U32","shape":[4,8],"data_offsets":[0,128]},"blocks.0.attn.qkv_proj.scales":{"dtype":"BF16","shape":[4,2],"data_offsets":[128,144]}}
    ;
    const path = try writeMiniSafetensors(&tmp, hdr, 0);
    defer a.free(path);
    const s = mlx.mlx_stream_new();
    _ = mlx.mlx_stream_free(s);
    // The span is past EOF, so the scan refuses it before a slot is uploaded.
    const err = BlockStreamer.init(a, path, 1, .{ .workers = 1, .prefetch = 0, .pipeline = false }, s);
    try testing.expectError(error.DitStreamTruncated, err);
}

test "dit stream: init joins a worker when a later spawn fails and frees a partial slot" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr =
        \\{"blocks.0.attn.qkv_proj.weight":{"dtype":"U32","shape":[2,2],"data_offsets":[0,16]},"blocks.0.attn.qkv_proj.scales":{"dtype":"BF16","shape":[2,2],"data_offsets":[16,24]}}
    ;
    const path = try writeMiniSafetensors(&tmp, hdr, 24);
    defer a.free(path);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    init_fault = .{ .spawn_index = 1 };
    defer init_fault = .{};
    const spawned = BlockStreamer.init(a, path, 1, .{ .workers = 2, .prefetch = 0, .pipeline = false }, s);
    try testing.expectError(error.DitStreamInitFault, spawned);

    init_fault = .{ .slot_inserts = 1 };
    const partial = BlockStreamer.init(a, path, 1, .{ .workers = 1, .prefetch = 0, .pipeline = false }, s);
    try testing.expectError(error.DitStreamInitFault, partial);
}

test "dit stream: placeholderLinear holds metadata only" {
    const w = TensorSpec{ .shape = .{ 32, 20 }, .dtype = .u32, .offset = 0, .nbytes = 2560 };
    const sc = TensorSpec{ .shape = .{ 32, 5 }, .dtype = .bf16, .offset = 0, .nbytes = 320 };
    const bi = TensorSpec{ .shape = .{ 32, 5 }, .dtype = .bf16, .offset = 0, .nbytes = 320 };
    const lin = try placeholderLinear(testing.allocator, w, sc, bi, 160, .bfloat16, undefined);
    try testing.expect(lin.quantized);
    try testing.expectEqual(@as(u32, 4), lin.bits);
    try testing.expectEqual(@as(u32, 32), lin.group_size);
    try testing.expect(lin.w.ctx == null);
    try testing.expect(lin.scales.ctx == null);
    try testing.expect(lin.biases.ctx == null);
}