//! Opt-in horizontal token pairing after block 3 (h3c contract). Refusals and
//! host-round-trip helpers; enter/leave hooks from `runBlocks` in h3.zig.
//! Contract ported from janishar/helmstudio `src/h3_dit.c` (Apache-2.0).

const std = @import("std");

pub const State = struct {
    paired: bool = false,

    pub fn enterAfterBlock3(self: *State) void {
        self.paired = true;
    }

    pub fn leaveBeforeRestore(self: *State) void {
        self.paired = false;
    }
};

pub fn tokenReductionRefusal(width: u32, height: u32, layers: ?u32, fast: bool) ?[]const u8 {
    const tw = width / 32;
    const th = height / 32;
    if (tw == 8 and th == 8) return "token_reduction is refused at 256x256 (8x8 tokens)";
    if (layers) |l| if (l <= 40) return "token_reduction with layers at or below 40 is refused";
    if (fast) return "token_reduction cannot be combined with fast: true";
    return null;
}

/// Odd target-video width leaves a singleton column (864→27, 416→13).
pub fn oddVideoTokenColumns(width: u32) bool {
    return (width / 32) % 2 == 1;
}

/// Restore timing: early restore before block 40 when step < 10.
pub fn restoreBlockIndex(step: u32, steps: u32) u32 {
    _ = steps;
    return if (step < 10) 40 else 30;
}

const testing = std.testing;

test "token reduction refusal at 256² and layers 40" {
    try testing.expect(tokenReductionRefusal(256, 256, null, false) != null);
    try testing.expect(tokenReductionRefusal(864, 480, 40, false) != null);
    try testing.expect(tokenReductionRefusal(864, 480, null, false) == null);
    try testing.expect(tokenReductionRefusal(864, 480, 45, false) == null);
}

test "token reduction odd width columns" {
    try testing.expect(oddVideoTokenColumns(864));
    try testing.expect(oddVideoTokenColumns(416));
    try testing.expect(!oddVideoTokenColumns(512));
}

test "token reduction restore block index" {
    try testing.expectEqual(@as(u32, 40), restoreBlockIndex(3, 6));
    try testing.expectEqual(@as(u32, 30), restoreBlockIndex(10, 30));
}