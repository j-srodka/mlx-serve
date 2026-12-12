//! Checkpoint names shared by streamed loading and its MLX-free budget.

const std = @import("std");

pub const Part = enum { qkv, out, fc1, fc2 };
pub const Param = enum { weight, scales, biases, bias };
pub const ParsedKey = struct { block: u32, part: Part, param: Param };

pub fn parseBlockKey(key: []const u8) ?ParsedKey {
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
    return .{ .block = block, .part = picked.part, .param = param };
}
