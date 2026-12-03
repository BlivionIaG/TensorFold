//! Layout guards: constants copied from each engine are checked against its source text so drift fails loudly.
const std = @import("std");
const layout = @import("../kv/layout.zig");
const g = @import("geometry.zig");
const metal = @import("metal.zig");
const plan = @import("plan.zig");

fn has(comptime text: []const u8, comptime needle: []const u8) !void {
    if (std.mem.indexOf(u8, text, needle) == null) {
        std.debug.print("layout guard: expected `{s}`\n", .{needle});
        return error.LayoutChanged;
    }
}

const Cfg = struct {
    layers: u32 = g.release.layers,
    pub fn isKvSource(_: Cfg, layer: u32) bool {
        return g.release.ratioOf(layer) != null;
    }
    pub fn compressRatio(_: Cfg, layer: u32) u32 {
        return g.release.ratioOf(layer).?;
    }
};

test "CUDA's cache families: record sizes, page, KV sources and ratios" {
    try std.testing.expectEqual(@as(u32, g.cuda_record_bytes), layout.compRowBytes(.fp8));
    try std.testing.expectEqual(@as(u32, g.cuda_index_fp8_bytes), layout.indexRowBytes(.fp8));
    try std.testing.expectEqual(@as(u32, g.cuda_index_bf16_bytes), layout.indexRowBytes(.bf16));
    try std.testing.expectEqual(@as(u32, g.release.page), (layout.Options{}).page);
    const l = try layout.Layout.fromConfig(Cfg{}, .{});
    try std.testing.expectEqual(@as(u32, g.release.sources.len), l.nsources);
    for (g.release.sources, 0..) |s, i| try std.testing.expectEqual(s.layer, l.sources[i]);
}

test "the engine's record geometry: block.zig's row and index bytes, the rings, the carry and Engram lookback" {
    const block = @embedFile("../block.zig");
    try has(block, "pub const row_bytes: i64 = 584;");
    try has(block, "pub const ik_bytes: i64 = 132;");
    try has(block, "pub const page: i64 = 256;");
    const kv = @embedFile("../kv/sess.zig");
    try has(kv, "pub const row_bytes: u64 = 584;");
    try has(kv, "pub const lookback: u64 = 3;");
    try std.testing.expectEqual(@as(u32, 3), g.release.lookback);
    try std.testing.expectEqual(@as(u32, 128), g.release.window);
}

test "main's Metal lane (metal/kv.zig): window mirror, 68-byte index keys, carry slots" {
    const kv = @embedFile("../metal/kv.zig");
    try has(kv, "return c.window + pipelines.max_rows;");
    try has(kv, "pub const index_key_bytes = 68;");
    try has(kv, "const wbytes = 2 * @as(usize, windowSlots(c)) * c.head_dim * 2;");
    try has(@embedFile("../metal/pipelines.zig"), "pub const max_rows = 16;");
    const rel: metal.Release = .{ .layers = &.{} };
    try std.testing.expectEqual(@as(u32, 128 + 16), rel.window_slots);
    try std.testing.expectEqual(@as(u32, 128), rel.ds_window);
}

test "main's Metal slot image (metal_native): 144 window slots, 68-byte keys, a 4 x 512 f32 carry, a 128-row taps ring" {
    const kv = @embedFile("../metal/kv.zig");
    try has(kv, "return c.window + pipelines.max_rows;");
    try has(kv, "pub const index_key_bytes = 68;");
    try has(kv, "r.carry = try device.buffer(4 * @as(usize, c.head_dim) * 4, opts);");
    try has(kv, "/// the ratio-2 compressor's carry: kv [2][head_dim] then score [2][head_dim], fp32");
    try has(@embedFile("../metal/pipelines.zig"), "pub const max_rows = 16;");
    const target = @embedFile("../metal/target.zig");
    try has(target, "fn ringRows(c: *const Config) u32 {\n        return c.window;\n    }");
    try has(target, "return c.dspark_targets.len * c.hidden;");
    // the image's order: each region's window, pool rows, key rows, carry (snapshots.runs), the taps ring apart
    const snap = @embedFile("../metal/snapshots.zig");
    try has(snap, "out[n] = .{ .buf = r.window, .off = 0, .len = r.window.length() };");
    try has(snap, "out[n] = .{ .buf = p, .off = r.pool_off, .len = rows * c.head_dim * 2 };");
    try has(snap, "out[n + 1] = .{ .buf = r.keys.?, .off = r.keys_off, .len = rows * kv.index_key_bytes };");
    try has(snap, "out[n] = .{ .buf = k, .off = 0, .len = k.length() };");
    const n: plan.Native = .{};
    try std.testing.expectEqual(@as(u32, 128 + 16), n.window_slots);
    try std.testing.expectEqual(@as(u32, 68), n.key_bytes);
    try std.testing.expectEqual(@as(u32, g.release.window), n.ring_rows);
    try std.testing.expectEqual(@as(u32, 4), plan.Native.carry_rows);
    try std.testing.expectEqual(@as(u32, 3 * 5120), g.release.tap_cols);
    const rel: metal.Release = .{ .layers = &.{}, .form = .native, .keys_stride = n.key_bytes };
    try std.testing.expectEqual(n.window_slots, rel.window_slots);
    try std.testing.expectEqual(n.ring_rows, rel.ring_rows);
    // the release's taps ring is two parts of 64 rows, each under a part's 2 MiB
    const sh: plan.Shape = .{ .upto = 1, .form = .metal_native };
    try std.testing.expectEqual(@as(u32, 64), sh.tapRowsPerPart());
    try std.testing.expect(64 * 15360 * 2 <= g.max_page_bytes);
}

test "the neutral format's constants: any change to them is a new format" {
    try std.testing.expectEqual(@as(u64, 2 << 20), plan.chunk_bytes);
    try std.testing.expectEqual(@as(u32, 40), g.release.layers);
    try std.testing.expectEqual(@as(u32, 3), g.release.mtp_layers);
    try std.testing.expectEqual(@as(u32, 512), g.release.head_dim);
    try std.testing.expectEqual(@as(u32, 64), g.release.rope_dim);
    try std.testing.expectEqual(@as(u32, 128), g.release.index_dim);
    try std.testing.expectEqual(@as(usize, 4), g.release.sources.len);
}
