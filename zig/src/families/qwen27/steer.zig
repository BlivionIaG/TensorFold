//! A control vector's directions on the device: the layer each one steers and the strength it takes.
const std = @import("std");
const mtl = @import("metal");

/// One layer's direction: its layer id and the vector to add.
pub const Layer = struct { id: u32, dir: []const f32 };

/// What the plan is built from: the vector's directions and the model they steer.
pub const Source = struct {
    alpha: f32,
    hidden: u32,
    layers_total: u32,
    layers: []const Layer,
};

/// Canonicalizes negative zero to positive zero for kernel and cache consistency.
pub fn canonicalAlpha(a: f32) f32 {
    return if (a == 0) 0 else a;
}

/// Writes per-row strength values across the round rows and reports whether any row is nonzero.
pub fn fillRowAlphas(out: []f32, slots: []const u32, windows: anytype, firsts: []const u32, rows: usize, slot_alpha: []const f32) bool {
    var nonzero = false;
    for (slots, windows, firsts) |slot, window, first| {
        const a = canonicalAlpha(slot_alpha[slot]);
        if (a != 0) nonzero = true;
        const end = @min(rows, @as(usize, first) + window.parents.len);
        if (first < end) @memset(out[first..end], a);
    }
    return nonzero;
}

/// The vector in force: one direction a device buffer, and the lookup that finds a layer's.
pub const Plan = struct {
    allocator: std.mem.Allocator,
    alpha: f32,
    hidden: u32,
    ids: []u32,
    dirs: []mtl.Buffer,
    cover: []?usize,
    /// Per-row strength buffer (`gpu_frame.max_rows` fp32 entries) rebuilt before each round.
    alpha_rows: ?mtl.Buffer = null,
    max_rows: u32 = 0,
    active_nonzero: bool = true,
    /// The steered norm's pipeline, compiled at its first dispatch.
    pipeline: ?mtl.Pipeline = null,

    /// The direction that steers `layer`; null when the vector does not cover it.
    pub fn dir(p: *const Plan, layer: u32) ?mtl.Buffer {
        if (layer >= p.cover.len) return null;
        const index = p.cover[layer] orelse return null;
        return p.dirs[index];
    }

    /// Rebuilds the step-local per-row strength buffer from each active window's slot alpha.
    pub fn prepareRows(p: *Plan, slots: []const u32, windows: anytype, firsts: []const u32, rows: usize, slot_alpha: []const f32) void {
        const buf = p.alpha_rows orelse return;
        if (rows > p.max_rows) return;
        p.active_nonzero = fillRowAlphas(buf.slice(f32, rows), slots, windows, firsts, rows, slot_alpha);
    }

    /// The layers the vector covers, ascending.
    pub fn covered(p: *const Plan) []const u32 {
        return p.ids;
    }

    pub fn deinit(p: *Plan) void {
        if (p.alpha_rows) |b| b.deinit();
        if (p.pipeline) |q| q.deinit();
        for (p.dirs) |d| d.deinit();
        p.allocator.free(p.dirs);
        p.allocator.free(p.ids);
        p.allocator.free(p.cover);
        p.allocator.destroy(p);
    }
};

/// The plan for a vector: every direction on the device and the lookup that maps a layer to it.
pub fn init(allocator: std.mem.Allocator, device: mtl.Device, src: Source) !*Plan {
    if (src.hidden == 0 or src.layers_total == 0 or src.layers.len == 0) return error.BadSteerShape;
    for (src.layers) |l| {
        // The blocks are zero to `layers_total - 1`, and the format carries no direction for layer 0.
        if (l.id == 0 or l.id >= src.layers_total) return error.BadSteerLayer;
        if (l.dir.len != src.hidden) return error.BadSteerWidth;
    }
    const max_rows = @import("gpu_frame.zig").max_rows;
    const plan = try allocator.create(Plan);
    errdefer allocator.destroy(plan);
    const ids = try allocator.alloc(u32, src.layers.len);
    errdefer allocator.free(ids);
    const dirs = try allocator.alloc(mtl.Buffer, src.layers.len);
    errdefer allocator.free(dirs);
    var live: usize = 0;
    errdefer for (dirs[0..live]) |d| d.deinit();
    const cover = try allocator.alloc(?usize, src.layers_total);
    errdefer allocator.free(cover);
    @memset(cover, null);
    for (src.layers, 0..) |l, i| {
        dirs[i] = try device.buffer(@as(usize, src.hidden) * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        live += 1;
        @memcpy(dirs[i].slice(f32, src.hidden), l.dir);
        ids[i] = l.id;
        cover[l.id] = i;
    }
    const alpha = canonicalAlpha(src.alpha);
    const alpha_rows = try device.buffer(@as(usize, max_rows) * @sizeOf(f32), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    @memset(alpha_rows.slice(f32, max_rows), alpha);
    plan.* = .{ .allocator = allocator, .alpha = alpha, .hidden = src.hidden, .ids = ids, .dirs = dirs, .cover = cover, .alpha_rows = alpha_rows, .max_rows = max_rows, .active_nonzero = alpha != 0 };
    return plan;
}

test "fillRowAlphas canonicalizes zero and tracks mixed-batch activity" {
    const W = struct { parents: []const i32 };
    var out: [6]f32 = undefined;
    const windows = [_]W{ .{ .parents = &.{ -1, 0 } }, .{ .parents = &.{ -1, 0, 1, 2 } } };
    const slot_alpha = [_]f32{ @as(f32, -0.0), 1.25 };
    try std.testing.expect(!fillRowAlphas(&out, &.{0}, &[_]W{windows[0]}, &.{0}, 2, &slot_alpha));
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(out[0])));
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(out[1])));
    try std.testing.expect(fillRowAlphas(&out, &.{ 0, 1 }, &windows, &.{ 0, 2 }, 6, &slot_alpha));
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 1.25, 1.25, 1.25, 1.25 }, &out);
}
