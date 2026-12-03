//! Lands a pulled or file-fed hand-off on a Metal slot: neutral parts converted, or a native slot image copied.
const std = @import("std");
const fabric = @import("fabric");
const plan = @import("plan.zig");
const metal = @import("metal.zig");
const import_metal = @import("import.zig");
const p2 = @import("p2.zig");
const ps = fabric.prefill_source;
const manifest = fabric.manifest;

pub const Landing = struct {
    imp: import_metal.Import,
    sink: p2.ShardSink,
    /// ring parts read and dropped
    dropped: u32 = 0,

    /// In place: the sink points at `imp`. `upto` tokens of neutral parts land in `layout`.
    pub fn init(l: *Landing, gpa: std.mem.Allocator, upto: u64, layout: metal.Layout) !void {
        l.* = .{ .imp = try import_metal.Import.init(gpa, .{ .upto = upto }, layout, .{ .drafter = false }), .sink = undefined };
        l.sink = .{ .imp = &l.imp, .shard = 0 };
    }

    /// In place: a metal_native image of `shape` (the receiving slot's own sizes) lands in `slot`, a `.native` Release.
    pub fn initNative(l: *Landing, gpa: std.mem.Allocator, shape: plan.Shape, slot: metal.Release) !void {
        if (shape.form != .metal_native) return error.LayoutMismatch;
        l.* = .{ .imp = try import_metal.Import.init(gpa, shape, .{ .release = slot }, .{ .drafter = false }), .sink = undefined };
        l.sink = .{ .imp = &l.imp, .shard = 0 };
    }

    pub fn deinit(l: *Landing) void {
        l.imp.deinit();
    }

    /// The export's manifest before its parts: a native image must be exactly this slot's layout, else LayoutMismatch.
    pub fn accept(l: *const Landing, arena: std.mem.Allocator, m: manifest.Manifest) !void {
        if (l.imp.shape.form == .neutral) {
            // the drafter rings a neutral export carries are read and dropped: its plan is checked with them
            var shape = l.imp.shape;
            shape.ds_rows = (try p2.shapeOf(shape.geo, m)).ds_rows;
            return p2.check(arena, shape, m);
        }
        if (!std.mem.eql(u8, m.layout, plan.native_layout)) return error.LayoutMismatch;
        p2.check(arena, l.imp.shape, m) catch |e| return if (e == error.BadManifest) error.LayoutMismatch else e;
    }

    pub fn state(l: *Landing) ps.StateSink {
        return .{ .ptr = l, .put_fn = put, .commit_fn = commit, .abort_fn = abort, .accept_fn = acceptManifest };
    }

    /// The decoder's side of the same calls (a file feeds them directly).
    pub fn decoderSink(l: *Landing) fabric.decoder.Sink {
        return .{ .ptr = l, .put_fn = put, .accept_fn = acceptManifest };
    }

    /// The decoder's check of the manifest before any frame is pulled: `accept`.
    fn acceptManifest(ptr: *anyopaque, arena: std.mem.Allocator, m: manifest.Manifest) anyerror!void {
        const l: *Landing = @ptrCast(@alignCast(ptr));
        return l.accept(arena, m);
    }

    fn put(ptr: *anyopaque, layer: *const manifest.Layer, row_start: u64, rows: u64, bytes: []const u8) anyerror!void {
        const l: *Landing = @ptrCast(@alignCast(ptr));
        // a neutral export's drafter rings (layers past the backbone) are dropped; a native image's taps land
        if (l.imp.shape.form == .neutral and layer.index >= l.imp.shape.geo.layers) {
            l.dropped += 1;
            return;
        }
        return l.sink.sink().put_fn(l.sink.sink().ptr, layer, row_start, rows, bytes);
    }

    fn commit(_: *anyopaque, _: u64, _: ps.Provenance) void {} // `complete` is the check, after the pull
    fn abort(_: *anyopaque) void {} // the caller drops the blank slot

    /// Every part of the plan landed.
    pub fn complete(l: *const Landing) !import_metal.Result {
        return l.imp.complete();
    }
};
