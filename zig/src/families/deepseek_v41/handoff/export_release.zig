//! Main's Metal slot image (form metal_native) as hand-off parts: each region's bytes copied, never converted.
const std = @import("std");
const plan = @import("plan.zig");
const metal = @import("metal.zig");
const ex = @import("export.zig");

pub const Error = error{ ConeOpen, MirrorMismatch, LayoutMismatch, OutOfMemory, BadGeometry, BadShape };

/// A slot sealed at `shape.upto`: its prompt ran exactly there and its decoder cone is closed.
pub const Sealed = struct {
    /// a `.native` Release over the slot's host views: whole windows, the image's pool and key rows, carries, taps ring
    slot: metal.Release,
    /// prompt rows encoded and decoded (prompt.Tail's `end` and `done`)
    end: u64,
    done: u64,
};

/// The slot image's parts in plan order (snapshots.runs order, the taps last), copied into `arena`.
pub fn build(arena: std.mem.Allocator, shape: plan.Shape, s: Sealed) Error![]ex.Part {
    if (s.end != shape.upto or s.done != shape.upto) return error.ConeOpen;
    if (shape.form != .metal_native) return error.LayoutMismatch;
    try shape.check();
    s.slot.checkNative(shape) catch return error.LayoutMismatch;
    const specs = try plan.specs(arena, shape);
    const parts = try arena.alloc(ex.Part, specs.len);
    for (specs, parts) |sp, *p| {
        p.* = .{ .spec = sp, .bytes = try arena.alloc(u8, @intCast(sp.bytes())) };
        try fill(shape, s.slot, sp, p.bytes);
    }
    return parts;
}

fn fill(shape: plan.Shape, r: metal.Release, sp: plan.Spec, out: []u8) Error!void {
    const geo = shape.geo;
    switch (sp.kind) {
        .swa => {
            // the mirror keeps one key at slot s and s + window_slots: one half is the state, the other its copy
            const w = r.layers[sp.layer].window;
            if (!std.mem.eql(u8, w[0..out.len], w[out.len..][0..out.len])) return error.MirrorMismatch;
            @memcpy(out, w[0..out.len]);
        },
        .comp, .ixk => {
            const l = r.layers[sp.layer];
            const from = if (sp.kind == .comp) l.pool else l.keys;
            const row: u64 = @as(u64, sp.first_page) * geo.pageRows(geo.sourceIndex(sp.layer).?);
            // rows past the slot image's were never part of its state: they ride as zero
            const at: usize = @intCast(row * sp.cols * sp.dtype.size());
            const fit = @min(out.len, from.len -| at);
            @memcpy(out[0..fit], from[at..][0..fit]);
            @memset(out[fit..], 0);
        },
        .carry => @memcpy(out, r.layers[sp.layer].carry),
        .taps => @memcpy(out, r.taps[@as(usize, sp.first_page) * sp.cols * 2 ..][0..out.len]),
        .ring => return error.LayoutMismatch,
    }
}

/// The image snapshots.Store keeps for a slot whose sources hold `rows[layer]` pool rows: region bytes, then taps.
pub const Image = struct { bytes: []u8, taps: []u8 };

/// The parts laid out as that image: per layer the window (its half twice), pool rows, key rows, carry; the taps ring.
pub fn image(arena: std.mem.Allocator, shape: plan.Shape, parts: []const ex.Part, rows: []const usize) Error!Image {
    const geo = shape.geo;
    if (rows.len != geo.layers) return error.LayoutMismatch;
    var out: std.ArrayList(u8) = .empty;
    var taps: std.ArrayList(u8) = .empty;
    var comp: std.ArrayList(u8) = .empty;
    var keys: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    for (0..geo.layers + 1) |layer| {
        comp.clearRetainingCapacity();
        keys.clearRetainingCapacity();
        var carry: []const u8 = &.{};
        while (i < parts.len and parts[i].spec.layer == layer) : (i += 1) {
            const p = parts[i];
            switch (p.spec.kind) {
                .swa => {
                    try out.appendSlice(arena, p.bytes);
                    try out.appendSlice(arena, p.bytes);
                },
                .comp => try comp.appendSlice(arena, p.bytes),
                .ixk => try keys.appendSlice(arena, p.bytes),
                .carry => carry = p.bytes,
                .taps => try taps.appendSlice(arena, p.bytes),
                .ring => return error.LayoutMismatch,
            }
        }
        if (layer == geo.layers) break;
        if (geo.sourceIndex(@intCast(layer)) != null) {
            const pool_n = rows[layer] * geo.head_dim * 2;
            const keys_n = rows[layer] * shape.native.key_bytes;
            if (pool_n > comp.items.len or keys_n > keys.items.len) return error.LayoutMismatch;
            try out.appendSlice(arena, comp.items[0..pool_n]);
            try out.appendSlice(arena, keys.items[0..keys_n]);
        }
        try out.appendSlice(arena, carry);
    }
    if (i != parts.len) return error.LayoutMismatch;
    return .{ .bytes = out.items, .taps = taps.items };
}
