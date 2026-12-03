//! Where an imported state lands: main's Metal slot (`Release`) as host buffer slices, neutral or native.
const std = @import("std");
const g = @import("geometry.zig");
const c = @import("codec.zig");
const fp4 = @import("fp4.zig");
const plan = @import("plan.zig");

pub const Error = error{ TargetTooSmall, LayoutMismatch, NoDrafterRings, NotExact, RingTooSmall };

pub const Release = struct {
    /// window + pipelines.max_rows: positions p live in slot p % window_slots and p % window_slots + window_slots
    window_slots: u32 = 144,
    /// cfg.window: the drafter's ring row of position p is p % ds_window
    ds_window: u32 = 128,
    layers: []const Layer,
    /// each drafter stage's slot ring: at least ds_window rows of head_dim bf16
    drafter: []const []u8 = &.{},
    /// bytes per index-key row (256 exact bf16 default matching Slot.initExactKeys; 68 legacy E2M1)
    keys_stride: u32 = keys_bf16_stride,
    /// `.neutral`: bf16/f32 values converted in (exact-checked); `.native`: the slot's own bytes, copied as they are
    form: Form = .neutral,
    /// native: the target slot's taps ring, [ring_rows][tap_cols] bf16
    taps: []u8 = &.{},
    ring_rows: u32 = 128,

    pub const keys_fp4_stride: u32 = 68;
    pub const keys_bf16_stride: u32 = 256;
    pub const Form = enum { neutral, native };

    /// A layer's regions. Native: `window` whole (both mirror halves), `pool` / `keys` the slot image's rows.
    pub const Layer = struct {
        window: []u8,
        pool: []u8 = &.{},
        keys: []u8 = &.{},
        carry: []u8 = &.{},
    };

    /// Native: the regions have the shape's sizes exactly (a slot of another layout is refused, never converted).
    pub fn checkNative(r: Release, shape: plan.Shape) Error!void {
        const geo = shape.geo;
        const n = shape.native;
        if (r.form != .native or shape.form != .metal_native or r.layers.len != geo.layers) return error.LayoutMismatch;
        if (r.window_slots != n.window_slots or r.keys_stride != n.key_bytes or r.ring_rows != n.ring_rows) return error.LayoutMismatch;
        if (r.taps.len != @as(usize, r.ring_rows) * geo.tap_cols * 2) return error.LayoutMismatch;
        const row = @as(usize, geo.head_dim) * 2;
        for (r.layers, 0..) |l, i| {
            if (l.window.len != 2 * @as(usize, r.window_slots) * row) return error.LayoutMismatch;
            const src = geo.sourceIndex(@intCast(i)) orelse {
                if (l.pool.len + l.keys.len + l.carry.len != 0) return error.LayoutMismatch;
                continue;
            };
            if (l.pool.len % row != 0 or l.keys.len != l.pool.len / row * r.keys_stride) return error.LayoutMismatch;
            const carry: usize = if (geo.sources[src].ratio == 2) plan.Native.carry_rows * row * 2 else 0;
            if (l.carry.len != carry) return error.LayoutMismatch;
        }
    }

    /// Native: one mirror half of a layer's window, written to both halves.
    pub fn setWindowRaw(r: Release, layer: u32, half: []const u8) void {
        const w = r.layers[layer].window;
        @memcpy(w[0..half.len], half);
        @memcpy(w[half.len..][0..half.len], half);
    }

    /// Native: compressed latent rows from `row`; rows past the slot image's must be zero (the image never held them).
    pub fn setPoolRaw(r: Release, layer: u32, row: u64, bytes: []const u8) Error!void {
        const l = r.layers[layer];
        return rows(l.pool, row * (l.window.len / (2 * @as(usize, r.window_slots))), bytes);
    }

    /// Native: index key rows from `row`, `keys_stride` bytes each, as the slot holds them.
    pub fn setKeysRaw(r: Release, layer: u32, row: u64, bytes: []const u8) Error!void {
        return rows(r.layers[layer].keys, row * r.keys_stride, bytes);
    }

    /// Native: the whole ratio-2 carry (kv [2][head_dim] then score [2][head_dim], f32).
    pub fn setCarryRaw(r: Release, layer: u32, bytes: []const u8) void {
        @memcpy(r.layers[layer].carry, bytes);
    }

    /// Native: taps ring rows from `first`.
    pub fn setTaps(r: Release, first: u32, bytes: []const u8) void {
        const width = r.taps.len / r.ring_rows;
        @memcpy(r.taps[@as(usize, first) * width ..][0..bytes.len], bytes);
    }

    /// `bytes` at byte `at` of `dst`; the part of them past `dst` must be all zero.
    fn rows(dst: []u8, at: u64, bytes: []const u8) Error!void {
        const fit: usize = @intCast(@min(bytes.len, dst.len -| at));
        if (fit > 0) @memcpy(dst[@intCast(at)..][0..fit], bytes[0..fit]);
        for (bytes[fit..]) |b| if (b != 0) return error.TargetTooSmall;
    }
};

pub const Layout = union(enum) {
    release: Release,

    /// Checks buffers against `geo` and `upto`, then cleans the slot's window and carry; pool/key rows stay.
    pub fn begin(l: Layout, geo: g.Geometry, upto: u64) Error!void {
        const r = l.release;
        if (r.form != .neutral) return error.LayoutMismatch;
        if (r.layers.len != geo.layers or r.window_slots == 0 or r.ds_window == 0) return error.LayoutMismatch;
        if (r.keys_stride != Release.keys_fp4_stride and r.keys_stride != Release.keys_bf16_stride) return error.LayoutMismatch;
        // a logical ring shorter than the window would overwrite retained rows and still report them landed
        if (r.window_slots < geo.window or (r.drafter.len > 0 and r.ds_window < geo.window)) return error.RingTooSmall;
        for (r.layers, 0..) |layer, i| {
            if (layer.window.len < 2 * @as(usize, r.window_slots) * 1024) return error.TargetTooSmall;
            @memset(layer.window, 0);
            const src = geo.sourceIndex(@intCast(i)) orelse continue;
            const n: usize = @intCast(geo.rowsOf(src, upto));
            if (layer.pool.len < n * 1024 or layer.keys.len < n * r.keys_stride) return error.TargetTooSmall;
            if (geo.sources[src].ratio == 2) {
                if (layer.carry.len < 4 * 512 * 4) return error.TargetTooSmall;
                @memset(layer.carry[0 .. 2 * 512 * 4], 0);
                for (0..2 * 512) |k| std.mem.writeInt(u32, layer.carry[(2 * 512 + k) * 4 ..][0..4], @bitCast(-std.math.inf(f32)), .little);
            }
        }
        for (r.drafter) |d| if (d.len < @as(usize, r.ds_window) * 1024) return error.TargetTooSmall;
    }

    pub fn hasDrafter(l: Layout, stages: u32) bool {
        return l.release.drafter.len >= stages;
    }

    /// Position `pos`'s window key of a backbone layer.
    pub fn setWindow(l: Layout, layer: u32, pos: u64, row: *const [512]u16) Error!void {
        const r = l.release;
        const n: u64 = r.window_slots;
        const w = r.layers[layer].window;
        inline for (.{ pos % n, pos % n + n }) |slot| c.storeRow(512, row, w[@as(usize, @intCast(slot)) * 1024 ..]);
    }

    /// Position `pos`'s key of DSpark stage `stage`.
    pub fn setDrafter(l: Layout, stage: u32, pos: u64, row: *const [512]u16) Error!void {
        const r = l.release;
        c.storeRow(512, row, r.drafter[stage][@as(usize, @intCast(pos % r.ds_window)) * 1024 ..]);
    }

    /// Compressed latent row `r` of source `src`.
    pub fn setPool(l: Layout, geo: g.Geometry, src: u32, r: u64, row: *const [512]u16) Error!void {
        c.storeRow(512, row, l.release.layers[geo.sources[src].layer].pool[@as(usize, @intCast(r)) * 1024 ..]);
    }

    /// Index key row `r` of source `src`.
    pub fn setIndex(l: Layout, geo: g.Geometry, src: u32, r: u64, row: *const [128]u16) Error!void {
        const rl = l.release;
        const dst = rl.layers[geo.sources[src].layer].keys;
        const row_i: usize = @intCast(r);
        if (rl.keys_stride == Release.keys_bf16_stride) {
            c.storeRow(128, row, dst[row_i * Release.keys_bf16_stride ..][0..Release.keys_bf16_stride]);
        } else {
            try fp4.releaseIndexKey(row, dst[row_i * Release.keys_fp4_stride ..][0..Release.keys_fp4_stride]);
        }
    }

    /// The ratio-2 compressor row of position upto-1 (f32 [512] kv and gate, little-endian) in slot (upto-1) % 2.
    pub fn setCarry(l: Layout, geo: g.Geometry, src: u32, upto: u64, kv: []const u8, gate: []const u8) void {
        const slot: usize = @intCast((upto - 1) % 2);
        const carry = l.release.layers[geo.sources[src].layer].carry;
        @memcpy(carry[slot * 2048 ..][0..2048], kv);
        @memcpy(carry[(2 + slot) * 2048 ..][0..2048], gate);
    }
};
