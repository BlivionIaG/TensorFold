//! metal_native: a slot image exported, filed, fed shuffled and landed is the same bytes; nothing else is written.
const std = @import("std");
const g = @import("geometry.zig");
const plan = @import("plan.zig");
const metal = @import("metal.zig");
const ex = @import("export.zig");
const xr = @import("export_release.zig");
const blob = @import("blob.zig");
const landing = @import("landing.zig");
const manifest = @import("fabric").manifest;

const geo = g.release;
const row = 1024;
const key = 68;
const limit: u32 = 8192;
pub const poison = 0xA5;
const uptos = [_]u64{ 1, 2, 3, 127, 128, 129, 143, 144, 145, 255, 256, 257, 1200, 4097 };

/// Owned: the slot's own pool of `limit` positions. Shared: a run of the pool from position `first`.
pub const Kind = union(enum) { owned, shared: u64 };

/// snapshots.poolRowsOf: the pool and key rows a state of `upto` positions holds at a source.
fn imageRows(kind: Kind, ratio: u32, upto: u64) usize {
    return switch (kind) {
        .owned => @intCast(@min(limit / ratio + 1, upto / ratio + 1)),
        .shared => @intCast((@min(upto, limit) + ratio - 1) / ratio),
    };
}

pub fn shapeOf(upto: u64) plan.Shape {
    return .{ .upto = upto, .form = .metal_native };
}

/// The rows a source image's sources hold, by layer (0 off the sources).
pub fn rowsByLayer(arena: std.mem.Allocator, kind: Kind, upto: u64) ![]usize {
    const out = try arena.alloc(usize, geo.layers);
    for (out, 0..) |*n, l| n.* = if (geo.ratioOf(@intCast(l))) |r| imageRows(kind, r, upto) else 0;
    return out;
}

/// Index key bytes as kernels write them: 64 code bytes, then scale bytes among E8M0's edges and a 3 * 2^e block.
fn fillKeys(rng: std.Random, keys: []u8) void {
    const scales = [_]u8{ 0, 1, 126, 127, 128, 254, 255 };
    rng.bytes(keys);
    var r: usize = 0;
    while (r + key <= keys.len) : (r += key) {
        for (keys[r + 64 ..][0..4]) |*s| s.* = scales[rng.uintLessThan(usize, scales.len)];
        keys[r] = 0x77; // a block's top code 7 (6.0 = 3 * 2^1) in both nibbles
    }
}

/// Any bf16 bit pattern, with extra -0 and subnormals: the native path copies bytes and never reads a value.
fn fillBf16(rng: std.Random, out: []u8) void {
    rng.bytes(out);
    var i: usize = 0;
    while (i + 2 <= out.len) : (i += 2) switch (rng.uintLessThan(u8, 8)) {
        0 => std.mem.writeInt(u16, out[i..][0..2], 0x8000, .little),
        1 => std.mem.writeInt(u16, out[i..][0..2], rng.int(u16) & 0x807f, .little),
        else => {},
    };
}

/// A sealed slot's host views: random windows with equal mirror halves, pool and key rows, carries, the taps ring.
pub fn source(arena: std.mem.Allocator, rng: std.Random, kind: Kind, upto: u64) !metal.Release {
    const layers = try arena.alloc(metal.Release.Layer, geo.layers);
    for (layers, 0..) |*l, i| {
        const half = 144 * row;
        const window = try arena.alloc(u8, 2 * half);
        fillBf16(rng, window[0..half]);
        @memcpy(window[half..], window[0..half]);
        l.* = .{ .window = window };
        const r = geo.ratioOf(@intCast(i)) orelse continue;
        const n = imageRows(kind, r, upto);
        // a shared run sits inside a pool other slots' rows fill; the image is its rows alone
        const first: usize = switch (kind) {
            .owned => 0,
            .shared => |f| @intCast(f / r),
        };
        const pool = try arena.alloc(u8, (first + n + 3) * row);
        const keys = try arena.alloc(u8, (first + n + 3) * key);
        fillBf16(rng, pool);
        fillKeys(rng, keys);
        l.pool = pool[first * row ..][0 .. n * row];
        l.keys = keys[first * key ..][0 .. n * key];
        // a group not yet begun has no row: an owned image's row past the completed groups is zero
        const done: usize = @intCast((upto + r - 1) / r);
        if (n > done) {
            @memset(l.pool[done * row ..], 0);
            @memset(l.keys[done * key ..], 0);
        }
        if (r == 2) {
            l.carry = try arena.alloc(u8, 4 * 512 * 4);
            const v = std.mem.bytesAsSlice(f32, l.carry);
            for (v[0 .. 3 * 512]) |*x| x.* = rng.floatNorm(f32);
            for (v[3 * 512 ..]) |*x| x.* = -std.math.inf(f32);
        }
    }
    const taps = try arena.alloc(u8, 128 * geo.tap_cols * 2);
    fillBf16(rng, taps);
    return .{ .layers = layers, .form = .native, .keys_stride = key, .taps = taps };
}

/// A poisoned slot of `kind`: every run carved out of one buffer with poisoned gaps (a shared pool's other rows too).
pub const Target = struct {
    mem: []u8,
    in_run: []bool,
    rel: metal.Release,

    pub fn init(arena: std.mem.Allocator, kind: Kind, upto: u64) !Target {
        var t: Target = .{ .mem = try arena.alloc(u8, 32 << 20), .in_run = undefined, .rel = undefined };
        @memset(t.mem, poison);
        t.in_run = try arena.alloc(bool, t.mem.len);
        @memset(t.in_run, false);
        var at: usize = 64;
        const layers = try arena.alloc(metal.Release.Layer, geo.layers);
        for (layers, 0..) |*l, i| {
            l.* = .{ .window = t.carve(&at, 2 * 144 * row, 0) };
            const r = geo.ratioOf(@intCast(i)) orelse continue;
            const n = imageRows(kind, r, upto);
            const lead: usize = if (kind == .shared) 5 else 0; // other slots' rows before the run
            l.pool = t.carve(&at, n * row, lead * row);
            l.keys = t.carve(&at, n * key, lead * key);
            if (r == 2) l.carry = t.carve(&at, 4 * 512 * 4, 0);
        }
        const taps = t.carve(&at, 128 * geo.tap_cols * 2, 0);
        t.rel = .{ .layers = layers, .form = .native, .keys_stride = key, .taps = taps };
        return t;
    }

    /// `n` run bytes after `lead` poisoned ones, then a poisoned gap.
    fn carve(t: *Target, at: *usize, n: usize, lead: usize) []u8 {
        const s = t.mem[at.* + lead ..][0..n];
        @memset(t.in_run[at.* + lead ..][0..n], true);
        at.* += lead + n + 64 + lead;
        std.debug.assert(at.* <= t.mem.len);
        return s;
    }

    pub fn outsidePoisoned(t: *const Target) usize {
        var bad: usize = 0;
        for (t.mem, t.in_run) |b, in| bad += @intFromBool(!in and b != poison);
        return bad;
    }
};

fn differing(x: []const u8, y: []const u8) usize {
    if (x.len != y.len) return @max(x.len, y.len);
    var n: usize = 0;
    for (x, y) |a, b| n += @intFromBool(a != b);
    return n;
}

/// Bytes differing between two slots' runs: every region and the taps ring.
pub fn slotDiff(a: metal.Release, b: metal.Release) usize {
    var n = differing(a.taps, b.taps);
    for (a.layers, b.layers) |x, y| {
        inline for (.{ "window", "pool", "keys", "carry" }) |f| n += differing(@field(x, f), @field(y, f));
    }
    return n;
}

/// The runs of a slot laid out as snapshots.Store keeps them: window, pool rows, key rows, carry, by layer.
pub fn runsImage(arena: std.mem.Allocator, r: metal.Release) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (r.layers) |l| for ([_][]const u8{ l.window, l.pool, l.keys, l.carry }) |b| try out.appendSlice(arena, b);
    return out.items;
}

const Piece = struct { layer: *const manifest.Layer, index: usize, bytes: []const u8 };

/// A filed export's parts, as a pull delivers them, in a shuffled order.
fn pieces(arena: std.mem.Allocator, b: blob.Blob, rng: std.Random) ![]Piece {
    var out: std.ArrayList(Piece) = .empty;
    var at: usize = 0;
    for (b.manifest.layers) |*l| for (l.parts, 0..) |p, i| {
        const n: usize = @intCast(p.bytes());
        try out.append(arena, .{ .layer = l, .index = i, .bytes = b.data[at..][0..n] });
        at += n;
    };
    rng.shuffle(Piece, out.items);
    return out.items;
}

fn feed(l: *landing.Landing, ps: []const Piece) !void {
    const sink = l.decoderSink();
    for (ps) |p| try sink.put_fn(sink.ptr, p.layer, p.index, 1, p.bytes);
}

pub fn tokens(arena: std.mem.Allocator, n: u64) ![]u32 {
    const t = try arena.alloc(u32, @intCast(n));
    for (t, 0..) |*v, i| v.* = @intCast((i * 7919 + 3) % 129280);
    return t;
}

/// Export, file, parse, accept, feed shuffled, land: the landed slot as `to`'s poisoned target.
fn roundTrip(arena: std.mem.Allocator, rng: std.Random, from: metal.Release, to: Kind, upto: u64) !Target {
    const shape = shapeOf(upto);
    const parts = try xr.build(arena, shape, .{ .slot = from, .end = upto, .done = upto });
    const file = try blob.writeAs(arena, "dsv41-test", try tokens(arena, upto), plan.native_layout, parts);
    const parsed = try blob.Blob.parse(arena, file);
    const t = try Target.init(arena, to, upto);
    var l: landing.Landing = undefined;
    try l.initNative(arena, shape, t.rel);
    defer l.deinit();
    try l.accept(arena, parsed.manifest);
    try feed(&l, try pieces(arena, parsed, rng));
    const res = try l.complete();
    try std.testing.expectEqual(upto, res.upto);
    return t;
}

test "metal-native: a main Release slot image round-trips byte for byte over the upto grid, owned and shared" {
    var total_parts: usize = 0;
    for (uptos) |upto| for ([_]Kind{ .owned, .{ .shared = 256 * 3 } }) |kind| {
        var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var prng: std.Random.DefaultPrng = .init(upto * 31 + @intFromBool(kind == .owned));
        const rng = prng.random();
        const from = try source(arena, rng, kind, upto);
        const t = try roundTrip(arena, rng, from, kind, upto);
        const diff = slotDiff(from, t.rel);
        const outside = t.outsidePoisoned();
        if (diff != 0 or outside != 0) std.debug.print("upto {d} {s}: {d} bytes differ, {d} outside the runs written\n", .{ upto, @tagName(kind), diff, outside });
        try std.testing.expectEqual(@as(usize, 0), diff);
        try std.testing.expectEqual(@as(usize, 0), outside);
        // the parts laid out as snapshots.Store keeps the image are the source's runs, and the ring its taps
        const parts = try xr.build(arena, shapeOf(upto), .{ .slot = from, .end = upto, .done = upto });
        total_parts += parts.len;
        const img = try xr.image(arena, shapeOf(upto), parts, try rowsByLayer(arena, kind, upto));
        try std.testing.expectEqualSlices(u8, try runsImage(arena, from), img.bytes);
        try std.testing.expectEqualSlices(u8, from.taps, img.taps);
    };
    std.debug.print("metal-native round trip: {d} cases, {d} parts, 0 bytes differ, 0 outside the runs\n", .{ uptos.len * 2, total_parts });
}

test "metal-native: an owned image lands in a shared slot and back (its row past the groups is zero)" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(7);
    const rng = prng.random();
    for ([_]u64{ 256, 257, 1200 }) |upto| {
        const owned = try source(arena, rng, .owned, upto);
        const shared = try roundTrip(arena, rng, owned, .{ .shared = 512 }, upto);
        try std.testing.expectEqual(@as(usize, 0), shared.outsidePoisoned());
        const back = try roundTrip(arena, rng, shared.rel, .owned, upto);
        try std.testing.expectEqual(@as(usize, 0), slotDiff(owned, back.rel));
        // a row the shared slot cannot hold must be zero: a written one is refused, not dropped
        if (upto % 2 == 0) {
            owned.layers[2].pool[(upto / 2) * row] = 1;
            try std.testing.expectError(error.TargetTooSmall, roundTrip(arena, rng, owned, .{ .shared = 512 }, upto));
            owned.layers[2].pool[(upto / 2) * row] = 0;
        }
    }
}

test "metal-native refusals: open cone, broken mirror, another slot layout, a neutral reader, wrong parts" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(11);
    const rng = prng.random();
    const upto: u64 = 300;
    const shape = shapeOf(upto);
    const from = try source(arena, rng, .owned, upto);
    try std.testing.expectError(error.ConeOpen, xr.build(arena, shape, .{ .slot = from, .end = upto, .done = upto - 1 }));
    try std.testing.expectError(error.ConeOpen, xr.build(arena, shape, .{ .slot = from, .end = upto + 1, .done = upto }));
    from.layers[7].window[144 * row + 5] ^= 1;
    try std.testing.expectError(error.MirrorMismatch, xr.build(arena, shape, .{ .slot = from, .end = upto, .done = upto }));
    from.layers[7].window[144 * row + 5] ^= 1;
    const parts = try xr.build(arena, shape, .{ .slot = from, .end = upto, .done = upto });
    const file = try blob.writeAs(arena, "dsv41-test", try tokens(arena, upto), plan.native_layout, parts);
    const parsed = try blob.Blob.parse(arena, file);

    // a slot of another layout (more window slots, bf16 keys) is refused before a byte lands
    const t = try Target.init(arena, .owned, upto);
    var wide = shape;
    wide.native.window_slots = 160;
    var l: landing.Landing = undefined;
    try std.testing.expectError(error.LayoutMismatch, l.initNative(arena, wide, t.rel));
    var bf16_keys = shape;
    bf16_keys.native.key_bytes = 256;
    try std.testing.expectError(error.LayoutMismatch, l.initNative(arena, bf16_keys, t.rel));
    var neutral_rel = t.rel;
    neutral_rel.form = .neutral;
    try std.testing.expectError(error.LayoutMismatch, l.initNative(arena, shape, neutral_rel));
    try std.testing.expectEqual(@as(usize, 0), t.outsidePoisoned());
    try std.testing.expect(std.mem.allEqual(u8, t.rel.layers[0].window, poison));

    // the manifest is checked against this slot's plan: another layout tag or part shape is LayoutMismatch
    try l.initNative(arena, shape, t.rel);
    defer l.deinit();
    try l.accept(arena, parsed.manifest);
    var m = parsed.manifest;
    m.layout = "";
    try std.testing.expectError(error.LayoutMismatch, l.accept(arena, m));
    m.layout = "dsv41-metal-slot/2";
    try std.testing.expectError(error.LayoutMismatch, l.accept(arena, m));
    m.layout = plan.native_layout;
    const changed = try arena.dupe(manifest.Layer, m.layers);
    const cparts = try arena.dupe(manifest.Part, changed[0].parts);
    cparts[0].shape = &.{ 128, 512 }; // a 128-slot window
    changed[0].parts = cparts;
    m.layers = changed;
    try std.testing.expectError(error.LayoutMismatch, l.accept(arena, m));

    // parts: a wrong dtype, a duplicate, a missing one
    var buf: [40]u8 = undefined;
    var ixk: ?ex.Part = null;
    for (parts) |p| if (p.spec.kind == .ixk and ixk == null) {
        ixk = p;
    };
    const k = ixk.?;
    try std.testing.expectError(error.BadPart, l.imp.put(0, k.spec.layer, k.spec.name(&buf), .bf16, k.spec.rows, k.spec.cols, k.bytes));
    try std.testing.expectError(error.BadPart, l.imp.put(0, k.spec.layer, k.spec.name(&buf), .u8, k.spec.rows, k.spec.cols * 2, k.bytes));
    try std.testing.expectError(error.BadPart, l.imp.put(0, k.spec.layer, "ring@0", .u8, k.spec.rows, k.spec.cols, k.bytes));
    const ps = try pieces(arena, parsed, rng);
    try feed(&l, ps[1..]);
    try std.testing.expectError(error.Incomplete, l.complete());
    try std.testing.expectError(error.Duplicate, feed(&l, ps[1..2]));
    try feed(&l, ps[0..1]);
    _ = try l.complete();
    try std.testing.expectEqual(@as(usize, 0), slotDiff(from, t.rel));

    // a protocol 2 reader takes the uint8 parts and the layout tag; a protocol 1 reader refuses the text
    var out: std.Io.Writer.Allocating = .init(arena);
    try manifest.write(parsed.manifest, &out.writer);
    try std.testing.expectError(error.BadManifest, manifest.parse(arena, out.written()));
    try std.testing.expectEqualStrings(plan.native_layout, (try manifest.parseUpTo(arena, out.written(), 2)).layout);
}

test "metal-native plan: runs order, a row past the groups, 68-byte u8 keys, 4-row carry, the ring in two 64-row parts" {
    const gpa = std.testing.allocator;
    const list = try plan.specs(gpa, shapeOf(257));
    defer gpa.free(list);
    var taps: u32 = 0;
    var last_layer: u32 = 0;
    for (list) |sp| {
        try std.testing.expect(sp.layer >= last_layer);
        last_layer = sp.layer;
        try std.testing.expect(sp.bytes() <= g.max_page_bytes);
        switch (sp.kind) {
            .swa => try std.testing.expectEqual(@as(u32, 144), sp.rows),
            .carry => try std.testing.expectEqual(@as(u32, 4), sp.rows),
            .ixk => {
                try std.testing.expectEqual(plan.Dtype.u8, sp.dtype);
                try std.testing.expectEqual(@as(u32, 68), sp.cols);
            },
            .taps => {
                taps += 1;
                try std.testing.expectEqual(@as(u32, 64), sp.rows);
                try std.testing.expectEqual(geo.layers, sp.layer);
            },
            .comp => try std.testing.expectEqual(plan.Dtype.bf16, sp.dtype),
            .ring => return error.RingInANativeImage,
        }
    }
    try std.testing.expectEqual(@as(u32, 2), taps);
    // 257 / 2 + 1 = 129 rows at a ratio-2 source, 258 at ratio 1, one per page part
    var rows_l2: u64 = 0;
    var rows_l20: u64 = 0;
    for (list) |sp| if (sp.kind == .comp) {
        if (sp.layer == 2) rows_l2 += sp.rows;
        if (sp.layer == 20) rows_l20 += sp.rows;
    };
    try std.testing.expectEqual(@as(u64, 129), rows_l2);
    try std.testing.expectEqual(@as(u64, 258), rows_l20);
    // a neutral shape names no taps part, a native one no drafter ring
    try std.testing.expectEqual(@as(?plan.Spec, null), plan.find(.{ .upto = 257 }, 40, "taps"));
    try std.testing.expectEqual(@as(?plan.Spec, null), plan.find(shapeOf(257), 40, "ring@0"));
    try std.testing.expect(plan.find(shapeOf(257), 40, "taps@64") != null);
    try std.testing.expectEqual(@as(?plan.Spec, null), plan.find(shapeOf(257), 40, "taps@32"));
    try std.testing.expectError(error.BadShape, (plan.Shape{ .upto = 9, .form = .metal_native, .ds_rows = 1 }).check());
    try std.testing.expectError(error.BadShape, (plan.Shape{ .upto = 9, .form = .metal_native, .shards = 2, .split = true }).check());
}
