//! The hand-off's protocol 2 manifest and wire: one recurrent layer per model layer, a framed export landed whole.
const std = @import("std");
const fabric = @import("fabric");
const plan = @import("plan.zig");
const p2 = @import("p2.zig");
const ex = @import("export.zig");
const xr = @import("export_release.zig");
const landing = @import("landing.zig");
const metal = @import("metal.zig");
const nr = @import("native_roundtrip_test.zig");
const wp = @import("wire_peer.zig");

const wire = fabric.wire;
const manifest = fabric.manifest;
const decoder = fabric.decoder;
const model = "dsv41-test";
const chunk: u64 = 70 << 10;

fn shapeFor(upto: u64, shard: u32, shards: u32, ds_rows: u32) plan.Shape {
    return .{ .upto = upto, .shard = shard, .shards = shards, .split = shards > 1, .ds_rows = ds_rows, .chunk = chunk };
}

test "the manifest is one recurrent layer per model layer, and a changed one is refused by check" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const shape = shapeFor(300, 0, 1, 40);
    const specs = try plan.specs(arena, shape);
    const layers = try p2.describe(arena, specs);
    var m: fabric.manifest.Manifest = .{ .protocol = 2, .handoff = @splat(1), .model = model, .prompt_tokens = 300, .first_token = 0, .token_sha256 = fabric.wire.tokenSha256(&.{1}), .block_size = 1, .tp_rank = 0, .tp_size = 1, .layers = layers, .frames = 1 };
    try p2.check(arena, shape, m);
    for (layers) |l| try std.testing.expect(l.kind == .recurrent and l.parts.len > 0);
    try std.testing.expectEqual(@as(u32, 0), layers[0].index);
    try std.testing.expectEqualStrings("swa", layers[0].parts[0].name);
    try std.testing.expectEqual(fabric.manifest.Dtype.bfloat16, layers[0].parts[0].dtype);
    var carry_dt: ?fabric.manifest.Dtype = null;
    for (layers[2].parts) |pt| if (std.mem.eql(u8, pt.name, "carry")) {
        carry_dt = pt.dtype;
    };
    try std.testing.expectEqual(@as(?fabric.manifest.Dtype, .float32), carry_dt);
    m.prompt_tokens = 299;
    try std.testing.expectError(error.BadManifest, p2.check(arena, shape, m));
    m.prompt_tokens = 300;
    m.protocol = 1;
    try std.testing.expectError(error.BadManifest, p2.check(arena, shape, m));
    m.protocol = 2;
    try std.testing.expectError(error.BadManifest, p2.check(arena, shape, .{ .protocol = 2, .handoff = m.handoff, .model = model, .prompt_tokens = 300, .first_token = 0, .token_sha256 = m.token_sha256, .block_size = 1, .tp_rank = 0, .tp_size = 1, .layers = layers[1..], .frames = 1 }));
    const parts = try arena.dupe(fabric.manifest.Part, layers[0].parts);
    parts[0].shape = &.{ 127, 512 };
    const changed = try arena.dupe(fabric.manifest.Layer, layers);
    changed[0].parts = parts;
    m.layers = changed;
    try std.testing.expectError(error.BadManifest, p2.check(arena, shape, m));
}

test "a protocol 1 reader of the manifest text refuses it" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const specs = try plan.specs(arena, shapeFor(10, 0, 1, 0));
    const layers = try p2.describe(arena, specs);
    const m: fabric.manifest.Manifest = .{ .protocol = 2, .handoff = @splat(1), .model = model, .prompt_tokens = 10, .first_token = 0, .token_sha256 = fabric.wire.tokenSha256(&.{1}), .block_size = 1, .tp_rank = 0, .tp_size = 1, .layers = layers, .frames = 1 };
    var out: std.Io.Writer.Allocating = .init(arena);
    try fabric.manifest.write(m, &out.writer);
    try std.testing.expectError(error.BadManifest, fabric.manifest.parse(arena, out.written()));
    const back = try fabric.manifest.parseUpTo(arena, out.written(), 2);
    try std.testing.expectEqual(layers.len, back.layers.len);
}

const wire_uptos = [_]u64{ 1, 3, 128, 144, 257, 1200, 4097 };
const Packed = wp.Packed;

/// `parts` after `tokens` as their producer answers, frames in `order`, the manifest naming `layout`.
fn packExport(arena: std.mem.Allocator, tokens: []const u32, parts: []const ex.Part, order: []const usize, layout: []const u8) !Packed {
    return wp.pack(arena, try wp.manifestOf(arena, model, tokens, parts, layout), parts, order);
}

/// `p` pulled by fabric.decoder (reading protocols up to `protocol`) over a fake MCDMA link into `sink`.
fn pullOver(arena: std.mem.Allocator, p: *const Packed, tokens: []const u32, protocol: u16, sink: decoder.Sink) !wp.Pull {
    return wp.pull(std.testing.allocator, arena, p, .{ .model = model, .tokens = tokens, .protocol = protocol, .open_timeout_ns = std.time.ns_per_s }, sink);
}

/// The MANIFEST message read as a decoder of protocols up to `most` reads it.
fn announced(arena: std.mem.Allocator, msg: []const u8, most: u16) !manifest.Manifest {
    const h = switch (wire.unpackUpTo(msg, most)) {
        .ok => |h| h,
        .bad => return error.Protocol,
    };
    if (h.kind != .manifest) return error.Protocol;
    const m = try manifest.parseUpTo(arena, wire.body(msg, h), most);
    if (m.protocol != h.version or m.frames != h.frames) return error.Protocol;
    return m;
}

/// DATA messages in any order, each checked as fabric.decoder checks a frame (header, fit, CRC), then landed.
fn deliver(m: manifest.Manifest, msgs: []const []u8, sink: decoder.Sink) !void {
    for (msgs) |msg| {
        const h = switch (wire.unpackUpTo(msg, wire.recurrent_version)) {
            .ok => |h| h,
            .bad => return error.Protocol,
        };
        if (h.kind != .data or h.version != m.protocol or !std.mem.eql(u8, &h.handoff, &m.handoff)) return error.Protocol;
        const layer = m.layerByIndex(h.layer) orelse return error.Protocol;
        if (!decoder.frameFits(layer, h.row_start, h)) return error.Protocol;
        const payload = wire.body(msg, h);
        if (h.flags & wire.checked == 0 or wire.crc32(payload) != h.crc) return error.Corrupt;
        try sink.put_fn(sink.ptr, layer, h.row_start, h.rows, payload);
    }
}

/// A landed target against its source slot and the image export_release lays its parts out as.
fn expectLanded(arena: std.mem.Allocator, from: metal.Release, t: *const nr.Target, want: xr.Image) !void {
    try std.testing.expectEqual(@as(usize, 0), nr.slotDiff(from, t.rel));
    try std.testing.expectEqual(@as(usize, 0), t.outsidePoisoned());
    try std.testing.expectEqualSlices(u8, want.bytes, try nr.runsImage(arena, t.rel));
    try std.testing.expectEqualSlices(u8, want.taps, t.rel.taps);
}

test "metal-native over the wire: MANIFEST, DATA out of order, CLOSE through fabric.decoder; landed byte for byte" {
    var frames: usize = 0;
    var moved: usize = 0;
    var bytes: u64 = 0;
    for (wire_uptos) |upto| for ([_]nr.Kind{ .owned, .{ .shared = 256 * 3 } }) |kind| {
        var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var prng: std.Random.DefaultPrng = .init(upto * 131 + @intFromBool(kind == .owned));
        const rng = prng.random();
        const shape = nr.shapeOf(upto);
        const from = try nr.source(arena, rng, kind, upto);
        const parts = try xr.build(arena, shape, .{ .slot = from, .end = upto, .done = upto });
        const want = try xr.image(arena, shape, parts, try nr.rowsByLayer(arena, kind, upto));
        const tokens = try nr.tokens(arena, upto);
        const order = try wp.interleaved(arena, parts, rng);
        for (order, 0..) |o, f| moved += @intFromBool(o != f);
        const p = try packExport(arena, tokens, parts, order, plan.native_layout);
        const m = try announced(arena, p.manifest_msg, wire.recurrent_version);

        // no accept before the pull: the landing's decoder sink checks the MANIFEST before the first PULL
        const t = try nr.Target.init(arena, kind, upto);
        var l: landing.Landing = undefined;
        try l.initNative(arena, shape, t.rel);
        defer l.deinit();
        const got = try pullOver(arena, &p, tokens, wire.recurrent_version, l.decoderSink());
        const pulled = try got.got;
        try std.testing.expectEqual(@as(u64, parts.len), pulled.frames);
        try std.testing.expectEqual(@as(u32, @intCast(parts.len)), got.sent);
        try std.testing.expectEqual(@as(u32, 1), got.closes);
        try std.testing.expectEqualStrings(plan.native_layout, pulled.manifest.layout);
        try std.testing.expectEqual(upto, (try l.complete()).upto);
        try expectLanded(arena, from, &t, want);

        // every DATA message shuffled (inside a layer too), each read as the decoder reads a frame
        const shuffled = try arena.dupe([]u8, p.data);
        rng.shuffle([]u8, shuffled);
        const t2 = try nr.Target.init(arena, kind, upto);
        var l2: landing.Landing = undefined;
        try l2.initNative(arena, shape, t2.rel);
        defer l2.deinit();
        try l2.accept(arena, m);
        try deliver(m, shuffled, l2.decoderSink());
        _ = try l2.complete();
        try expectLanded(arena, from, &t2, want);
        frames += parts.len;
        bytes += pulled.bytes;
    };
    try std.testing.expect(moved > 0);
    std.debug.print("metal-native wire: {d} hand-offs, {d} DATA frames ({d} bytes, {d} pulled out of plan order), then all shuffled; 0 bytes differ\n", .{ wire_uptos.len * 2, frames, bytes, moved });
}

/// `p` with frame `k`'s message replaced by `msg`.
fn with(arena: std.mem.Allocator, p: Packed, k: usize, msg: []u8) !Packed {
    const data = try arena.dupe([]u8, p.data);
    data[k] = msg;
    return .{ .manifest_msg = p.manifest_msg, .data = data };
}

/// `p` pulled fails with `want` (CLOSE sent once opened, nothing outside the runs); read shuffled, with `shuffled`.
fn refused(arena: std.mem.Allocator, rng: std.Random, p: Packed, tokens: []const u32, protocol: u16, want: anyerror, shuffled: ?anyerror) !void {
    const upto = tokens.len;
    const t = try nr.Target.init(arena, .owned, upto);
    var l: landing.Landing = undefined;
    try l.initNative(arena, nr.shapeOf(upto), t.rel);
    defer l.deinit();
    const got = try pullOver(arena, &p, tokens, protocol, l.decoderSink());
    try std.testing.expectError(want, got.got);
    try std.testing.expectEqual(@as(u32, @intFromBool(protocol == wire.recurrent_version)), got.closes);
    try std.testing.expectError(error.Incomplete, l.complete());
    try std.testing.expectEqual(@as(usize, 0), t.outsidePoisoned());
    if (protocol != wire.recurrent_version) try std.testing.expect(std.mem.allEqual(u8, t.mem, nr.poison));
    const e = shuffled orelse return;
    const t2 = try nr.Target.init(arena, .owned, upto);
    var l2: landing.Landing = undefined;
    try l2.initNative(arena, nr.shapeOf(upto), t2.rel);
    defer l2.deinit();
    const msgs = try arena.dupe([]u8, p.data);
    rng.shuffle([]u8, msgs);
    try std.testing.expectError(e, deliver(try announced(arena, p.manifest_msg, wire.recurrent_version), msgs, l2.decoderSink()));
    try std.testing.expectError(error.Incomplete, l2.complete());
    try std.testing.expectEqual(@as(usize, 0), t2.outsidePoisoned());
}

test "over the wire, refused cleanly: protocol 1, a cut frame, a bad CRC, relabelled frames, a foreign layout" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(17);
    const rng = prng.random();
    const upto: u64 = 300;
    const shape = nr.shapeOf(upto);
    const from = try nr.source(arena, rng, .owned, upto);
    const parts = try xr.build(arena, shape, .{ .slot = from, .end = upto, .done = upto });
    const tokens = try nr.tokens(arena, upto);
    const p = try packExport(arena, tokens, parts, try wp.interleaved(arena, parts, rng), plan.native_layout);
    const k = p.data.len / 2;

    // a protocol 1 decoder finds the MANIFEST foreign: nothing opens, nothing lands
    try std.testing.expectError(error.Protocol, announced(arena, p.manifest_msg, wire.version));
    try refused(arena, rng, p, tokens, wire.version, error.Protocol, null);
    // a DATA frame under a protocol 1 header inside a protocol 2 export
    const v1 = try arena.dupe(u8, p.data[k]);
    std.mem.writeInt(u16, v1[4..6], wire.version, .little);
    try refused(arena, rng, try with(arena, p, k, v1), tokens, wire.recurrent_version, error.Protocol, error.Protocol);
    // a frame cut short of its header's byte count
    try refused(arena, rng, try with(arena, p, k, p.data[k][0 .. p.data[k].len - 1]), tokens, wire.recurrent_version, error.Protocol, error.Protocol);
    // a payload byte flipped: its CRC no longer holds
    const flipped = try arena.dupe(u8, p.data[k]);
    flipped[wire.header_bytes + 3] ^= 0x10;
    try refused(arena, rng, try with(arena, p, k, flipped), tokens, wire.recurrent_version, error.Corrupt, error.Corrupt);
    // a frame naming a layer the manifest does not hold
    const stray = try arena.dupe(u8, p.data[k]);
    std.mem.writeInt(u32, stray[32..36], 999, .little);
    try refused(arena, rng, try with(arena, p, k, stray), tokens, wire.recurrent_version, error.Protocol, error.Protocol);
    // a frame two bytes short of its part, its header and CRC consistent with that
    const short = try arena.dupe(u8, p.data[k][0 .. p.data[k].len - 2]);
    std.mem.writeInt(u64, short[56..64], short.len - wire.header_bytes, .little);
    std.mem.writeInt(u32, short[64..68], wire.crc32(short[wire.header_bytes..]), .little);
    try refused(arena, rng, try with(arena, p, k, short), tokens, wire.recurrent_version, error.Protocol, error.Protocol);
    // a frame claiming the next part of its layer out of the decoder's order
    var multi: usize = 0;
    while (std.mem.readInt(u64, p.data[multi][40..48], .little) != 0 or !hasSecond(p, multi)) multi += 1;
    const ahead = try arena.dupe(u8, p.data[multi]);
    std.mem.writeInt(u64, ahead[40..48], 1, .little);
    try refused(arena, rng, try with(arena, p, multi, ahead), tokens, wire.recurrent_version, error.Protocol, null);

    // the slot's layout is checked on the MANIFEST before a byte lands: another tag, another window
    const t = try nr.Target.init(arena, .owned, upto);
    var l: landing.Landing = undefined;
    try l.initNative(arena, shape, t.rel);
    defer l.deinit();
    const foreign = try packExport(arena, tokens, parts, try wp.interleaved(arena, parts, rng), "dsv41-metal-slot/2");
    try std.testing.expectError(error.LayoutMismatch, l.accept(arena, try announced(arena, foreign.manifest_msg, wire.recurrent_version)));
    const neutral = try packExport(arena, tokens, parts, try wp.interleaved(arena, parts, rng), "");
    try std.testing.expectError(error.LayoutMismatch, l.accept(arena, try announced(arena, neutral.manifest_msg, wire.recurrent_version)));
    var m = try announced(arena, p.manifest_msg, wire.recurrent_version);
    const layers = try arena.dupe(manifest.Layer, m.layers);
    const wide = try arena.dupe(manifest.Part, layers[0].parts);
    wide[0].shape = &.{ 128, 512 };
    layers[0].parts = wide;
    m.layers = layers;
    try std.testing.expectError(error.LayoutMismatch, l.accept(arena, m));
    try std.testing.expect(std.mem.allEqual(u8, t.mem, nr.poison));
    std.debug.print("metal-native wire refusals: 7 pulls and 4 manifests refused, CLOSE after every OPEN, 0 bytes outside the runs\n", .{});
}

/// Frame `f`'s layer has a second part.
fn hasSecond(p: Packed, f: usize) bool {
    const layer = std.mem.readInt(u32, p.data[f][32..36], .little);
    for (p.data) |d| if (std.mem.readInt(u32, d[32..36], .little) == layer and std.mem.readInt(u64, d[40..48], .little) == 1) return true;
    return false;
}

test "p2.shapeOf: a peer's drafter rows or rank past u32 are BadManifest, not a trap" {
    const parts = [_]manifest.Part{
        .{ .name = "ring", .shape = &.{ std.math.maxInt(u64), 512 }, .dims = &.{ .tap, .channel }, .dtype = .bfloat16 },
        .{ .name = "ring@1", .shape = &.{ 2, 512 }, .dims = &.{ .tap, .channel }, .dtype = .bfloat16 },
    };
    const layers = [_]manifest.Layer{.{ .index = 40, .kind = .recurrent, .shape = &.{}, .dims = &.{}, .dtype = .float32, .parts = &parts }};
    const geo = @import("geometry.zig").release;
    var m: manifest.Manifest = .{ .protocol = wire.recurrent_version, .handoff = @splat(0), .model = model, .prompt_tokens = 9, .first_token = 0, .token_sha256 = wire.tokenSha256(&.{9}), .block_size = 1, .tp_rank = 0, .tp_size = 1, .layers = &layers, .frames = 2 };
    try std.testing.expectError(error.BadManifest, p2.shapeOf(geo, m));
    m.layers = &.{};
    m.tp_rank = 1 << 32;
    try std.testing.expectError(error.BadManifest, p2.shapeOf(geo, m));
    m.tp_rank = 0;
    try std.testing.expectEqual(@as(u32, 0), (try p2.shapeOf(geo, m)).ds_rows);
}
