//! A slot image over the protocol 2 wire on the GPU: fabric.decoder pulls CRC-checked frames into the landing's sink.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const ho = @import("handoff");
const rt = @import("handoff_roundtrip_test.zig");
const gt = @import("handoff_gates_test.zig");
const fs = @import("fixture_serve.zig");
const ff = @import("fixture_fwd.zig");

const api = host.api;
const Served = host.serve_lanes.Served;
const Target = pkg.target.Target;
const Entry = pkg.snapshots.Entry;
const wp = ho.wire_peer;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
const model = "dsv41-tiny";
/// a blank entry's bytes before anything lands in it
const poison = 0xA5;

/// What the producer's wire server changes in the MANIFEST it answers OPEN with (the frames stay the sealed state).
const Tamper = enum { none, layout, window, upto };

const Wired = struct { e: *Entry, err: ?anyerror, sent: u32, closes: u32 };

/// `parts` served over the fake link and pulled by fabric.decoder into a poisoned entry of `to`'s slot-0 rows.
fn overWire(a: std.mem.Allocator, g: *const rt.Geo, to: *Target, parts: []ho.export_cuda.Part, tokens: []const u32, tamper: Tamper) !Wired {
    const c = to.env.c;
    const upto: u64 = tokens.len;
    var prng: std.Random.DefaultPrng = .init(upto * 7 + @backingInt(tamper));
    var m = try wp.manifestOf(a, model, if (tamper == .upto) tokens[0 .. tokens.len - 1] else tokens, parts, ho.plan.native_layout);
    if (tamper == .layout) m.layout = "dsv41-metal-slot/99";
    if (tamper == .window) {
        const layers = try a.dupe(@TypeOf(m.layers[0]), m.layers);
        const ps = try a.dupe(@TypeOf(layers[0].parts[0]), layers[0].parts);
        ps[0].shape = try a.dupe(u64, &.{ ps[0].shape[0] - 16, ps[0].shape[1] });
        layers[0].parts = ps;
        m.layers = layers;
    }
    const p = try wp.pack(a, m, parts, try wp.interleaved(a, parts, prng.random()));
    const blank = try rt.blankEntry(a, c, tokens, try gt.placedRows(a, c, &to.slots[0], upto), to.slots[0].ring.len);
    @memset(blank.e.bytes, poison);
    @memset(std.mem.sliceAsBytes(blank.e.taps), poison);
    var l: ho.landing.Landing = undefined;
    try l.initNative(a, g.shape(c, upto), blank.rel);
    defer l.deinit();
    const got = try wp.pull(gpa, a, &p, .{ .model = model, .tokens = tokens, .protocol = 2 }, l.decoderSink());
    var out: Wired = .{ .e = blank.e, .err = null, .sent = got.sent, .closes = got.closes };
    if (got.got) |pulled| {
        try testing.expectEqual(@as(u64, parts.len), pulled.frames);
        _ = try l.complete();
    } else |e| out.err = e;
    return out;
}

/// The sender's sealed parts over the wire, landed in `to`'s slot 0: every frame pulled once, CLOSE answered.
fn wired(a: std.mem.Allocator, g: *const rt.Geo, to: *Target, sent: rt.Sent, tokens: []const u32) !*Entry {
    const w = try overWire(a, g, to, sent.parts, tokens, .none);
    try testing.expectEqual(@as(?anyerror, null), w.err);
    try testing.expectEqual(@as(u32, @intCast(sent.parts.len)), w.sent);
    try testing.expectEqual(@as(u32, 1), w.closes);
    try to.land(0, w.e);
    return w.e;
}

fn across(from_pooled: bool) !void {
    const from = try gt.open(from_pooled);
    defer fs.close(from);
    const to = try gt.open(!from_pooled);
    defer fs.close(to);
    const c = from.t.env.c;
    var g: rt.Geo = .{};
    g.init(c);
    const label = if (from_pooled) "wire pooled -> owned" else "wire owned -> pooled";
    for ([_]u64{ 3, 257, 600 }) |upto| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const prompt = try ff.ids(a, c, @intCast(upto + rt.tail), upto + 7);
        const sent = try rt.send(a, &g, from.t, prompt, upto);
        defer gpa.free(sent.image);
        defer gpa.free(sent.taps);
        const e = try wired(a, &g, to.t, sent, prompt[0..@intCast(upto)]);
        try gt.expectResumed(a, &g, to.t, sent, e, prompt, upto, label);
    }
}

test "dsv41 metal handoff wire: owned -> pooled through fabric.decoder, CRC on: 0 bytes differ, logits bit-equal" {
    try across(false);
}

test "dsv41 metal handoff wire: pooled -> owned through fabric.decoder, CRC on: 0 bytes differ, logits bit-equal" {
    try across(true);
}

fn drafted(from_pooled: bool) !u32 {
    const ma = try gt.open(from_pooled);
    defer fs.close(ma);
    const mb = try fs.open(gpa, io, rt.seed, .{ .slots = 1, .drafts = true, .pool = if (from_pooled) null else fs.limit });
    const served = try Served.open(gpa, io, mb.model(), ".", null);
    defer Served.close(served);
    const engine = served.engine();
    const c = ma.t.env.c;
    var g: rt.Geo = .{};
    g.init(c);
    const kind = if (from_pooled) "pooled -> owned" else "owned -> pooled";
    var same_replies: u32 = 0;
    var id: api.Id = 1;
    for ([_]u64{ 3, 144, 257, 900 }) |upto| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const prompt = try ff.ids(a, c, @intCast(upto + rt.tail), upto + 11);
        const sent = try rt.send(a, &g, ma.t, prompt, upto);
        defer gpa.free(sent.image);
        defer gpa.free(sent.taps);
        _ = try wired(a, &g, mb.t, sent, prompt[0..@intCast(upto)]);
        var box: rt.Box = .{};
        defer box.out.deinit(gpa);
        const req: api.Request = .{ .prompt = prompt, .max_tokens = rt.steps + 1, .drafts = true };
        id += 1;
        try engine.submit(id, &req, .{ .ctx = &box, .event = rt.Box.event });
        try box.wait();
        const same = std.mem.eql(u32, sent.toks, box.out.items);
        same_replies += @intFromBool(same and box.drafted > 0);
        rt.say(same and box.drafted > 0 and box.cached == upto, "wire {s} drafted upto {d}: reply == undrafted sender's {d} tokens: {}, drafted rows {d}, prefilled from the wire {d}", .{ kind, upto, rt.steps + 1, same, box.drafted, box.cached });
        try testing.expectEqual(api.Reason.length, box.reason.?);
        try testing.expectEqualSlices(u32, sent.toks, box.out.items);
        try testing.expect(box.drafted > 0);
        try testing.expectEqual(@as(u32, @intCast(upto)), box.cached);
    }
    try testing.expectEqual(@as(usize, 0), mb.t.cache.entries.items.len);
    return same_replies;
}

test "dsv41 metal handoff wire: DSpark-drafted replies after wire hand-offs across kinds == the sender's tokens" {
    const n = try drafted(false) + try drafted(true);
    rt.say(n == 8, "wire drafted: {d}/8 drafted replies identical to the undrafted sender's", .{n});
    try testing.expectEqual(@as(u32, 8), n);
}

test "dsv41 metal handoff wire: a tampered MANIFEST is Mismatch before any DATA, CLOSEd, and the slot lands the next" {
    const ma = try gt.open(false);
    defer fs.close(ma);
    const mb = try gt.open(true);
    defer fs.close(mb);
    const c = ma.t.env.c;
    var g: rt.Geo = .{};
    g.init(c);
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const upto: u64 = 257;
    const prompt = try ff.ids(a, c, @intCast(upto + rt.tail), upto + 13);
    const tokens = prompt[0..@intCast(upto)];
    const sent = try rt.send(a, &g, ma.t, prompt, upto);
    defer gpa.free(sent.image);
    defer gpa.free(sent.taps);
    const t = mb.t;
    for ([_]Tamper{ .layout, .window, .upto }) |tamper| {
        const before = try gt.ownBytes(a, &t.slots[0]);
        const hits = t.stats.hits;
        const w = try overWire(a, &g, t, sent.parts, tokens, tamper);
        const untouched = std.mem.allEqual(u8, w.e.bytes, poison) and std.mem.allEqual(u8, std.mem.sliceAsBytes(w.e.taps), poison);
        const slot_diff = rt.differing(before, try gt.ownBytes(a, &t.slots[0]));
        const name = if (w.err) |err| @errorName(err) else "pulled";
        const ok = std.mem.eql(u8, name, "Mismatch") and w.sent == 0 and w.closes == 1 and untouched and slot_diff == 0;
        rt.say(ok, "wire tampered {s}: {s}, {d} DATA frames sent, {d} CLOSE, entry untouched {}, {d} slot bytes changed", .{ @tagName(tamper), name, w.sent, w.closes, untouched, slot_diff });
        try testing.expectEqual(@as(?anyerror, error.Mismatch), w.err);
        try testing.expectEqual(@as(u32, 0), w.sent);
        try testing.expectEqual(@as(u32, 1), w.closes);
        try testing.expect(untouched);
        try testing.expectEqual(@as(usize, 0), slot_diff);
        try testing.expectEqual(@as(?*const Entry, null), t.slots[0].landed);
        try testing.expectEqual(hits, t.stats.hits);
        try testing.expectEqual(@as(usize, 0), t.cache.entries.items.len);
    }
    const e = try wired(a, &g, t, sent, tokens);
    try gt.expectResumed(a, &g, t, sent, e, prompt, upto, "wire after 3 tampered MANIFESTs, owned -> pooled");
}
