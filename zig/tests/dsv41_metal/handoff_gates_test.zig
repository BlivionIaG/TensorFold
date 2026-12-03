//! Hand-off gates on the GPU: slot images across owned and pooled slots, and refusals that leave the slot as it was.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const ho = @import("handoff");
const rt = @import("handoff_roundtrip_test.zig");
const fs = @import("fixture_serve.zig");
const ff = @import("fixture_fwd.zig");

const Config = host.config.Config;
const Target = pkg.target.Target;
const Slot = pkg.target.Slot;
const Entry = pkg.snapshots.Entry;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
const uptos = [_]u64{ 3, 128, 144, 257, 600 };

/// The image rows slot `s`'s kind holds at `upto` once a prompt is placed on it (a pooled slot binds its run then).
pub fn placedRows(a: std.mem.Allocator, c: *const Config, s: *const Slot, upto: u64) ![]usize {
    var probe = s.*;
    probe.kv.limit = fs.limit;
    return rt.imageRows(a, c, &probe, upto);
}

/// `entry` resumed on `to`: runs and ring == the sender's parts laid out in `to`'s rows, logits and tokens == sent.
pub fn expectResumed(a: std.mem.Allocator, g: *const rt.Geo, to: *Target, sent: rt.Sent, entry: *const Entry, prompt: []const u32, upto: u64, label: []const u8) !void {
    const c = to.env.c;
    const hits = to.stats.hits;
    const st = try to.startPrompt(0, prompt);
    try testing.expectEqual(@as(?*const Entry, entry), st.hit);
    const want = try ho.export_release.image(a, g.shape(c, upto), sent.parts, try rt.imageRows(a, c, st.s, upto));
    const img = try rt.imageOf(c, st.s, prompt[0..@intCast(upto)]);
    defer gpa.free(img.bytes);
    defer gpa.free(img.taps);
    const taps = std.mem.sliceAsBytes(img.taps);
    const diff = rt.differing(want.bytes, img.bytes) + rt.differing(want.taps, taps) + rt.differing(want.bytes, entry.bytes) + rt.differing(std.mem.sliceAsBytes(sent.taps), taps);
    const logits = try a.alloc(f32, (rt.steps + 1) * c.vocab);
    const toks = try a.alloc(u32, rt.steps + 1);
    try rt.finish(to, st.s, logits, toks);
    var equal_rows: usize = 0;
    for (0..rt.steps + 1) |r| equal_rows += @intFromBool(std.mem.eql(u8, std.mem.sliceAsBytes(sent.logits[r * c.vocab ..][0..c.vocab]), std.mem.sliceAsBytes(logits[r * c.vocab ..][0..c.vocab])));
    const e = rt.nrms(sent.logits, logits);
    const same = std.mem.eql(u32, sent.toks, toks);
    const entries = to.cache.entries.items.len;
    rt.say(diff == 0 and equal_rows == rt.steps + 1 and e == 0 and same and entries == 0, "{s} upto {d}: {d} slot bytes differ ({d} sent, {d} landed image bytes), logits rows bit-equal {d}/{d}, NRMS {e}, free-running {d}/{d}, cache entries {d}", .{ label, upto, diff, sent.image.len, want.bytes.len, equal_rows, rt.steps + 1, e, @as(usize, if (same) rt.steps else 0), rt.steps, entries });
    try testing.expectEqual(@as(usize, 0), diff);
    try testing.expectEqual(@as(usize, rt.steps + 1), equal_rows);
    try testing.expectEqual(@as(f64, 0), e);
    try testing.expectEqualSlices(u32, sent.toks, toks);
    try testing.expectEqual(hits + 1, to.stats.hits);
    try testing.expectEqual(@as(usize, 0), entries);
    try testing.expectEqual(@as(?*const Entry, null), to.slots[0].landed);
}

pub fn open(pooled: bool) !*pkg.serve.Metal {
    return fs.open(gpa, io, rt.seed, .{ .slots = 1, .drafts = false, .pool = if (pooled) fs.limit else null });
}

fn across(from_pooled: bool) !void {
    const from = try open(from_pooled);
    defer fs.close(from);
    const to = try open(!from_pooled);
    defer fs.close(to);
    const c = from.t.env.c;
    var g: rt.Geo = .{};
    g.init(c);
    const label = if (from_pooled) "pooled -> owned" else "owned -> pooled";
    for (uptos) |upto| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const prompt = try ff.ids(a, c, @intCast(upto + rt.tail), upto + 3);
        const sent = try rt.send(a, &g, from.t, prompt, upto);
        defer gpa.free(sent.image);
        defer gpa.free(sent.taps);
        const entry = try rt.receive(a, &g, to.t, sent.file, try placedRows(a, c, &to.t.slots[0], upto));
        try expectResumed(a, &g, to.t, sent, entry, prompt, upto, label);
    }
}

test "dsv41 metal handoff: owned -> pooled, the upto grid: 0 slot bytes differ, logits bit-equal, NRMS 0" {
    try across(false);
}

test "dsv41 metal handoff: pooled -> owned, the upto grid: 0 slot bytes differ, logits bit-equal, NRMS 0" {
    try across(true);
}

/// What a refused landing must leave as it was: windows, carries, an owned slot's pool and key rows, the taps ring.
pub fn ownBytes(a: std.mem.Allocator, s: *const Slot) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (s.kv.regions) |r| {
        try out.appendSlice(a, r.window.contents()[0..r.window.length()]);
        if (r.carry) |k| try out.appendSlice(a, k.contents()[0..k.length()]);
        if (!r.owned) continue;
        if (r.pool) |p| try out.appendSlice(a, p.contents()[0..p.length()]);
        if (r.keys) |k| try out.appendSlice(a, k.contents()[0..k.length()]);
    }
    try out.appendSlice(a, std.mem.sliceAsBytes(s.ring));
    return out.items;
}

/// The sender's refusals on its live slot buffers: an open cone, a state sealed elsewhere, a broken mirror half.
fn sendRefused(a: std.mem.Allocator, g: *const rt.Geo, t: *Target, prompt: []const u32, upto: u64) !rt.Sent {
    const c = t.env.c;
    const st = try t.startPrompt(0, prompt);
    const s = st.s;
    // the encoder ran to upto but the decoder's cone did not: a real open cone
    try t.pr.encode(t.promptEnv(), &s.kv, &s.tail, s.hist.items, @intCast(upto));
    try testing.expect(s.tail.end == upto and s.tail.done < upto);
    const rows = try rt.imageRows(a, c, s, upto);
    const rel = try rt.view(a, c, s, rows);
    const shape = g.shape(c, upto);
    try testing.expectError(error.ConeOpen, ho.export_release.build(a, shape, .{ .slot = rel, .end = s.tail.end, .done = s.tail.done }));
    try t.keepAt(s, @intCast(upto));
    try testing.expect(s.tail.end == upto and s.tail.done == upto);
    try testing.expectError(error.ConeOpen, ho.export_release.build(a, g.shape(c, upto + 1), .{ .slot = rel, .end = s.tail.end, .done = s.tail.done }));
    // one byte of one window's second mirror half, in the Metal buffer itself
    const w = s.kv.regions[c.layers - 1].window;
    const bytes = w.contents()[0..w.length()];
    bytes[bytes.len / 2 + 11] ^= 0x24;
    try testing.expectError(error.MirrorMismatch, ho.export_release.build(a, shape, .{ .slot = rel, .end = s.tail.end, .done = s.tail.done }));
    bytes[bytes.len / 2 + 11] ^= 0x24;
    const parts = try ho.export_release.build(a, shape, .{ .slot = rel, .end = s.tail.end, .done = s.tail.done });
    const img = try rt.imageOf(c, s, prompt[0..@intCast(upto)]);
    const back = try ho.export_release.image(a, shape, parts, rows);
    try testing.expectEqualSlices(u8, img.bytes, back.bytes);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(img.taps), back.taps);
    const file = try ho.blob.writeAs(a, "dsv41-tiny", prompt[0..@intCast(upto)], ho.plan.native_layout, parts);
    const out: rt.Sent = .{ .file = file, .image = img.bytes, .taps = img.taps, .logits = try a.alloc(f32, (rt.steps + 1) * c.vocab), .toks = try a.alloc(u32, rt.steps + 1), .rows = rows, .parts = parts };
    try rt.finish(t, s, out.logits, out.toks);
    return out;
}

/// `t`'s slot 0 after a refusal: nothing landed or live, no hit counted, nothing kept, its own bytes as they were.
fn expectUntouched(a: std.mem.Allocator, t: *Target, before: []const u8, hits: u64) !void {
    try testing.expectEqual(@as(?*const Entry, null), t.slots[0].landed);
    try testing.expect(!t.slots[0].live and !t.slots[0].filling);
    try testing.expectEqual(hits, t.stats.hits);
    try testing.expectEqual(@as(usize, 0), t.cache.entries.items.len);
    try testing.expectEqual(@as(usize, 0), rt.differing(before, try ownBytes(a, &t.slots[0])));
}

fn refusals(pooled: bool) !void {
    const ma = try open(pooled);
    defer fs.close(ma);
    const mb = try open(pooled);
    defer fs.close(mb);
    const c = ma.t.env.c;
    var g: rt.Geo = .{};
    g.init(c);
    const label = if (pooled) "pooled refusals, then" else "owned refusals, then";
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const upto: u64 = 257;
    const prompt = try ff.ids(a, c, @intCast(upto + rt.tail), upto + 9);
    const sent = try sendRefused(a, &g, ma.t, prompt, upto);
    defer gpa.free(sent.image);
    defer gpa.free(sent.taps);
    const t = mb.t;
    const e = try rt.landed(a, &g, t, sent.file, try placedRows(a, c, &t.slots[0], upto));

    // a live slot takes no landing
    const other = try ff.ids(a, c, 50, 5);
    const live = try t.startPrompt(0, other);
    t.pr.run(t.promptEnv(), &live.s.kv, &live.s.tail, live.s.hist.items) catch |err| return t.fail(err);
    _ = try t.endPrompt(live.s, null, null, other.len);
    try testing.expect(t.slots[0].live);
    try testing.expectError(error.SlotLive, t.land(0, e));
    try testing.expectEqual(@as(?*const Entry, null), t.slots[0].landed);
    t.target().release(0);

    // a ring of another size
    var ring = e.*;
    ring.taps = try a.alloc(u16, e.taps.len + 1);
    try testing.expectError(error.LandedMismatch, t.land(0, &ring));
    try testing.expectEqual(@as(?*const Entry, null), t.slots[0].landed);

    // landed states that do not start this prompt on this slot: refused by startPrompt, the slot as it was
    var ids = e.*;
    ids.ids = try a.dupe(u32, e.ids);
    ids.ids[ids.ids.len / 2] ^= 1;
    var whole = e.*;
    whole.ids = prompt;
    var short = e.*;
    short.bytes = e.bytes[0 .. e.bytes.len - 1];
    var long = e.*;
    long.bytes = try a.alloc(u8, e.bytes.len + c.head_dim * 2);
    for ([_]*const Entry{ &ids, &whole, &short, &long }) |bad| {
        const before = try ownBytes(a, &t.slots[0]);
        const hits = t.stats.hits;
        try t.land(0, bad);
        try testing.expectError(error.LandedMismatch, t.startPrompt(0, prompt));
        try expectUntouched(a, t, before, hits);
    }
    rt.say(true, "{s}: SlotLive on a live slot, LandedMismatch for another ring, a changed id, the whole prompt, {d} and {d} bytes for {d}; ConeOpen, MirrorMismatch on the sender", .{ if (pooled) "pooled" else "owned", short.bytes.len, long.bytes.len, e.bytes.len });

    // the right image then resumes as if nothing had been refused
    try t.land(0, e);
    try expectResumed(a, &g, t, sent, e, prompt, upto, label);
}

test "dsv41 metal handoff refusals, owned: land and startPrompt refuse cleanly; export refuses an open cone, a broken mirror" {
    try refusals(false);
}

test "dsv41 metal handoff refusals, pooled: land and startPrompt refuse cleanly; export refuses an open cone, a broken mirror" {
    try refusals(true);
}
