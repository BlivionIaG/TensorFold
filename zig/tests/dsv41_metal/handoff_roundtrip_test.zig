//! A slot image handed off (metal_native, protocol 2) between two tiny targets: same bytes, logits and replies.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const ho = @import("handoff");
const fs = @import("fixture_serve.zig");
const ff = @import("fixture_fwd.zig");

const api = host.api;
const Config = host.config.Config;
const Served = host.serve_lanes.Served;
const Target = pkg.target.Target;
const Entry = pkg.snapshots.Entry;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
pub const seed = 71;
/// greedy steps after the prompt; with its 40-row tail the largest upto stays inside fixture_serve.limit
pub const steps = 256;
pub const tail = 40;
const uptos = [_]u64{ 1, 2, 3, 127, 128, 129, 143, 144, 145, 255, 256, 257, 600, 900 };

pub fn say(ok: bool, comptime fmt: []const u8, args: anytype) void {
    std.debug.print("{s} dsv41 metal handoff: ", .{if (ok) "PASS" else "FAIL"});
    std.debug.print(fmt ++ "\n", args);
}

/// The tiny model's hand-off geometry: its layers, KV sources and taps ring width.
pub const Geo = struct {
    srcs: [8]ho.geometry.Source = undefined,
    geo: ho.geometry.Geometry = undefined,

    pub fn init(g: *Geo, c: *const Config) void {
        var n: usize = 0;
        for (0..c.layers) |l| if (c.isKvSource(@intCast(l))) {
            g.srcs[n] = .{ .layer = @intCast(l), .ratio = c.compressRatio(@intCast(l)) };
            n += 1;
        };
        g.geo = .{ .layers = c.layers, .mtp_layers = c.mtp_layers, .window = c.window, .head_dim = c.head_dim, .rope_dim = c.rope_dim, .index_dim = c.index_dim, .sources = g.srcs[0..n], .lookback = c.engram_max_ngram - 1, .tap_cols = @intCast(c.dspark_targets.len * c.hidden) };
    }

    pub fn shape(g: *const Geo, c: *const Config, upto: u64) ho.plan.Shape {
        return .{ .geo = g.geo, .upto = upto, .form = .metal_native, .native = .{ .window_slots = pkg.kv.windowSlots(c), .key_bytes = pkg.kv.index_key_bytes, .ring_rows = c.window } };
    }
};

/// The image rows a slot of this kind holds at each layer for `upto` positions (0 off the KV sources).
pub fn imageRows(a: std.mem.Allocator, c: *const Config, s: *const pkg.target.Slot, upto: u64) ![]usize {
    const out = try a.alloc(usize, c.layers);
    for (out, s.kv.regions, 0..) |*n, r, l| n.* = if (r.pool != null) pkg.snapshots.poolRowsOf(c, &s.kv, @intCast(l), upto) else 0;
    return out;
}

/// A live slot's host views as a native Release: whole windows, its image's pool and key rows, carries, the ring.
pub fn view(a: std.mem.Allocator, c: *const Config, s: *const pkg.target.Slot, rows: []const usize) !ho.metal.Release {
    const layers = try a.alloc(ho.metal.Release.Layer, c.layers);
    for (layers, s.kv.regions, rows) |*l, *r, n| {
        l.* = .{ .window = r.window.contents()[0..r.window.length()] };
        if (r.pool != null) {
            l.pool = pkg.kv.poolBytes(r, n * c.head_dim * 2);
            l.keys = pkg.kv.keysBytes(r, n * pkg.kv.index_key_bytes);
        }
        if (r.carry) |k| l.carry = k.contents()[0..k.length()];
    }
    return .{ .window_slots = pkg.kv.windowSlots(c), .layers = layers, .keys_stride = pkg.kv.index_key_bytes, .form = .native, .taps = std.mem.sliceAsBytes(s.ring), .ring_rows = c.window };
}

/// A landed entry for a slot of the same kind: its bytes in snapshots.runs order, a native Release over them.
pub fn blankEntry(a: std.mem.Allocator, c: *const Config, ids: []const u32, rows: []const usize, ring: usize) !struct { e: *Entry, rel: ho.metal.Release } {
    const wbytes = 2 * @as(usize, pkg.kv.windowSlots(c)) * c.head_dim * 2;
    var total: usize = 0;
    for (rows, 0..) |n, l| {
        total += wbytes + n * (c.head_dim * 2 + pkg.kv.index_key_bytes);
        if (c.isKvSource(@intCast(l)) and c.compressRatio(@intCast(l)) > 1) total += 4 * @as(usize, c.head_dim) * 4;
    }
    const e = try a.create(Entry);
    e.* = .{ .ids = try a.dupe(u32, ids), .bytes = try a.alloc(u8, total), .taps = try a.alloc(u16, ring), .logits = null };
    const layers = try a.alloc(ho.metal.Release.Layer, c.layers);
    var at: usize = 0;
    for (layers, rows, 0..) |*l, n, i| {
        const take = struct {
            fn f(b: []u8, p: *usize, len: usize) []u8 {
                defer p.* += len;
                return b[p.*..][0..len];
            }
        }.f;
        l.* = .{ .window = take(e.bytes, &at, wbytes) };
        if (!c.isKvSource(@intCast(i))) continue;
        l.pool = take(e.bytes, &at, n * c.head_dim * 2);
        l.keys = take(e.bytes, &at, n * pkg.kv.index_key_bytes);
        if (c.compressRatio(@intCast(i)) > 1) l.carry = take(e.bytes, &at, 4 * @as(usize, c.head_dim) * 4);
    }
    std.debug.assert(at == total);
    return .{ .e = e, .rel = .{ .window_slots = pkg.kv.windowSlots(c), .layers = layers, .keys_stride = pkg.kv.index_key_bytes, .form = .native, .taps = std.mem.sliceAsBytes(e.taps), .ring_rows = c.window } };
}

/// The image snapshots.Store keeps of `s` after `ids` (its runs, then the ring), gpa-owned.
pub fn imageOf(c: *const Config, s: *const pkg.target.Slot, ids: []const u32) !struct { bytes: []u8, taps: []u16 } {
    var st: pkg.snapshots.Store = .{ .a = gpa, .cap = 1 << 40 };
    defer st.deinit();
    try st.save(c, &s.kv, ids, s.ring, null);
    const e = st.entries.items[0];
    return .{ .bytes = try gpa.dupe(u8, e.bytes), .taps = try gpa.dupe(u16, e.taps) };
}

/// One step's logits (the window's one row) and the greedy choice.
fn step(t: *Target, at: u64, tok: u32, logits: []f32) !u32 {
    var ch: [1]u32 = undefined;
    var cs = [_][]u32{&ch};
    try t.target().window(&.{.{ .slot = 0, .start = at, .tokens = &.{tok}, .parents = null, .draws = &.{at + 1}, .sampling = null }}, &cs);
    @memcpy(logits, t.b.logitsOf(t.env.c, 1)[0..logits.len]);
    return ch[0];
}

/// The prompt's rows past the state, its choice and `steps` greedy ones: logits rows [steps + 1][vocab], the tokens.
pub fn finish(t: *Target, s: *pkg.target.Slot, logits: []f32, toks: []u32) !void {
    const c = t.env.c;
    const V: usize = c.vocab;
    const n: u64 = s.hist.items.len;
    t.pr.run(t.promptEnv(), &s.kv, &s.tail, s.hist.items) catch |e| return t.fail(e);
    toks[0] = try t.endPrompt(s, null, null, n);
    @memcpy(logits[0..V], t.pr.logits(c)[(t.pr.head - 1) * V ..][0..V]);
    for (1..steps + 1) |i| toks[i] = try step(t, n + i - 1, toks[i - 1], logits[i * V ..][0..V]);
    t.target().release(0);
}

pub const Sent = struct { file: []u8, image: []u8, taps: []u16, logits: []f32, toks: []u32, rows: []usize, parts: []ho.export_cuda.Part };

/// Target A: the prompt to `upto` (keepAt), the image exported and filed, then the rest of the prompt and the steps.
pub fn send(a: std.mem.Allocator, g: *const Geo, t: *Target, prompt: []const u32, upto: u64) !Sent {
    const c = t.env.c;
    const st = try t.startPrompt(0, prompt);
    const s = st.s;
    try t.keepAt(s, @intCast(upto));
    const rows = try imageRows(a, c, s, upto);
    const img = try imageOf(c, s, prompt[0..@intCast(upto)]);
    const parts = try ho.export_release.build(a, g.shape(c, upto), .{ .slot = try view(a, c, s, rows), .end = s.tail.end, .done = s.tail.done });
    // the parts laid out as the image snapshots.Store keeps are byte for byte that image
    const back = try ho.export_release.image(a, g.shape(c, upto), parts, rows);
    try testing.expectEqualSlices(u8, img.bytes, back.bytes);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(img.taps), back.taps);
    const file = try ho.blob.writeAs(a, "dsv41-tiny", prompt[0..@intCast(upto)], ho.plan.native_layout, parts);
    const out: Sent = .{ .file = file, .image = img.bytes, .taps = img.taps, .logits = try a.alloc(f32, (steps + 1) * c.vocab), .toks = try a.alloc(u32, steps + 1), .rows = rows, .parts = parts };
    try finish(t, s, out.logits, out.toks);
    return out;
}

/// The filed image landed in an entry laid out with `rows` (a slot 0 of `t`'s kind holds them), not yet handed over.
pub fn landed(a: std.mem.Allocator, g: *const Geo, t: *Target, file: []const u8, rows: []const usize) !*Entry {
    const c = t.env.c;
    const parsed = try ho.blob.Blob.parse(a, file);
    const upto = parsed.manifest.prompt_tokens;
    const blank = try blankEntry(a, c, parsed.tokens, rows, t.slots[0].ring.len);
    var l: ho.landing.Landing = undefined;
    try l.initNative(a, g.shape(c, upto), blank.rel);
    defer l.deinit();
    try l.accept(a, parsed.manifest);
    try parsed.feed(l.decoderSink());
    _ = try l.complete();
    return blank.e;
}

/// The filed image landed in an entry for slot 0 of `t` and handed to the slot.
pub fn receive(a: std.mem.Allocator, g: *const Geo, t: *Target, file: []const u8, rows: []const usize) !*Entry {
    const e = try landed(a, g, t, file, rows);
    try t.land(0, e);
    return e;
}

pub fn differing(x: []const u8, y: []const u8) usize {
    if (x.len != y.len) return @max(x.len, y.len);
    var n: usize = 0;
    for (x, y) |p, q| n += @intFromBool(p != q);
    return n;
}

pub fn nrms(want: []const f32, got: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (want, got) |w, x| {
        const d = @as(f64, x) - w;
        num += d * d;
        den += @as(f64, w) * w;
    }
    return @sqrt(num / @max(den, 1e-300));
}

fn handoff(pooled: bool) !void {
    const opts: fs.Opts = .{ .slots = 1, .drafts = false, .pool = if (pooled) fs.limit else null };
    const ma = try fs.open(gpa, io, seed, opts);
    defer fs.close(ma);
    const mb = try fs.open(gpa, io, seed, opts);
    defer fs.close(mb);
    const c = ma.t.env.c;
    var g: Geo = .{};
    g.init(c);
    const kind = if (pooled) "pooled" else "owned";
    var worst: f64 = 0;
    for (uptos) |upto| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const prompt = try ff.ids(a, c, @intCast(upto + tail), upto);
        const sent = try send(a, &g, ma.t, prompt, upto);
        defer gpa.free(sent.image);
        defer gpa.free(sent.taps);
        const entry = try receive(a, &g, mb.t, sent.file, sent.rows);
        const hits = mb.t.stats.hits;
        const st = try mb.t.startPrompt(0, prompt);
        try testing.expectEqual(@as(?*const Entry, entry), st.hit);
        // B's slot right after the restore against A's at upto, and the landed entry itself
        const img = try imageOf(c, st.s, prompt[0..@intCast(upto)]);
        defer gpa.free(img.bytes);
        defer gpa.free(img.taps);
        const diff = differing(sent.image, img.bytes) + differing(std.mem.sliceAsBytes(sent.taps), std.mem.sliceAsBytes(img.taps)) + differing(sent.image, entry.bytes);
        const logits = try a.alloc(f32, (steps + 1) * c.vocab);
        const toks = try a.alloc(u32, steps + 1);
        try finish(mb.t, st.s, logits, toks);
        var equal_rows: usize = 0;
        for (0..steps + 1) |r| equal_rows += @intFromBool(std.mem.eql(u8, std.mem.sliceAsBytes(sent.logits[r * c.vocab ..][0..c.vocab]), std.mem.sliceAsBytes(logits[r * c.vocab ..][0..c.vocab])));
        const e = nrms(sent.logits, logits);
        worst = @max(worst, e);
        const ok = diff == 0 and equal_rows == steps + 1 and e == 0 and std.mem.eql(u32, sent.toks, toks);
        say(ok, "{s} upto {d} of {d}: {d} slot bytes differ ({d} image bytes), logits rows bit-equal {d}/{d}, NRMS {e}, free-running {d}/{d}", .{ kind, upto, prompt.len, diff, sent.image.len, equal_rows, steps + 1, e, @as(usize, if (std.mem.eql(u32, sent.toks, toks)) steps else 0), steps });
        try testing.expectEqual(@as(usize, 0), diff);
        try testing.expectEqual(@as(usize, steps + 1), equal_rows);
        try testing.expectEqualSlices(u32, sent.toks, toks);
        // the landed state is restored as a hit and never kept: the receiver's prompt cache holds nothing
        try testing.expectEqual(hits + 1, mb.t.stats.hits);
        try testing.expectEqual(@as(usize, 0), mb.t.cache.entries.items.len);
        try testing.expectEqual(@as(?*const Entry, null), mb.t.slots[0].landed);
    }
    say(worst == 0, "{s}: {d} hand-offs, NRMS worst {e}", .{ kind, uptos.len, worst });
}

test "dsv41 metal handoff: owned slots, the upto grid: 0 slot bytes differ, logits bit-equal, NRMS 0" {
    try handoff(false);
}

test "dsv41 metal handoff: pooled slots (one shared pool), the upto grid: 0 slot bytes differ, logits bit-equal" {
    try handoff(true);
}

/// A reply's tokens, drafted rows and prefilled rows, written on LaneHost's thread.
pub const Box = struct {
    mutex: std.Io.Mutex = .init,
    out: std.ArrayList(u32) = .empty,
    done: bool = false,
    reason: ?api.Reason = null,
    drafted: u64 = 0,
    cached: u32 = 0,

    pub fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(io);
        defer b.mutex.unlock(io);
        switch (e.*) {
            .tokens => |ts| b.out.appendSlice(gpa, ts) catch {},
            .finished => |fin| {
                b.done = true;
                b.reason = fin.reason;
                b.drafted = fin.stats.drafted;
            },
            .prefilled => |n| b.cached = n,
            else => {},
        }
    }

    pub fn wait(b: *Box) !void {
        for (0..600_000) |_| {
            b.mutex.lockUncancelable(io);
            const done = b.done;
            b.mutex.unlock(io);
            if (done) return;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }
};

fn drafted(pooled: bool) !void {
    const ma = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .pool = if (pooled) fs.limit else null });
    defer fs.close(ma);
    const mb = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = true, .pool = if (pooled) fs.limit else null });
    const served = try Served.open(gpa, io, mb.model(), ".", null);
    defer Served.close(served);
    const engine = served.engine();
    const c = ma.t.env.c;
    var g: Geo = .{};
    g.init(c);
    const kind = if (pooled) "pooled" else "owned";
    var id: api.Id = 1;
    for ([_]u64{ 3, 144, 257, 900 }) |upto| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const prompt = try ff.ids(a, c, @intCast(upto + tail), upto + 5);
        const sent = try send(a, &g, ma.t, prompt, upto);
        defer gpa.free(sent.image);
        defer gpa.free(sent.taps);
        _ = try receive(a, &g, mb.t, sent.file, sent.rows);
        var box: Box = .{};
        defer box.out.deinit(gpa);
        const req: api.Request = .{ .prompt = prompt, .max_tokens = steps + 1, .drafts = true };
        id += 1;
        try engine.submit(id, &req, .{ .ctx = &box, .event = Box.event });
        try box.wait();
        const same = std.mem.eql(u32, sent.toks, box.out.items);
        say(same and box.drafted > 0 and box.cached == upto, "{s} drafted upto {d}: reply == undrafted sender's {d} tokens: {}, drafted rows {d}, prefilled from the hand-off {d}", .{ kind, upto, steps + 1, same, box.drafted, box.cached });
        try testing.expectEqual(api.Reason.length, box.reason.?);
        try testing.expectEqualSlices(u32, sent.toks, box.out.items);
        try testing.expect(box.drafted > 0);
        try testing.expectEqual(@as(u32, @intCast(upto)), box.cached);
    }
    try testing.expectEqual(@as(usize, 0), mb.t.cache.entries.items.len);
}

test "dsv41 metal handoff: a DSpark-drafted reply after the hand-off == the sender's undrafted greedy tokens, owned" {
    try drafted(false);
}

test "dsv41 metal handoff: a DSpark-drafted reply after the hand-off == the sender's undrafted greedy tokens, pooled" {
    try drafted(true);
}

test {
    _ = @import("handoff_gates_test.zig");
}

test {
    _ = @import("handoff_wire_test.zig");
}
