//! The decoder's side of a handoff: OPEN until the export is recorded, PULL every frame into a sink, then CLOSE.
const std = @import("std");
const wire = @import("wire.zig");
const manifest = @import("manifest.zig");
const mailbox = @import("mailbox.zig");
const words = @import("words.zig");
const Allocator = std.mem.Allocator;

pub const Error = error{ Refused, Protocol, Mismatch, Corrupt, Expired } || mailbox.Error || manifest.Error;

/// What the decoder knows the export must be: the same checkpoint, prompt and tensor-parallel rank.
pub const Expect = struct {
    model: []const u8,
    tokens: []const u32,
    tp_rank: u64 = 0,
    tp_size: u64 = 1,
    checksum: bool = true,
    open_timeout_ns: u64 = 30 * std.time.ns_per_s,
    /// The newest protocol this decoder reads: 2 takes recurrent layers; 1 refuses a protocol 2 export as foreign.
    protocol: u16 = wire.version,
};

/// Where pulled rows go: rows [row_start, row_start + rows) of `layer`, C-contiguous in the manifest's shape.
pub const Sink = struct {
    ptr: *anyopaque,
    put_fn: *const fn (ptr: *anyopaque, layer: *const manifest.Layer, row_start: u64, rows: u64, bytes: []const u8) anyerror!void,
    /// The manifest before any PULL: an error refuses the export (Mismatch, its name the reason) and asks for CLOSE.
    accept_fn: ?*const fn (ptr: *anyopaque, arena: Allocator, m: manifest.Manifest) anyerror!void = null,
};

/// The producer's ERROR text, kept for the caller's message.
pub const Reason = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    pub fn text(r: *const Reason) []const u8 {
        return r.buf[0..r.len];
    }

    fn set(r: *Reason, s: []const u8) void {
        r.len = @min(s.len, r.buf.len);
        @memcpy(r.buf[0..r.len], s[0..r.len]);
    }
};

pub const Pulled = struct { manifest: manifest.Manifest, frames: u64, bytes: u64 };

/// Pull one handoff over `client`; any failure after OPEN still asks the producer to CLOSE it.
pub fn pull(arena: Allocator, client: *mailbox.Client, handoff: [16]u8, expect: Expect, sink: Sink, reason: *Reason) Error!Pulled {
    const m = try open(arena, client, handoff, expect, reason);
    if (sink.accept_fn) |accept| accept(sink.ptr, arena, m) catch |e| {
        reason.set(@errorName(e));
        if (!client.poisoned) close(client, handoff) catch {};
        return error.Mismatch;
    };
    const got = frames(client, handoff, m, expect, sink, reason) catch |err| {
        if (!client.poisoned) close(client, handoff) catch {};
        return err;
    };
    try close(client, handoff);
    return got;
}

fn request(client: *mailbox.Client, kind: wire.Kind, handoff: [16]u8, frame: u32, payload: []const u8, most: u16) Error!wire.Header {
    var msg: [wire.header_bytes + 32]u8 = undefined;
    msg[0..wire.header_bytes].* = wire.pack(.{ .kind = kind, .handoff = handoff, .frame = frame, .nbytes = payload.len });
    @memcpy(msg[wire.header_bytes..][0..payload.len], payload);
    const reply = try client.call(msg[0 .. wire.header_bytes + payload.len]);
    const h = switch (wire.unpackUpTo(reply, most)) {
        .ok => |h| h,
        .bad => return error.Protocol,
    };
    if (!std.mem.eql(u8, &h.handoff, &handoff) and h.kind != .@"error") return error.Protocol;
    return h;
}

fn open(arena: Allocator, client: *mailbox.Client, handoff: [16]u8, expect: Expect, reason: *Reason) Error!manifest.Manifest {
    const options = if (expect.checksum) "{\"checksum\": true}" else "{\"checksum\": false}";
    const deadline = words.nowNs() + expect.open_timeout_ns;
    var nap: u64 = std.time.ns_per_ms;
    while (true) {
        const h = try request(client, .open, handoff, 0, options, expect.protocol);
        const reply = client.box.replyPayload();
        switch (h.kind) {
            .wait => {
                if (words.nowNs() >= deadline) return error.Expired;
                words.pause(nap);
                nap = @min(nap * 2, 20 * std.time.ns_per_ms);
            },
            .@"error" => {
                reason.set(wire.body(reply, h));
                return error.Refused;
            },
            .manifest => return opened(arena, reply, h, handoff, expect) catch |err| {
                // the producer recorded an OPEN: a manifest refused here still asks it to CLOSE the export
                if (!client.poisoned) close(client, handoff) catch {};
                return err;
            },
            else => return error.Protocol,
        }
    }
}

/// The MANIFEST reply parsed, in the protocol its header names, and checked against what the decoder expects.
fn opened(arena: Allocator, reply: []const u8, h: wire.Header, handoff: [16]u8, expect: Expect) Error!manifest.Manifest {
    const m = try manifest.parseUpTo(arena, try arena.dupe(u8, wire.body(reply, h)), expect.protocol);
    if (m.protocol != h.version) return error.Protocol;
    try check(m, h, handoff, expect);
    return m;
}

/// The manifest must be for this prompt, checkpoint and rank, and its layers must be ones the sink can place.
fn check(m: manifest.Manifest, h: wire.Header, handoff: [16]u8, expect: Expect) Error!void {
    if (!std.mem.eql(u8, &m.handoff, &handoff) or m.frames != h.frames) return error.Protocol;
    if (!std.mem.eql(u8, m.model, expect.model) or m.prompt_tokens != expect.tokens.len) return error.Mismatch;
    if (!std.mem.eql(u8, &m.token_sha256, &wire.tokenSha256(expect.tokens))) return error.Mismatch;
    if (m.tp_rank != expect.tp_rank or m.tp_size != expect.tp_size or m.first_token % m.block_size != 0) return error.Mismatch;
    for (m.layers, 0..) |l, i| {
        for (m.layers[0..i]) |o| if (o.index == l.index) return error.Protocol;
    }
}

fn frames(client: *mailbox.Client, handoff: [16]u8, m: manifest.Manifest, expect: Expect, sink: Sink, reason: *Reason) Error!Pulled {
    var next: [512]u64 = @splat(0);
    if (m.layers.len > next.len) return error.Protocol;
    var bytes: u64 = 0;
    for (0..m.frames) |i| {
        const frame: u32 = @intCast(i);
        const h = try request(client, .pull, handoff, frame, "", m.protocol);
        const reply = client.box.replyPayload();
        if (h.kind == .@"error") {
            reason.set(wire.body(reply, h));
            return error.Refused;
        }
        if (h.kind != .data or h.frame != frame or h.frames != m.frames or h.version != m.protocol) return error.Protocol;
        const at = for (m.layers, 0..) |l, j| {
            if (l.index == h.layer) break j;
        } else return error.Protocol;
        const layer = &m.layers[at];
        if (!frameFits(layer, next[at], h)) return error.Protocol;
        const payload = wire.body(reply, h);
        if (expect.checksum and (h.flags & wire.checked == 0 or wire.crc32(payload) != h.crc)) return error.Corrupt;
        sink.put_fn(sink.ptr, layer, h.row_start, h.rows, payload) catch return error.Protocol;
        next[at] += h.rows;
        bytes += h.nbytes;
    }
    for (m.layers, 0..) |l, j| if (next[j] != l.rows()) return error.Protocol;
    return .{ .manifest = m, .frames = m.frames, .bytes = bytes };
}

/// `h` is `layer`'s next frame: it starts at `next`, its rows stay inside the layer and its bytes are exactly theirs.
pub fn frameFits(layer: *const manifest.Layer, next: u64, h: wire.Header) bool {
    if (h.row_start != next or h.row_start > layer.rows() or h.rows == 0 or h.rows > layer.rows() - h.row_start) return false;
    if (layer.kind == .recurrent) return h.nbytes == layer.frameBytes(h.row_start, h.rows) orelse return false;
    return h.nbytes == h.rows * layer.rowBytes(); // at most the layer's bytes, which manifest.parse checked fit u64
}

fn close(client: *mailbox.Client, handoff: [16]u8) Error!void {
    const h = try request(client, .close, handoff, 0, "", wire.recurrent_version);
    if (h.kind != .ack) return error.Protocol;
}

test "handoff frames: rows past the layer or bytes not theirs are refused, and no sum can wrap" {
    const layer: manifest.Layer = .{ .index = 0, .kind = .attention, .shape = &.{ 4, 8 }, .dims = &.{ .block, .head_dim }, .dtype = .bfloat16 };
    const ok: wire.Header = .{ .kind = .data, .handoff = @splat(0), .frame = 0, .frames = 2, .layer = 0, .flags = 0, .row_start = 2, .rows = 2, .nbytes = 32, .crc = 0 };
    try std.testing.expect(frameFits(&layer, 2, ok));
    var h = ok;
    h.rows = std.math.maxInt(u64) - 1; // row_start + rows wraps past 2^64
    try std.testing.expect(!frameFits(&layer, 2, h));
    h = ok;
    h.rows = 3;
    try std.testing.expect(!frameFits(&layer, 2, h));
    h = ok;
    h.nbytes = 31;
    try std.testing.expect(!frameFits(&layer, 2, h));
    try std.testing.expect(!frameFits(&layer, 1, ok));
}

test "handoff frames: a recurrent layer's frame is one whole part, its bytes exactly that part's" {
    const parts = [_]manifest.Part{
        .{ .name = "a", .shape = &.{ 2, 4 }, .dims = &.{ .tap, .channel }, .dtype = .bfloat16 },
        .{ .name = "b", .shape = &.{ 3, 68 }, .dims = &.{ .tap, .channel }, .dtype = .uint8 },
    };
    const layer: manifest.Layer = .{ .index = 0, .kind = .recurrent, .shape = &.{}, .dims = &.{}, .dtype = .float32, .parts = &parts };
    const ok: wire.Header = .{ .version = wire.recurrent_version, .kind = .data, .handoff = @splat(0), .frame = 1, .frames = 2, .layer = 0, .flags = 0, .row_start = 1, .rows = 1, .nbytes = 3 * 68, .crc = 0 };
    try std.testing.expect(frameFits(&layer, 1, ok));
    var h = ok;
    h.nbytes = 16; // part a's bytes under part b's name
    try std.testing.expect(!frameFits(&layer, 1, h));
    h = ok;
    h.rows = 2; // two parts in one frame
    try std.testing.expect(!frameFits(&layer, 1, h));
    h = ok;
    h.row_start = 2;
    try std.testing.expect(!frameFits(&layer, 2, h));
}

test "a manifest refused by the sink or the decoder: Mismatch, CLOSE sent, no PULL and no put, the client usable" {
    const gpa = std.testing.allocator;
    var link = try @import("link_fake.zig").Link.init(gpa, 4 << 20, 4 << 20, true, .immediate);
    defer link.deinit();
    link.up();
    const near = link.box(0);
    const far = link.box(1);
    const id: [16]u8 = @splat(3);
    const tokens = [_]u32{ 1, 2, 3 };
    const layers = [_]manifest.Layer{.{ .index = 11, .kind = .mla, .shape = &.{ 1, 16, 576 }, .dims = &.{ .block, .token, .latent }, .dtype = .bfloat16, .latent_size = 512, .rope_size = 64 }};
    var text: std.Io.Writer.Allocating = .init(gpa);
    defer text.deinit();
    try manifest.write(.{ .protocol = 1, .handoff = id, .model = "m", .prompt_tokens = 3, .first_token = 0, .token_sha256 = wire.tokenSha256(&tokens), .block_size = 16, .tp_rank = 0, .tp_size = 1, .layers = &layers, .frames = 1 }, &text.writer);
    // the producer: OPEN gets the manifest, PULL an ERROR (counted), CLOSE an ACK (counted)
    const Peer = struct {
        service: mailbox.Service,
        id: [16]u8,
        text: []const u8,
        stop: std.atomic.Value(bool) = .init(false),
        pulls: std.atomic.Value(u32) = .init(0),
        closes: std.atomic.Value(u32) = .init(0),

        fn run(p: *@This()) void {
            while (!p.stop.load(.acquire)) {
                const req = (p.service.next(std.time.ns_per_ms) catch return) orelse continue;
                const h = switch (wire.unpack(req.payload)) {
                    .ok => |h| h,
                    .bad => return,
                };
                const out = p.service.replyArea();
                const kind: wire.Kind = switch (h.kind) {
                    .open => .manifest,
                    .pull => .@"error",
                    .close => .ack,
                    else => return,
                };
                const body: []const u8 = if (kind == .manifest) p.text else "";
                if (kind == .@"error") _ = p.pulls.fetchAdd(1, .release);
                if (kind == .ack) _ = p.closes.fetchAdd(1, .release);
                out[0..wire.header_bytes].* = wire.pack(.{ .kind = kind, .handoff = p.id, .frames = 1, .nbytes = body.len });
                @memcpy(out[wire.header_bytes..][0..body.len], body);
                p.service.publish(req.seq, wire.header_bytes + body.len) catch return;
            }
        }
    };
    var peer: Peer = .{ .service = mailbox.Service.init(&far, words.native), .id = id, .text = text.written() };
    var stop: std.atomic.Value(bool) = .init(false);
    const daemons = try std.Thread.spawn(.{}, @import("link_fake.zig").Link.run, .{ &link, &stop });
    const service = try std.Thread.spawn(.{}, Peer.run, .{&peer});
    defer {
        stop.store(true, .release);
        peer.stop.store(true, .release);
        daemons.join();
        service.join();
    }
    const Seen = struct {
        refuse: bool = true,
        accepts: u32 = 0,
        puts: u32 = 0,

        fn accept(ptr: *anyopaque, _: Allocator, m: manifest.Manifest) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            s.accepts += 1;
            if (s.refuse and m.layers.len == 1) return error.ForeignLayout;
        }

        fn put(ptr: *anyopaque, _: *const manifest.Layer, _: u64, _: u64, _: []const u8) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(ptr));
            s.puts += 1;
        }
    };
    var seen: Seen = .{};
    const sink: Sink = .{ .ptr = &seen, .put_fn = Seen.put, .accept_fn = Seen.accept };
    var client = try mailbox.Client.init(&near, words.native, 5 * std.time.ns_per_s);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var reason: Reason = .{};
    const expect: Expect = .{ .model = "m", .tokens = &tokens, .open_timeout_ns = std.time.ns_per_s };
    try std.testing.expectError(error.Mismatch, pull(arena.allocator(), &client, id, expect, sink, &reason));
    try std.testing.expectEqualStrings("ForeignLayout", reason.text());
    try std.testing.expectEqual(@as(u32, 1), seen.accepts);
    try std.testing.expectEqual(@as(u32, 0), seen.puts);
    try std.testing.expectEqual(@as(u32, 0), peer.pulls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), peer.closes.load(.acquire));
    try std.testing.expect(!client.poisoned);
    // the same client then pulls: accepted, the first PULL goes out (and the producer refuses it), CLOSE again
    seen.refuse = false;
    try std.testing.expectError(error.Refused, pull(arena.allocator(), &client, id, expect, sink, &reason));
    try std.testing.expectEqual(@as(u32, 2), seen.accepts);
    try std.testing.expectEqual(@as(u32, 1), peer.pulls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), peer.closes.load(.acquire));
    try std.testing.expect(!client.poisoned);
    // a manifest for another prompt is the decoder's own Mismatch: the sink never sees it, the export is CLOSEd
    const other = [_]u32{ 1, 2, 4 };
    try std.testing.expectError(error.Mismatch, pull(arena.allocator(), &client, id, .{ .model = "m", .tokens = &other }, sink, &reason));
    try std.testing.expectEqual(@as(u32, 2), seen.accepts);
    try std.testing.expectEqual(@as(u32, 1), peer.pulls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 3), peer.closes.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), seen.puts);
    try std.testing.expect(!client.poisoned);
}
