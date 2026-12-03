//! A protocol 2 producer for tests, not a server: an export's MKVH messages answered over a fake MCDMA link.
const std = @import("std");
const fabric = @import("fabric");
const p2 = @import("p2.zig");
const ex = @import("export.zig");

const wire = fabric.wire;
const manifest = fabric.manifest;
const decoder = fabric.decoder;
const mailbox = fabric.mailbox;

pub const id: [16]u8 = .{ 0xd5, 0x41, 0x0c, 0xa1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
/// each mailbox half: the manifest and the largest part (geometry.max_page_bytes) fit
pub const half = 4 << 20;

/// An export as its producer answers: the MANIFEST message, then one DATA message a frame, by frame number.
pub const Packed = struct { manifest_msg: []u8, data: [][]u8 };

pub fn message(arena: std.mem.Allocator, h: wire.Header, payload: []const u8) ![]u8 {
    const out = try arena.alloc(u8, wire.header_bytes + payload.len);
    out[0..wire.header_bytes].* = wire.pack(h);
    @memcpy(out[wire.header_bytes..], payload);
    return out;
}

/// The protocol 2 manifest of `parts` after `tokens`, naming their byte `layout` (plan.native_layout or "").
pub fn manifestOf(arena: std.mem.Allocator, model: []const u8, tokens: []const u32, parts: []const ex.Part, layout: []const u8) !manifest.Manifest {
    const ls = try p2.layers(arena, parts);
    return .{ .protocol = wire.recurrent_version, .handoff = id, .model = model, .prompt_tokens = tokens.len, .first_token = 0, .token_sha256 = wire.tokenSha256(tokens), .block_size = 1, .tp_rank = 0, .tp_size = 1, .layers = ls, .frames = parts.len, .layout = layout };
}

/// `m`, then `parts` in CRC-32 checked frames whatever `m` says: frame f is part order[f], row_start its place.
pub fn pack(arena: std.mem.Allocator, m: manifest.Manifest, parts: []const ex.Part, order: []const usize) !Packed {
    var json: std.Io.Writer.Allocating = .init(arena);
    try manifest.write(m, &json.writer);
    const Where = struct { layer: u32, at: u64 };
    const where = try arena.alloc(Where, parts.len);
    var k: usize = 0;
    for (try p2.layers(arena, parts)) |l| for (0..l.parts.len) |i| {
        where[k] = .{ .layer = l.index, .at = i };
        k += 1;
    };
    std.debug.assert(k == parts.len);
    const n: u32 = @intCast(parts.len);
    const data = try arena.alloc([]u8, parts.len);
    for (data, order, 0..) |*d, p, f| {
        const b = parts[p].bytes;
        d.* = try message(arena, .{ .version = wire.recurrent_version, .kind = .data, .handoff = id, .frame = @intCast(f), .frames = n, .layer = where[p].layer, .flags = wire.checked, .row_start = where[p].at, .rows = 1, .nbytes = b.len, .crc = wire.crc32(b) }, b);
    }
    const head: wire.Header = .{ .version = wire.recurrent_version, .kind = .manifest, .handoff = id, .frames = n, .nbytes = json.written().len };
    return .{ .manifest_msg = try message(arena, head, json.written()), .data = data };
}

/// A PULL order a producer may number: each layer's parts in order (the decoder needs it), the layers interleaved.
pub fn interleaved(arena: std.mem.Allocator, parts: []const ex.Part, rng: std.Random) ![]usize {
    var next: std.ArrayList(usize) = .empty;
    var ends: std.ArrayList(usize) = .empty;
    for (parts, 0..) |p, i| if (i == 0 or p.spec.layer != parts[i - 1].spec.layer) {
        if (i > 0) try ends.append(arena, i);
        try next.append(arena, i);
    };
    try ends.append(arena, parts.len);
    const out = try arena.alloc(usize, parts.len);
    for (out) |*o| {
        var r = rng.uintLessThan(usize, next.items.len);
        while (next.items[r] == ends.items[r]) r = (r + 1) % next.items.len;
        o.* = next.items[r];
        next.items[r] += 1;
    }
    return out;
}

/// The producer's end of the link: OPEN gets the MANIFEST, PULL f frame f, CLOSE an ACK; DATA and CLOSE counted.
const Peer = struct {
    service: mailbox.Service,
    p: *const Packed,
    stop: std.atomic.Value(bool) = .init(false),
    sent: std.atomic.Value(u32) = .init(0),
    closes: std.atomic.Value(u32) = .init(0),

    fn run(peer: *Peer) void {
        const ack = wire.pack(.{ .version = wire.recurrent_version, .kind = .ack, .handoff = id });
        while (!peer.stop.load(.acquire)) {
            const req = (peer.service.next(std.time.ns_per_ms) catch return) orelse continue;
            const h = switch (wire.unpackUpTo(req.payload, wire.recurrent_version)) {
                .ok => |h| h,
                .bad => return,
            };
            const reply: []const u8 = switch (h.kind) {
                .open => peer.p.manifest_msg,
                .pull => if (h.frame < peer.p.data.len) peer.p.data[h.frame] else return,
                .close => &ack,
                else => return,
            };
            if (h.kind == .pull) _ = peer.sent.fetchAdd(1, .release);
            if (h.kind == .close) _ = peer.closes.fetchAdd(1, .release);
            @memcpy(peer.service.replyArea()[0..reply.len], reply);
            peer.service.publish(req.seq, reply.len) catch return;
        }
    }
};

/// What a pull got and why it was refused, and what the producer saw: DATA frames sent, CLOSEs answered.
pub const Pull = struct { got: decoder.Error!decoder.Pulled, reason: decoder.Reason, sent: u32, closes: u32 };

/// `p` pulled by fabric.decoder over a fake MCDMA link into `sink` (its accept_fn first, when it has one).
pub fn pull(gpa: std.mem.Allocator, arena: std.mem.Allocator, p: *const Packed, expect: decoder.Expect, sink: decoder.Sink) !Pull {
    var link = try fabric.link_fake.Link.init(gpa, half, half, true, .immediate);
    defer link.deinit();
    link.up();
    const near = link.box(0);
    const far = link.box(1);
    var peer: Peer = .{ .service = mailbox.Service.init(&far, fabric.words.native), .p = p };
    var stop: std.atomic.Value(bool) = .init(false);
    const daemons = try std.Thread.spawn(.{}, fabric.link_fake.Link.run, .{ &link, &stop });
    const service = try std.Thread.spawn(.{}, Peer.run, .{&peer});
    defer {
        stop.store(true, .release);
        peer.stop.store(true, .release);
        daemons.join();
        service.join();
    }
    var client = try mailbox.Client.init(&near, fabric.words.native, 5 * std.time.ns_per_s);
    var reason: decoder.Reason = .{};
    const got = decoder.pull(arena, &client, id, expect, sink, &reason);
    if (client.poisoned) return error.Poisoned;
    return .{ .got = got, .reason = reason, .sent = peer.sent.load(.acquire), .closes = peer.closes.load(.acquire) };
}
