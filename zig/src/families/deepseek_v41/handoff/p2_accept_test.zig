//! The landing's decoder sink checks the MANIFEST before any PULL: a foreign export is Mismatch, CLOSEd, never landed.
const std = @import("std");
const fabric = @import("fabric");
const plan = @import("plan.zig");
const metal = @import("metal.zig");
const ex = @import("export.zig");
const xr = @import("export_release.zig");
const landing = @import("landing.zig");
const nr = @import("native_roundtrip_test.zig");
const wp = @import("wire_peer.zig");

const manifest = fabric.manifest;
const model = "dsv41-test";
/// past the 128- and 256-position block boundaries
const upto: u64 = 257;

const Sealed = struct { from: metal.Release, parts: []ex.Part, tokens: []u32 };

/// An owned slot sealed at `at`, exported as its metal_native parts after its tokens.
fn sealed(arena: std.mem.Allocator, rng: std.Random, at: u64) !Sealed {
    const from = try nr.source(arena, rng, .owned, at);
    const parts = try xr.build(arena, nr.shapeOf(at), .{ .slot = from, .end = at, .done = at });
    return .{ .from = from, .parts = parts, .tokens = try nr.tokens(arena, at) };
}

/// `m` over `s` pulled into a poisoned slot by its decoderSink(): Mismatch (LayoutMismatch), no DATA, CLOSE, poison.
fn refused(arena: std.mem.Allocator, rng: std.Random, s: Sealed, m: manifest.Manifest) !void {
    const p = try wp.pack(arena, m, s.parts, try wp.interleaved(arena, s.parts, rng));
    const t = try nr.Target.init(arena, .owned, upto);
    var l: landing.Landing = undefined;
    try l.initNative(arena, nr.shapeOf(upto), t.rel);
    defer l.deinit();
    const got = try wp.pull(std.testing.allocator, arena, &p, .{ .model = model, .tokens = s.tokens, .protocol = 2 }, l.decoderSink());
    try std.testing.expectError(error.Mismatch, got.got);
    try std.testing.expectEqualStrings("LayoutMismatch", got.reason.text());
    try std.testing.expectEqual(@as(u32, 0), got.sent);
    try std.testing.expectEqual(@as(u32, 1), got.closes);
    try std.testing.expectError(error.Incomplete, l.complete());
    try std.testing.expect(std.mem.allEqual(u8, t.mem, nr.poison));
}

test "decoder.pull into Landing.decoderSink(): a metal_native export lands whole with no accept call of its own" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(257);
    const rng = prng.random();
    const s = try sealed(arena, rng, upto);
    const m = try wp.manifestOf(arena, model, s.tokens, s.parts, plan.native_layout);
    const p = try wp.pack(arena, m, s.parts, try wp.interleaved(arena, s.parts, rng));
    const t = try nr.Target.init(arena, .owned, upto);
    var l: landing.Landing = undefined;
    try l.initNative(arena, nr.shapeOf(upto), t.rel);
    defer l.deinit();
    const got = try wp.pull(std.testing.allocator, arena, &p, .{ .model = model, .tokens = s.tokens, .protocol = 2 }, l.decoderSink());
    const pulled = try got.got;
    try std.testing.expectEqual(@as(u64, s.parts.len), pulled.frames);
    try std.testing.expectEqual(@as(u32, @intCast(s.parts.len)), got.sent);
    try std.testing.expectEqual(@as(u32, 1), got.closes);
    try std.testing.expectEqual(upto, (try l.complete()).upto);
    try std.testing.expectEqual(@as(usize, 0), nr.slotDiff(s.from, t.rel));
    try std.testing.expectEqual(@as(usize, 0), t.outsidePoisoned());
    std.debug.print("accept_fn: upto {d}: {d} DATA frames pulled through the landing's own MANIFEST check, 0 bytes differ\n", .{ upto, got.sent });
}

test "decoder.pull into Landing.decoderSink(): another layout tag, part shape or upto is Mismatch before any PULL" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(99);
    const rng = prng.random();
    const s = try sealed(arena, rng, upto);
    // the neutral parts' empty tag, then another engine layout's tag
    try refused(arena, rng, s, try wp.manifestOf(arena, model, s.tokens, s.parts, ""));
    try refused(arena, rng, s, try wp.manifestOf(arena, model, s.tokens, s.parts, "dsv41-metal-slot/99"));
    // a 128-slot window announced for layer 0 (the frames themselves unchanged)
    var m = try wp.manifestOf(arena, model, s.tokens, s.parts, plan.native_layout);
    const layers = try arena.dupe(manifest.Layer, m.layers);
    const window = try arena.dupe(manifest.Part, layers[0].parts);
    window[0].shape = &.{ 128, 512 };
    layers[0].parts = window;
    m.layers = layers;
    try refused(arena, rng, s, m);
    // an export sealed at 256 (its own prompt, so the decoder's prompt check passes) for a slot expecting 257
    const early = try sealed(arena, rng, upto - 1);
    try refused(arena, rng, early, try wp.manifestOf(arena, model, early.tokens, early.parts, plan.native_layout));
    std.debug.print("accept_fn: \"\", dsv41-metal-slot/99, a 128-slot window, upto 256 for 257: Mismatch, 0 DATA, CLOSE, slot poison\n", .{});
}
