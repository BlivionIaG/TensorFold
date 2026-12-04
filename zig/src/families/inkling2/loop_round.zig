//! Inkling 2 Mini's forward over several streams' rows: row-wise kernels once, each slot's conv and attention alone.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const plan = @import("plan.zig");
const ops = @import("ops.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const loop_math = @import("loop_math_cuda.zig");
const engine = @import("loop_engine.zig");
const dspark = @import("dspark.zig");
const hi2 = @import("hi2.zig");

const Model = engine.Model;
const Kernels = engine.Kernels;
const prompt_rows = engine.prompt_rows;
const window_rows = engine.window_rows;
const max_slots = engine.max_slots;

/// One stream's rows in a shared forward: its slot, the position of its first row, its tokens.
pub const Chain = struct { slot: usize, p0: usize, tokens: []const u32 };

const max_tiles = 128;
/// External target taps name visit slots; the last tap is the final norm rather than a visit.
fn tapChannel(visit: plan.Visit) ?usize {
    const channel = std.mem.indexOfScalar(u32, &engine.tap_layers, visit.cache_slot) orelse return null;
    return if (channel < engine.tap_layers.len - 1) channel else null;
}

const RoundProf = struct {
    s: cuda.Stream,
    a: cuda.Event,
    b: cuda.Event,
    tot_a: cuda.Event,
    tot_b: cuda.Event,
    acc: [10]f64 = @splat(0),

    fn init(s: cuda.Stream) !RoundProf {
        var a = try cuda.Event.init(s.d, true);
        errdefer a.deinit();
        var b = try cuda.Event.init(s.d, true);
        errdefer b.deinit();
        var tot_a = try cuda.Event.init(s.d, true);
        errdefer tot_a.deinit();
        const tot_b = try cuda.Event.init(s.d, true);
        return .{ .s = s, .a = a, .b = b, .tot_a = tot_a, .tot_b = tot_b };
    }
    fn deinit(p: *RoundProf) void {
        p.tot_b.deinit();
        p.tot_a.deinit();
        p.b.deinit();
        p.a.deinit();
    }
    fn begin(p: *RoundProf) !void {
        try p.a.record(p.s);
    }
    fn end(p: *RoundProf, idx: usize) !void {
        try p.b.record(p.s);
        try p.b.synchronize();
        p.acc[idx] += @as(f64, try cuda.Event.elapsedMs(p.a, p.b));
    }
    fn finish(p: *RoundProf, rows: usize, heads: usize) !void {
        try p.tot_b.record(p.s);
        try p.tot_b.synchronize();
        const tot = try cuda.Event.elapsedMs(p.tot_a, p.tot_b);
        std.debug.print(
            "PROFILE rows={d} heads={d} tot={d:.2} mix={d:.2} qkv={d:.2} convkv={d:.2} aprep={d:.2} attend={d:.2} wo={d:.2} rtr={d:.2} moe={d:.2} mconv={d:.2} unemb={d:.2}\n",
            .{ rows, heads, tot, p.acc[0], p.acc[1], p.acc[2], p.acc[3], p.acc[4], p.acc[5], p.acc[6], p.acc[7], p.acc[8], p.acc[9] },
        );
    }
};

/// A stream's rows of the shared scratch.
pub const Part = struct { slot: usize, p0: usize, row0: usize, n: usize };

/// Streams in one attention call: rows <= split_rows, so each global layer takes its solo (split) kernel.
pub const Group = struct {
    first: usize,
    n: usize,
    row0: usize,
    rows: usize,
    last_pos: usize,
    n_tiles: [2]usize, // sliding, global
};

/// Streams in order, a new group where the rows would pass split_rows.
pub fn groupsOf(parts: []const Part, out: []Group) []Group {
    var g: usize = 0;
    for (parts, 0..) |p, i| {
        const last = p.p0 + p.n - 1;
        if (g > 0 and out[g - 1].rows + p.n <= attention.split_rows) {
            out[g - 1].n += 1;
            out[g - 1].rows += p.n;
            out[g - 1].last_pos = @max(out[g - 1].last_pos, last);
            continue;
        }
        out[g] = .{ .first = i, .n = 1, .row0 = p.row0, .rows = p.n, .last_pos = last, .n_tiles = undefined };
        g += 1;
    }
    return out[0..g];
}

/// Every chain's rows in one pass; logits of rows [head0, head0 + heads). Each stream's bits are its solo forward's.
pub const Frame = struct { parts: [max_slots]Part, groups: [max_slots]Group, streams: usize, n_groups: usize, rows: usize };

/// Validate and stage live host metadata before stream capture starts.
pub fn forward(m: *Model, k: *const Kernels, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool) !void {
    const f = try prepare(m, s, chains, head0, heads, record);
    try launches(m, k, s, &f, head0, heads, record);
}

/// Native decode/verification entry; prompt forwards retain their direct entry point.
pub fn captured(m: *Model, k: *const Kernels, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool) !void {
    const f = try prepare(m, s, chains, head0, heads, record);
    try runPrepared(m, k, s, &f, head0, heads, record);
}

pub fn runPrepared(m: *Model, k: *const Kernels, s: cuda.Stream, f: *const Frame, head0: usize, heads: usize, record: bool) !void {
    const graphs = @import("loop_graphs.zig");
    var body = Body{ .m = m, .k = k, .f = f, .head0 = head0, .heads = heads, .record = record };
    const is_sm72 = k.attn.use_decode_sm72;
    var key = graphs.keyOf(f.parts[0..f.streams], head0, heads, record, m.s.taps != 0, m.taps != 0);
    if (is_sm72) {
        if (f.streams == 1 and f.rows <= 8) {
            if (key) |*kv| kv.sm72_regime = graphs.sm72Regime(f.groups[0].last_pos, attention.sliding_chunk);
        } else {
            key = null;
        }
    }
    const fp = cuda.graph_cache.fingerprintOf(&.{ m.caches.ptr, m.s.ids, m.s.partial_a, m.s.taps, m.taps, @intFromPtr(k), @intFromPtr(m.w) });
    const supported = k.tfq3 == null and k.tfq5 == null and !k.xavier_profile and !k.xavier_eager;
    try m.graphs.run(m.gpa, m.d, s, if (supported) key else null, fp, is_sm72, .{ .ctx = &body, .run = Body.run });
}

const Body = struct {
    m: *Model,
    k: *const Kernels,
    f: *const Frame,
    head0: usize,
    heads: usize,
    record: bool,
    fn run(ctx: *anyopaque, s: cuda.Stream) anyerror!void {
        const b: *Body = @ptrCast(@alignCast(ctx));
        try launches(b.m, b.k, s, b.f, b.head0, b.heads, b.record);
    }
};

fn prepare(m: *Model, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool) !Frame {
    const c = m.w.c.text;
    if (chains.len == 0 or chains.len > max_slots) return error.BadLoopRows;
    for (chains) |ch| for (ch.tokens) |token| if (token >= c.vocab) return error.InvalidToken; // every stream, before any launch
    var parts: [max_slots]Part = undefined;
    var ids: [prompt_rows]i32 = undefined;
    var pos: [prompt_rows]i32 = undefined;
    var seg_of: [prompt_rows]i32 = undefined;
    var segs: [max_slots]attention.Seg = undefined;
    var tiles: [max_slots * 2 * max_tiles]attention.Tile = undefined;
    var rows: usize = 0;
    for (chains, 0..) |ch, i| {
        const n = ch.tokens.len;
        if (n == 0 or ch.slot >= m.n_slots or ch.p0 + n > m.context or (record and n > window_rows)) return error.BadLoopRows;
        for (chains[0..i]) |o| if (o.slot == ch.slot) return error.BadLoopRows;
        if (rows + n > prompt_rows or (chains.len > 1 and rows + n > engine.round_rows)) return error.BadLoopRows;
        for (ch.tokens, 0..) |token, j| {
            ids[rows + j] = @intCast(token);
            pos[rows + j] = @intCast(ch.p0 + j);
        }
        parts[i] = .{ .slot = ch.slot, .p0 = ch.p0, .row0 = rows, .n = n };
        rows += n;
    }
    // A slot's caches are `off` bf16 elements past slot 0's in Model.caches; a row's segment counts from its group.
    var group_buf: [max_slots]Group = undefined;
    const groups = groupsOf(parts[0..chains.len], &group_buf);
    for (groups, 0..) |*g, gi| {
        for (g.first..g.first + g.n) |i| {
            const p = parts[i];
            segs[i] = .{ .row0 = @intCast(p.row0 - g.row0), .n = @intCast(p.n), .p0 = @intCast(p.p0), .off = @intCast(p.slot * m.stride() / 2) };
            @memset(seg_of[p.row0..][0..p.n], @intCast(i - g.first));
        }
        for (0..2) |kind| {
            const layer = if (kind == 0) c.local else c.global;
            const at = (gi * 2 + kind) * max_tiles;
            g.n_tiles[kind] = try attention.tiles(segs[g.first..][0..g.n], layer.q / layer.kv, tiles[at..][0..max_tiles]);
        }
    }
    if (m.taps != 0) {
        m.feature_count = chains.len;
        for (parts[0..chains.len], 0..) |part, i| m.feature_parts[i] = .{ .slot = part.slot, .p0 = part.p0, .row0 = part.row0, .n = part.n };
    }
    if (!record and heads > window_rows * chains.len) return error.BadLoopRows;
    if (head0 + heads > rows) return error.BadLoopRows;
    try m.upload(s, m.s.ids, std.mem.sliceAsBytes(ids[0..rows]));
    try m.upload(s, m.s.pos, std.mem.sliceAsBytes(pos[0..rows]));
    try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(seg_of[0..rows]));
    try m.upload(s, m.s.segs, std.mem.sliceAsBytes(segs[0..chains.len]));
    try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles[0 .. groups.len * 2 * max_tiles]));
    for (parts[0..chains.len]) |p| m.recorded[p.slot] = record;
    return .{ .parts = parts, .groups = group_buf, .streams = chains.len, .n_groups = groups.len, .rows = rows };
}

/// Only device work over staged metadata; direct execution and graphs call this same function.
pub fn launches(m: *Model, k: *const Kernels, s: cuda.Stream, f: *const Frame, head0: usize, heads: usize, record: bool) !void {
    var prof_storage: ?RoundProf = if (k.xavier_profile) try RoundProf.init(s) else null;
    defer if (prof_storage) |*pr| pr.deinit();
    if (prof_storage) |*pr| try pr.tot_a.record(s);
    const prof_opt: *?RoundProf = &prof_storage;

    const c = m.w.c.text;
    const h: usize = c.hidden;
    const lp = c.loop.?;
    const rows = f.rows;
    const ps = f.parts[0..f.streams];
    const groups = f.groups[0..f.n_groups];
    const keep = m.slot;
    defer m.slot = keep;
    for (ps) |p| {
        m.slot = p.slot;
        if (record) try m.copy(s, m.slots[p.slot].backup.ptr, m.slotBase() + m.layout.at(0).conv_offset, m.layout.bytes - m.layout.at(0).conv_offset);
    }

    try ops.embed(&k.glue, s, m.s.ids, rows, m.w.embed, m.w.embed_norm, m.s.partial_a, h, c.eps);
    var partial = m.s.partial_a;
    var next = m.s.partial_b;
    var n_blocks: usize = 0;

    for (m.w.p.visits[0..m.w.p.n_visits], 0..) |visit, vi| {
        if (m.s.taps != 0) {
            const dk = if (k.draft) |*dk| dk else return error.DSparkKernelsMissing;
            for (dspark.taps[0 .. dspark.taps.len - 1], 0..) |tap, channel| {
                if (vi == tap) try @import("dspark_ops.zig").miniTap(dk, s, partial, m.s.taps, rows, channel, h);
            }
        }
        if (m.taps != 0) if (tapChannel(visit)) |channel| try m.captureTap(s, partial, rows, 0, channel);
        const layer = m.w.p.at(visit.layer);
        const lw = &m.w.layers[visit.layer];
        if (visit.pass >= 2 and visit.layer == lp.core_start) {
            try m.copy(s, partial, m.s.prelude, rows * h * 2);
            n_blocks = 1; // block zero is the embedding; later passes never inherit completed blocks
        }
        const messages = visit.hasMessages();
        if (prof_opt.*) |*pr| try pr.begin();
        if (messages) {
            const core_j = visit.layer - lp.core_start;
            try loop_math.messages(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm + 2 * core_j * h * 4, m.w.cross_kv + 2 * core_j * h * 4, m.s.messages, rows, 1, h, c.eps);
        }
        const nq: usize = if (layer.kind == .global) 3 else 1;
        const query = m.w.attn_queries[visit.layer];
        const blocks = m.s.blocks[0..n_blocks];
        const raw_stride = rows * h * 4;
        const norm_stride = rows * h * 2;
        if (messages) {
            // one sliding query: the roles' AR results are one, computed once into the space the mixes refill
            const once = nq == 1;
            try loop_math.ar(&k.loop, s, m.arBlocks(blocks, partial, query, if (once) m.s.normalized else m.s.raw, nq, true, rows));
            var gates: [3]loop_math.GateRole = undefined;
            var mixes: [3]ops.MixArgs = undefined;
            for (0..3) |role| {
                const ctl = lw.controllers[role];
                const state = m.s.raw + role * raw_stride;
                const zeta = m.s.zeta + role * rows * loop_math.rank * 2; // a zeta a role: the downs run at once
                gates[role] = .{ .state_f32 = if (once) m.s.normalized else state, .message_f32 = m.s.messages + role * raw_stride, .down_bf16 = ctl.down, .forget_bf16 = ctl.forget, .gain_bf16 = ctl.gain, .zeta_bf16 = zeta, .out_f32 = state };
                mixes[role] = m.mixArgs(&.{}, state, 0, @splat(lw.attn.norms[role]), m.s.normalized + role * norm_stride, 1, false, rows);
            }
            try loop_math.gateRoles(&k.loop, s, &gates, rows, loop_math.rank / 2, h, c.eps);
            try ops.mixRoles(&k.glue, s, &mixes);
        } else {
            try ops.mix(&k.glue, s, m.mixArgs(blocks, partial, query, lw.attn.norms, m.s.normalized, nq, true, rows));
        }
        if (prof_opt.*) |*pr| try pr.end(0);
        const u_q = m.s.normalized;
        const u_k = if (layer.kind == .global or messages) m.s.normalized + norm_stride else u_q;
        const u_v = if (layer.kind == .global or messages) m.s.normalized + 2 * norm_stride else u_q;
        const q_width: usize = @as(usize, layer.heads.q) * layer.heads.dim;
        const kv_width: usize = @as(usize, layer.heads.kv) * layer.heads.dim;
        const rel_width: usize = @as(usize, layer.heads.q) * c.d_rel;
        const taps: usize = @as(usize, layer.heads.kv) * config.conv_taps;
        if (prof_opt.*) |*pr| try pr.begin();
        if (k.useDenseHi2()) {
            const hk = &k.hi2.?;
            const same_qkv = (u_k == u_q and u_v == u_q);
            const contiguous_qkv = same_qkv or (u_k == u_q + norm_stride and u_v == u_q + 2 * norm_stride);
            const use_i4_qkv = rows <= 8 and k.xavier_mode == .int8 and h % 64 == 0 and h <= 4096 and rows * h <= 24576 and
                lw.dense_i4.wq != null and lw.dense_i4.wr != null and lw.dense_i4.gate != null and hk.dense_gemv_i4_g64_asym != null;
            if (use_i4_qkv) {
                const multi4_all = contiguous_qkv and hk.dense_gemv_i4_g64_asym_multi != null and lw.dense_i4.wk != null and lw.dense_i4.wv != null;
                if (multi4_all) {
                    const q_rows: usize = if (same_qkv) rows else 3 * rows;
                    const kv_row: [2]i32 = if (same_qkv) .{ 0, 0 } else .{ @intCast(rows), @intCast(2 * rows) };
                    try hi2.quantizeActivation(hk, s, k.xavier_mode, u_q, m.s.moe_scratch, q_rows, h);
                    try hi2.denseGemvI4AsymMultiPreQuantized(hk, s, m.s.moe_scratch, q_rows, rows, h, &.{
                        .{ .w_i4 = lw.dense_i4.wq.?, .out = m.s.q_raw, .n = q_width, .x_row = 0 },
                        .{ .w_i4 = lw.dense_i4.wr.?, .out = m.s.rel_raw, .n = rel_width, .x_row = 0 },
                        .{ .w_i4 = lw.dense_i4.gate.?, .out = m.s.gate, .n = q_width, .x_row = 0 },
                        .{ .w_i4 = lw.dense_i4.wk.?, .out = m.s.k_raw, .n = kv_width, .x_row = kv_row[0] },
                        .{ .w_i4 = lw.dense_i4.wv.?, .out = m.s.v_raw, .n = kv_width, .x_row = kv_row[1] },
                    });
                } else {
                    try hi2.quantizeActivation(hk, s, k.xavier_mode, u_q, m.s.moe_scratch, rows, h);
                    if (hk.dense_gemv_i4_g64_asym_multi != null) {
                        try hi2.denseGemvI4AsymMultiPreQuantized(hk, s, m.s.moe_scratch, rows, rows, h, &.{
                            .{ .w_i4 = lw.dense_i4.wq.?, .out = m.s.q_raw, .n = q_width, .x_row = 0 },
                            .{ .w_i4 = lw.dense_i4.wr.?, .out = m.s.rel_raw, .n = rel_width, .x_row = 0 },
                            .{ .w_i4 = lw.dense_i4.gate.?, .out = m.s.gate, .n = q_width, .x_row = 0 },
                        });
                    } else {
                        try hi2.denseGemvI4AsymPreQuantized(hk, s, lw.dense_i4.wq.?, m.s.q_raw, m.s.moe_scratch, rows, q_width, h, true, false);
                        try hi2.denseGemvI4AsymPreQuantized(hk, s, lw.dense_i4.wr.?, m.s.rel_raw, m.s.moe_scratch, rows, rel_width, h, true, false);
                        try hi2.denseGemvI4AsymPreQuantized(hk, s, lw.dense_i4.gate.?, m.s.gate, m.s.moe_scratch, rows, q_width, h, true, false);
                    }
                    if (same_qkv and lw.dense_i4.wk != null and lw.dense_i4.wv != null) {
                        try hi2.denseGemvI4AsymPreQuantized(hk, s, lw.dense_i4.wk.?, m.s.k_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                        try hi2.denseGemvI4AsymPreQuantized(hk, s, lw.dense_i4.wv.?, m.s.v_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                    } else if (lw.dense_i4.wk != null and lw.dense_i4.wv != null) {
                        try hi2.denseGemvI4Asym(hk, s, u_k, lw.dense_i4.wk.?, m.s.k_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                        try hi2.denseGemvI4Asym(hk, s, u_v, lw.dense_i4.wv.?, m.s.v_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                    } else {
                        try hi2.denseGemm(hk, s, k.xavier_mode, u_k, lw.attn.wk, lw.dense_i8.wk, m.s.k_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                        try hi2.denseGemm(hk, s, k.xavier_mode, u_v, lw.attn.wv, lw.dense_i8.wv, m.s.v_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                    }
                }
            } else {
                const multi_qrg = rows <= 8 and rows * h <= 24576 and k.xavier_mode == .int8 and h % 16 == 0 and hk.dense_gemv_i8_multi != null and
                    lw.dense_i8.wq != null and lw.dense_i8.wr != null and lw.dense_i8.gate != null;
                const multi_all = multi_qrg and contiguous_qkv and lw.dense_i8.wk != null and lw.dense_i8.wv != null;
                if (multi_all) {
                    const q_rows: usize = if (same_qkv) rows else 3 * rows;
                    const kv_row: [2]i32 = if (same_qkv) .{ 0, 0 } else .{ @intCast(rows), @intCast(2 * rows) };
                    try hi2.quantizeActivation(hk, s, k.xavier_mode, u_q, m.s.moe_scratch, q_rows, h);
                    try hi2.denseGemvMultiPreQuantized(hk, s, m.s.moe_scratch, q_rows, rows, h, &.{
                        .{ .w_i8 = lw.dense_i8.wq.?, .out = m.s.q_raw, .n = q_width, .x_row = 0 },
                        .{ .w_i8 = lw.dense_i8.wr.?, .out = m.s.rel_raw, .n = rel_width, .x_row = 0 },
                        .{ .w_i8 = lw.dense_i8.gate.?, .out = m.s.gate, .n = q_width, .x_row = 0 },
                        .{ .w_i8 = lw.dense_i8.wk.?, .out = m.s.k_raw, .n = kv_width, .x_row = kv_row[0] },
                        .{ .w_i8 = lw.dense_i8.wv.?, .out = m.s.v_raw, .n = kv_width, .x_row = kv_row[1] },
                    });
                } else {
                    try hi2.quantizeActivation(hk, s, k.xavier_mode, u_q, m.s.moe_scratch, rows, h);
                    if (multi_qrg) {
                        try hi2.denseGemvMultiPreQuantized(hk, s, m.s.moe_scratch, rows, rows, h, &.{
                            .{ .w_i8 = lw.dense_i8.wq.?, .out = m.s.q_raw, .n = q_width, .x_row = 0 },
                            .{ .w_i8 = lw.dense_i8.wr.?, .out = m.s.rel_raw, .n = rel_width, .x_row = 0 },
                            .{ .w_i8 = lw.dense_i8.gate.?, .out = m.s.gate, .n = q_width, .x_row = 0 },
                        });
                    } else {
                        try hi2.denseGemmPreQuantized(hk, s, k.xavier_mode, u_q, lw.attn.wq, lw.dense_i8.wq, m.s.q_raw, m.s.moe_scratch, rows, q_width, h, true, false);
                        try hi2.denseGemmPreQuantized(hk, s, k.xavier_mode, u_q, lw.attn.wr, lw.dense_i8.wr, m.s.rel_raw, m.s.moe_scratch, rows, rel_width, h, true, false);
                        try hi2.denseGemmPreQuantized(hk, s, k.xavier_mode, u_q, lw.attn.gate, lw.dense_i8.gate, m.s.gate, m.s.moe_scratch, rows, q_width, h, true, false);
                    }
                    if (same_qkv) {
                        try hi2.denseGemmPreQuantized(hk, s, k.xavier_mode, u_k, lw.attn.wk, lw.dense_i8.wk, m.s.k_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                        try hi2.denseGemmPreQuantized(hk, s, k.xavier_mode, u_v, lw.attn.wv, lw.dense_i8.wv, m.s.v_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                    } else {
                        try hi2.denseGemm(hk, s, k.xavier_mode, u_k, lw.attn.wk, lw.dense_i8.wk, m.s.k_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                        try hi2.denseGemm(hk, s, k.xavier_mode, u_v, lw.attn.wv, lw.dense_i8.wv, m.s.v_raw, m.s.moe_scratch, rows, kv_width, h, true, false);
                    }
                }
            }
        } else {
            try loop_math.projectQkv(&k.loop, s, u_q, u_k, u_v, lw.attn.wq, lw.attn.wk, lw.attn.wv, m.s.q_raw, m.s.k_raw, m.s.v_raw, rows, h, q_width, kv_width);
            try ops.rowdot(&k.glue, s, u_q, lw.attn.wr, m.s.rel_raw, rows, rel_width, h, true, false);
            try ops.rowdot(&k.glue, s, u_q, lw.attn.gate, m.s.gate, rows, q_width, h, true, false);
        }
        try ops.rowdot(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, false);

        const geometry = m.layerGeometry(visit.layer);
        const dynamic = layer.kind == .global;
        if (dynamic) for (0..2) |kind| {
            const dyn_out = if (kind == 0) m.s.k_dynamic else m.s.v_dynamic;
            try ops.rowdot(&k.glue, s, if (kind == 0) u_k else u_v, if (kind == 0) lw.attn.k_dynamic else lw.attn.v_dynamic, dyn_out, rows, taps, h, false, false);
            try loop_math.roundBf16(&k.loop, s, dyn_out, dyn_out, rows * taps);
        };
        if (prof_opt.*) |*pr| try pr.end(1);
        const kind_i: usize = @intFromBool(dynamic);
        const stride = attention.slotsFor(geometry, m.context);
        const part_capacity = prompt_rows * layer.heads.q * stride;
        const prep: attention.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = @floatFromInt(c.log_floor), .alpha = c.log_alpha, .eps = c.eps };
        if (prof_opt.*) |*pr| try pr.begin();
        for (0..2) |kind| try convAll(m, k, s, ps, record, visit.cache_slot, kind, .{
            .x = if (kind == 0) m.s.k_raw else m.s.v_raw,
            .state = 0,
            .w = if (kind == 0) lw.attn.k_conv else lw.attn.v_conv,
            .dyn = if (dynamic) (if (kind == 0) m.s.k_dynamic else m.s.v_dynamic) else 0,
            .out = if (kind == 0) m.s.k_conv else m.s.v_conv,
            .x_bf16 = 1,
            .heads = @intCast(layer.heads.kv),
            .c = @intCast(kv_width),
            .rows = 0,
            .mode = 0,
        }, .{ .x = kv_width * 2, .dyn = taps * 4, .out = kv_width * 2 });
        if (prof_opt.*) |*pr| try pr.end(2);
        m.slot = 0; // every group's caches count from slot 0's (Seg.off)
        const cache = m.cacheOf(visit.cache_slot);
        for (groups, 0..) |g, gi| {
            const r0 = g.row0;
            const r: attention.Rows = .{
                .rows = @intCast(g.rows),
                .heads = layer.heads.q,
                .kv_heads = layer.heads.kv,
                .pos = m.s.pos + r0 * 4,
                .seg_of = m.s.seg_of + r0 * 4,
                .segs = m.s.segs + g.first * @sizeOf(attention.Seg),
                .tiles = m.s.tiles + (gi * 2 + kind_i) * max_tiles * @sizeOf(attention.Tile),
                .n_tiles = @intCast(g.n_tiles[kind_i]),
                .last_pos = @intCast(g.last_pos),
                .streams = @intCast(g.n),
            };
            const q_prepared = m.s.q_prepared + r0 * q_width * 2;
            const rel_prepared = m.s.rel_prepared + r0 * rel_width * 2;
            if (prof_opt.*) |*pr| try pr.begin();
            try attention.prep(&k.attn, s, r, geometry, prep, .{ m.s.q_raw + r0 * q_width * 2, m.s.k_conv + r0 * kv_width * 2, m.s.v_conv + r0 * kv_width * 2, m.s.rel_raw + r0 * rel_width * 2 }, .{ lw.attn.q_scale, lw.attn.rel_scale }, q_prepared, rel_prepared, cache);
            try attention.relTable(&k.attn, s, r, rel_prepared, lw.attn.rel_proj, m.s.rel_table);
            if (prof_opt.*) |*pr| try pr.end(3);
            if (prof_opt.*) |*pr| try pr.begin();
            try attention.attend(&k.attn, s, r, geometry, stride, part_capacity, q_prepared, cache, m.s.rel_table, m.s.part_o, m.s.part_ml, m.s.sink + r0 * layer.heads.q * 2, m.s.gate + r0 * q_width * 2, m.s.attn_heads + r0 * q_width * 2);
            if (prof_opt.*) |*pr| try pr.end(4);
        }
        if (prof_opt.*) |*pr| try pr.begin();
        if (k.useDenseHi2()) {
            const hk = &k.hi2.?;
            if (rows <= 8 and k.xavier_mode == .int8 and lw.dense_i4.wo != null and q_width % 64 == 0 and q_width <= 4096 and rows * q_width <= 24576 and hk.dense_gemv_i4_g64_asym != null) {
                try hi2.denseGemvI4Asym(hk, s, m.s.attn_heads, lw.dense_i4.wo.?, m.s.attn_out, m.s.moe_scratch, rows, h, q_width, true, false);
            } else {
                try hi2.denseGemm(hk, s, k.xavier_mode, m.s.attn_heads, lw.attn.wo, lw.dense_i8.wo, m.s.attn_out, m.s.moe_scratch, rows, h, q_width, true, false);
            }
        } else {
            try ops.rowdot(&k.glue, s, m.s.attn_heads, lw.attn.wo, m.s.attn_out, rows, h, q_width, true, false);
        }

        if (layer.boundary) {
            try m.copy(s, m.s.blocks[n_blocks], partial, rows * h * 2);
            n_blocks += 1;
        }
        try convAll(m, k, s, ps, record, visit.cache_slot, 2, .{
            .x = m.s.attn_out,
            .state = 0,
            .w = lw.attn_conv,
            .base = if (layer.boundary) 0 else partial,
            .resid = m.s.t,
            .x_bf16 = 1,
            .c = @intCast(h),
            .rows = 0,
            .mode = 1,
        }, .{ .x = h * 2, .base = h * 2, .resid = h * 4 });
        if (prof_opt.*) |*pr| try pr.end(5);

        const mlp_query = m.w.mlp_queries[visit.layer];
        const mlp_blocks = m.s.blocks[0..n_blocks];
        if (prof_opt.*) |*pr| try pr.begin();
        if (messages) {
            try loop_math.ar(&k.loop, s, m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows));
            const ctl = lw.controllers[3];
            try loop_math.gateWithScratch(&k.loop, s, m.s.raw, m.s.messages + 3 * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.raw, m.s.moe_scratch, rows, h, c.eps);
            try ops.mix(&k.glue, s, m.mixArgs(&.{}, m.s.raw, 0, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows));
        } else {
            try ops.mix(&k.glue, s, m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows));
        }
        if (k.useDenseHi2()) {
            const hk = &k.hi2.?;
            if (rows <= 8 and h <= 2560 and h % 8 == 0 and hk.router_bf16 != null) {
                try hi2.routerBf16(hk, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, false, true);
            } else {
                try hi2.denseGemm(hk, s, .fp16, m.s.normalized, lw.router, null, m.s.route_scores, m.s.moe_scratch, rows, c.experts, h, false, true);
            }
        } else {
            try ops.rowdot(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, false, true);
        }
        try ops.topk(&k.glue, s, m.s.route_scores, lw.router_bias, m.s.route_pick, m.s.route_weights, rows, c.experts, c.topk, c.route_scale);
        if (prof_opt.*) |*pr| try pr.end(6);
        if (prof_opt.*) |*pr| try pr.begin();
        var fused_combine_conv = false;
        if (lw.tfq5_experts) |tl| {
            const tk = if (k.tfq5) |*t| t else return error.Tfq5NotLoaded;
            const b = modelopt.layout(m.s.moe_scratch, rows, c.topk, h, c.expert_inter);
            try tk.moeSoftcap(s, tl, m.s.normalized, h, m.s.route_pick, c.topk, b.down, c.topk, rows, c.topk, c.gate_cap, c.up_cap, false, false);
            try modelopt.combine(&k.moe, s, m.s.route_pick, m.s.route_weights, b.down, m.s.moe_out, rows, h, c.topk, c.experts);
        } else if (lw.hi2_experts) |hl| {
            const hk = if (k.hi2) |*x| x else return error.Hi2NotLoaded;
            if (ps.len == 1 and ps[0].row0 == 0 and ps[0].n == rows and rows <= 32 and hk.moe_combine_conv != null) {
                fused_combine_conv = true;
                m.slot = ps[0].slot;
                try hi2.runMoeWithCombineConv(hk, s, hl, k.xavier_mode, m.s.normalized, m.s.route_pick, m.s.route_weights, next, m.s.moe_scratch, rows, h, c.expert_inter, c.topk, c.experts, c.gate_cap, c.up_cap, .{
                    .state = m.convOf(visit.cache_slot, 3),
                    .conv_w = lw.mlp_conv,
                    .resid = m.s.t,
                    .hist = if (record) m.histOf(visit.cache_slot, 3) else 0,
                });
            } else {
                try hi2.runMoe(hk, s, hl, k.xavier_mode, m.s.normalized, m.s.route_pick, m.s.route_weights, m.s.moe_out, m.s.moe_scratch, rows, h, c.expert_inter, c.topk, c.experts, c.gate_cap, c.up_cap);
            }
        } else if (lw.tfq3_experts) |tl| {
            const tk = if (k.tfq3) |*t| t else return error.Tfq3NotLoaded;
            const b = modelopt.layout(m.s.moe_scratch, rows, c.topk, h, c.expert_inter);
            try tk.moeSoftcap(s, tl, m.s.normalized, h, m.s.route_pick, c.topk, b.down, c.topk, rows, c.topk, c.gate_cap, c.up_cap, false);
            try modelopt.combine(&k.moe, s, m.s.route_pick, m.s.route_weights, b.down, m.s.moe_out, rows, h, c.topk, c.experts);
        } else {
            try modelopt.run(&k.moe, s, lw.experts, .{ .gate = c.gate_cap, .up = c.up_cap }, m.s.normalized, h, m.s.route_pick, m.s.route_weights, rows, c.topk, m.s.moe_out, m.s.moe_scratch);
        }
        if (prof_opt.*) |*pr| try pr.end(7);
        if (prof_opt.*) |*pr| try pr.begin();
        if (!fused_combine_conv) {
            try convAll(m, k, s, ps, record, visit.cache_slot, 3, .{
                .x = m.s.moe_out,
                .state = 0,
                .w = lw.mlp_conv,
                .resid = m.s.t,
                .out = next,
                .x_bf16 = 1,
                .c = @intCast(h),
                .rows = 0,
                .mode = 2,
            }, .{ .x = h * 2, .resid = h * 4, .out = h * 2 });
        }
        std.mem.swap(u64, &partial, &next);

        if (visit.layer + 1 == lp.core_start) try m.copy(s, m.s.prelude, partial, rows * h * 2);
        if (visit.pass > 0 and visit.pass < lp.passes and visit.layer + 1 == lp.core_end) {
            try m.copy(s, m.s.bank0, m.s.blocks[n_blocks - 1], rows * h * 2);
            try m.copy(s, m.s.bank1, partial, rows * h * 2);
        }
        if (prof_opt.*) |*pr| try pr.end(8);
    }

    if (heads == 0 and m.s.taps == 0 and m.taps == 0) {
        if (prof_opt.*) |*pr| try pr.finish(rows, heads);
        return;
    }
    if (prof_opt.*) |*pr| try pr.begin();
    try ops.mix(&k.glue, s, m.mixArgs(m.s.blocks[0..n_blocks], partial, m.w.output_query, .{ m.w.norm, m.w.norm, m.w.norm }, m.s.hidden, 1, true, rows));
    if (m.s.taps != 0) {
        const dk = if (k.draft) |*dk| dk else return error.DSparkKernelsMissing;
        try @import("dspark_ops.zig").miniTap(dk, s, m.s.hidden, m.s.taps, rows, dspark.taps.len - 1, h);
    }
    if (m.taps != 0) try m.captureTap(s, m.s.hidden, rows, 0, engine.tap_layers.len - 1);
    if (heads == 0) {
        if (prof_opt.*) |*pr| {
            try pr.end(9);
            try pr.finish(rows, heads);
        }
        return;
    }
    var fused_cap = false;
    if (k.useDenseHi2()) {
        const hk = &k.hi2.?;
        if (heads <= 8 and k.xavier_mode == .int8 and m.w.unembed_i4 != null and h % 64 == 0 and h <= 4096 and heads * h <= 24576 and hk.dense_gemv_i4_g64_asym != null) {
            if (c.logit_cap > 0 and hk.dense_gemv_i4_g64_asym_cap != null) {
                fused_cap = true;
                try hi2.denseGemvI4AsymCap(hk, s, m.s.hidden + head0 * h * 2, m.w.unembed_i4.?, m.s.logits, m.s.moe_scratch, heads, c.unpadded_vocab, h, c.logit_cap);
            } else {
                try hi2.denseGemvI4Asym(hk, s, m.s.hidden + head0 * h * 2, m.w.unembed_i4.?, m.s.logits, m.s.moe_scratch, heads, c.unpadded_vocab, h, false, false);
            }
        } else if (heads <= 8 and k.xavier_mode == .int8 and m.w.unembed_i8 != null and c.logit_cap > 0 and hk.dense_gemv_i8_cap != null) {
            fused_cap = true;
            try hi2.denseGemvI8Cap(hk, s, m.s.hidden + head0 * h * 2, m.w.unembed_i8.?, m.s.logits, m.s.moe_scratch, heads, c.unpadded_vocab, h, c.logit_cap);
        } else {
            try hi2.denseGemm(hk, s, k.xavier_mode, m.s.hidden + head0 * h * 2, m.w.unembed, m.w.unembed_i8, m.s.logits, m.s.moe_scratch, heads, c.unpadded_vocab, h, false, false);
        }
    } else {
        try ops.rowdot(&k.glue, s, m.s.hidden + head0 * h * 2, m.w.unembed, m.s.logits, heads, c.unpadded_vocab, h, false, false);
    }
    if (!fused_cap) {
        try loop_math.roundBf16(&k.loop, s, m.s.logits, m.s.logits, heads * c.unpadded_vocab);
        try ops.softcap(&k.glue, s, m.s.logits, heads * c.unpadded_vocab, c.logit_cap);
    }
    if (prof_opt.*) |*pr| {
        try pr.end(9);
        try pr.finish(rows, heads);
    }
}

/// Bytes a row of each of a conv's row arrays (0: the field is unused or null).
const RowBytes = struct { x: usize = 0, dyn: usize = 0, base: usize = 0, resid: usize = 0, out: usize = 0 };

/// A conv site, one launch a stream's rows on its slot; with `record` its history too.
fn convAll(m: *Model, k: *const Kernels, s: cuda.Stream, ps: []const Part, record: bool, visit: u32, site: usize, a: ops.ConvArgs, rb: RowBytes) !void {
    for (ps) |p| {
        var one = a;
        m.slot = p.slot;
        const at = struct {
            fn f(ptr: u64, bytes: usize, row0: usize) u64 {
                return if (ptr == 0) 0 else ptr + row0 * bytes;
            }
        }.f;
        one.x = at(a.x, rb.x, p.row0);
        one.dyn = at(a.dyn, rb.dyn, p.row0);
        one.base = at(a.base, rb.base, p.row0);
        one.resid = at(a.resid, rb.resid, p.row0);
        one.out = at(a.out, rb.out, p.row0);
        one.state = m.convOf(visit, site);
        one.hist = if (record) m.histOf(visit, site) else 0;
        one.rows = @intCast(p.n);
        try ops.conv(&k.glue, s, one, 1);
    }
}

test "groupsOf: streams join while their rows fit split_rows, a wider stream alone" {
    const t = std.testing;
    var buf: [max_slots]Group = undefined;
    const ps = [_]Part{
        .{ .slot = 3, .p0 = 10, .row0 = 0, .n = 1 },  .{ .slot = 0, .p0 = 99, .row0 = 1, .n = 16 },
        .{ .slot = 1, .p0 = 5, .row0 = 17, .n = 47 }, .{ .slot = 2, .p0 = 7, .row0 = 64, .n = 1 },
        .{ .slot = 4, .p0 = 0, .row0 = 65, .n = 65 },
    };
    const g = groupsOf(&ps, &buf);
    try t.expectEqual(@as(usize, 3), g.len);
    try t.expectEqual(Group{ .first = 0, .n = 3, .row0 = 0, .rows = 64, .last_pos = 114, .n_tiles = g[0].n_tiles }, g[0]);
    try t.expectEqual(Group{ .first = 3, .n = 1, .row0 = 64, .rows = 1, .last_pos = 7, .n_tiles = g[1].n_tiles }, g[1]);
    try t.expectEqual(Group{ .first = 4, .n = 1, .row0 = 65, .rows = 65, .last_pos = 64, .n_tiles = g[2].n_tiles }, g[2]);
}

test "DFlash2 target taps follow visit slots through repeated core layers" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var precisions: [24]plan.Precision = @splat(.nvfp4);
    const p = try plan.build(&c.text, &precisions);
    for (p.visits[0..p.n_visits]) |visit| {
        const expected: ?usize = switch (visit.cache_slot) {
            5 => 0,
            23 => 1,
            41 => 2,
            else => null,
        };
        try std.testing.expectEqual(expected, tapChannel(visit));
    }
}
