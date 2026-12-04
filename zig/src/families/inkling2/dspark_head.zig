//! Inkling 2 Mini's shared DSpark pass: one projection and one batched kernel launch per layer across active streams.
const std = @import("std");
const cuda = @import("cuda");
const dspark = @import("dspark.zig");
const dsp = @import("dspark_ops.zig");
const ops = @import("ops.zig");
const hi2 = @import("hi2.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const H = dspark.hidden;
const Q = dspark.query;
const KV = dspark.kv;
const I = dspark.inter;
const R = dspark.rank;
const T = dspark.rows;
const max_streams = 16;

pub const Head = struct {
    gpa: std.mem.Allocator,
    w: *const dspark.Weights,
    k: *const dsp.Kernels,
    t: dspark.Target,
    glue: *const ops.Kernels,
    d: *const cuda.Driver,
    cap: usize,
    streams_cap: usize,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    fused: u64 = 0,
    ctx_kv: u64 = 0,
    resid: u64 = 0,
    x: u64 = 0,
    qkv: u64 = 0,
    q: u64 = 0,
    po: u64 = 0,
    pml: u64 = 0,
    att: u64 = 0,
    y: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    context: u64 = 0,
    state: u64 = 0,
    latent: u64 = 0,
    hidden: u64 = 0,
    logits: u64 = 0,
    base: u64 = 0,
    partials: u64 = 0,
    probs: u64 = 0,
    picks: u64 = 0,
    walk: u64 = 0,
    table: u64 = 0,
    at: u64 = 0,
    part: u64 = 0,

    fn alloc(h: *Head, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(h.d, @max(len, 256));
        errdefer b.free();
        try h.buffers.append(h.gpa, b);
        return b.ptr;
    }

    /// `context`: the target's configured context; `cap` reserves `T` transient draft rows past it.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const dspark.Weights, k: *const dsp.Kernels, glue: *const ops.Kernels, t: dspark.Target, context: usize) !Head {
        return initFor(gpa, d, w, k, glue, t, context, max_streams);
    }

    pub fn initFor(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const dspark.Weights, k: *const dsp.Kernels, glue: *const ops.Kernels, t: dspark.Target, context: usize, streams: usize) !Head {
        if (streams == 0 or streams > max_streams) return error.DSparkHoldGeometry;
        const cap = std.math.add(usize, context, T) catch return error.DSparkHoldGeometry;
        var h: Head = .{ .gpa = gpa, .w = w, .k = k, .glue = glue, .t = t, .d = d, .cap = cap, .streams_cap = streams };
        errdefer h.deinit(gpa);
        const batch = streams * T;
        const maxc = cap / dsp.chunk + 2;
        var partial: usize = 0;
        if (t.lane) |lane| {
            partial = lane.partBytes(streams, t.unembed);
            for (w.proj) |p| for ([_]cuda.qmmf.Weight{ p.qkv, p.ctx_kv, p.o, p.gu, p.down }) |weight| {
                partial = @max(partial, lane.partBytes(batch, weight));
            };
        } else {
            const max_gemm_rows = @max(dspark.absorb_rows, batch);
            partial = std.mem.alignForward(usize, max_gemm_rows * I, 256) + std.mem.alignForward(usize, max_gemm_rows * 4, 256);
        }
        h.fused = try h.alloc(4 * dspark.absorb_rows * H * 2);
        h.ctx_kv = try h.alloc(dspark.absorb_rows * 2 * KV * 2);
        h.resid = try h.alloc(batch * H * 2);
        h.x = try h.alloc(batch * H * 2);
        h.qkv = try h.alloc(batch * (Q + 2 * KV) * 2);
        h.q = try h.alloc(batch * Q * 2);
        h.po = try h.alloc(streams * maxc * T * 24 * dsp.head_dim * 4);
        h.pml = try h.alloc(streams * maxc * T * 24 * 2 * 4);
        h.att = try h.alloc(batch * Q * 2);
        h.y = try h.alloc(batch * H * 4);
        h.gu = try h.alloc(batch * 2 * I * 2);
        h.act = try h.alloc(batch * I * 2);
        h.context = try h.alloc(streams * T * 3 * R * 4);
        h.state = try h.alloc(streams * R * 2);
        h.latent = try h.alloc(streams * R * 2);
        h.hidden = try h.alloc(streams * H * 2);
        h.logits = try h.alloc(streams * t.w.c.text.unpadded_vocab * 4);
        h.base = try h.alloc(streams * T * t.w.c.text.unpadded_vocab * 2);
        h.partials = try h.alloc(streams * 256 * 16);
        h.probs = try h.alloc(streams * T * 4);
        h.picks = try h.alloc(streams * 16);
        h.walk = try h.alloc(streams * T * 4);
        h.table = try h.alloc(streams * @sizeOf(dsp.Stream));
        h.at = try h.alloc(batch * @sizeOf([2]i32));
        h.part = try h.alloc(partial);
        return h;
    }

    pub fn deinit(h: *Head, gpa: std.mem.Allocator) void {
        for (h.buffers.items) |*b| b.free();
        h.buffers.deinit(gpa);
    }

    fn gemm(h: *const Head, s: cuda.Stream, x: u64, rows: usize, weight: cuda.qmmf.Weight, out: u64, kind: cuda.qmmf.Out) !void {
        try h.t.lane.?.matmulOut(s, x, weight.k, rows, weight, out, kind, h.part);
    }

    fn gemmDense(h: *const Head, s: cuda.Stream, x: u64, rows: usize, dw: dspark.DenseWeight, out: u64, kind: cuda.qmmf.Out) !void {
        try hi2.denseGemm(h.t.hi2.?, s, h.t.hi2_mode, x, dw.bf16, dw.i8, out, h.part, rows, dw.n, dw.k, kind == .bf16, false);
    }

    fn proj(h: *const Head, s: cuda.Stream, x: u64, rows: usize, weight: cuda.qmmf.Weight, dw_opt: ?dspark.DenseWeight, out: u64, kind: cuda.qmmf.Out) !void {
        if (dw_opt) |dw| {
            try h.gemmDense(s, x, rows, dw, out, kind);
        } else {
            try h.gemm(s, x, rows, weight, out, kind);
        }
    }

    /// Absorb committed rows only; a rejected span never changes the stream's published position.
    pub fn absorb(h: *const Head, s: cuda.Stream, c: *dspark.Context, taps: u64, start: u64, n: usize) !void {
        const span = try c.admit(start, n);
        var at: usize = 0;
        while (at < n) : (at += dspark.absorb_rows) {
            const count: usize = @min(dspark.absorb_rows, n - at);
            const input = taps + at * 4 * H * 2;
            for (0..4) |f| {
                try dsp.mix(h.k, s, input, h.w.alpha + f * 4 * 4, h.w.dflare + f * H * 2, h.fused + f * count * H * 2, count, 4, H, 1e-6);
            }
            try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(c.newest.ptr, h.fused + (3 * count + count - 1) * H * 2, H * 2, s.handle), "cuMemcpyDtoDAsync");
            for (h.w.proj, h.w.norms, 0..) |p, norms, layer| {
                const dw = if (h.w.hi2_proj) |hp| hp[layer].ctx_kv else null;
                try h.proj(s, h.fused + layer * count * H * 2, count, p.ctx_kv, dw, h.ctx_kv, .bf16);
                try dsp.qk(h.k, s, .{
                    .x = h.ctx_kv,
                    .qw = 0,
                    .kw = norms.k_ctx,
                    .q = 0,
                    .kc = c.k[layer].ptr,
                    .vc = c.v[layer].ptr,
                    .ld = 2 * KV,
                    .hq = 0,
                    .hk = 8,
                    .ring = @intCast(c.rings[layer]),
                    .pos0 = @intCast(start + at),
                    .eps = 1e-6,
                    .theta = 1e6,
                }, count);
            }
        }
        c.from, c.end = .{ span.from, span.end };
    }

    /// A batched block pass shares weights; Q/K and attention use #4858's stream-table kernels.
    pub fn draftMany(h: *const Head, s: cuda.Stream, contexts: []const *dspark.Context, pending: []const u32, max_depth: usize, out: []u32) !void {
        _ = try h.draftManyWithProbs(s, contexts, pending, max_depth, out, null);
    }

    pub fn draftManyWithProbs(h: *const Head, s: cuda.Stream, contexts: []const *dspark.Context, pending: []const u32, max_depth: usize, out: []u32, probs_out: ?[]f32) !bool {
        const n = contexts.len;
        if (n == 0 or n > h.streams_cap or pending.len != n or out.len != n * T or max_depth == 0 or max_depth > dspark.depth)
            return error.DSparkHoldGeometry;
        if (probs_out) |po| if (po.len < n * T) return error.DSparkHoldGeometry;
        const vocab = h.t.w.c.text.unpadded_vocab;
        var table: [max_streams]dsp.Stream = undefined;
        var at: [max_streams * T][2]i32 = undefined;
        var walk: [max_streams * T]u32 = @splat(0);
        for (contexts, pending, 0..) |c, token, stream| {
            if (c.end <= c.from or c.end + T > h.cap or c.end + T - c.from > c.rings[1] or token >= h.t.w.c.text.vocab)
                return error.DSparkHoldGeometry;
            for (c.rings, contexts[0].rings) |ring, first_ring| if (ring != first_ring) return error.DSparkHoldGeometry;
            walk[stream * T] = token;
            const p: i32 = @intCast(c.end);
            table[stream] = .{ .frnn = c.newest.ptr, .p = p };
            for (c.rings, 0..) |ring, layer| {
                table[stream].kc[layer] = c.k[layer].ptr;
                table[stream].vc[layer] = c.v[layer].ptr;
                const window: u64 = if (layer == 1) ring else 1024;
                table[stream].lo[layer] = @intCast(@max(c.from, c.end + T -| window));
            }
            for (0..T) |row| at[stream * T + row] = .{ @intCast(stream), p + @as(i32, @intCast(row)) };
        }
        try cuda.copy_source.enqueue(h.d, h.table, std.mem.sliceAsBytes(table[0..n]), s);
        try cuda.copy_source.enqueue(h.d, h.at, std.mem.sliceAsBytes(at[0 .. n * T]), s);
        try cuda.copy_source.enqueue(h.d, h.walk, std.mem.sliceAsBytes(walk[0 .. n * T]), s);
        // Embed the first token exactly as the target does; masks are the remaining uncommitted rows.
        for (0..n) |stream| {
            try ops.embed(h.glue, s, h.walk + stream * T * 4, 1, h.t.w.embed, h.t.w.embed_norm, h.resid + stream * T * H * 2, H, h.t.w.c.text.eps);
            for (1..T) |row| try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(h.resid + (stream * T + row) * H * 2, h.w.mask, H * 2, s.handle), "cuMemcpyDtoDAsync");
        }
        try dsp.addNorm(h.k, s, h.resid, 0, 0, n * T * H, h.w.norms[0].input, h.x, n * T, H, 1e-6);
        const tab: dsp.Table = .{ .dev = h.table, .host = table[0..n] };
        const row_ids: dsp.Rows = .{ .dev = h.at, .host = at[0 .. n * T] };
        for (h.w.proj, h.w.norms, 0..) |p, norms, layer| {
            const hp = if (h.w.hi2_proj) |arr| arr[layer] else null;
            try h.proj(s, h.x, n * T, p.qkv, if (hp) |x| x.qkv else null, h.qkv, .bf16);
            try dsp.qkMany(h.k, s, .{
                .x = h.qkv,
                .qw = norms.q,
                .kw = norms.k,
                .q = h.q,
                .kc = 0,
                .vc = 0,
                .ld = Q + 2 * KV,
                .hq = 24,
                .hk = 8,
                .ring = @intCast(contexts[0].rings[layer]),
                .pos0 = 0,
                .eps = 1e-6,
                .theta = 1e6,
            }, tab, row_ids, layer);
            var maxc: usize = 1;
            for (table[0..n]) |item| maxc = @max(maxc, dsp.chunks(@intCast(item.lo[layer]), @intCast(item.p + T - 1)));
            try dsp.attendMany(h.k, s, .{
                .q = h.q,
                .kc = 0,
                .vc = 0,
                .po = h.po,
                .pml = h.pml,
                .T = T,
                .hq = 24,
                .hk = 8,
                .ring = @intCast(contexts[0].rings[layer]),
                .lo = 0,
                .hi = 0,
                .c0 = 0,
                .scale = 1.0 / @sqrt(@as(f32, dsp.head_dim)),
            }, tab, layer, maxc, n * (h.cap / dsp.chunk + 2), h.att);
            try h.proj(s, h.att, n * T, p.o, if (hp) |x| x.o else null, h.y, .f32);
            try dsp.addNorm(h.k, s, h.resid, h.y, 1, n * T * H, norms.post, h.x, n * T, H, 1e-6);
            try h.proj(s, h.x, n * T, p.gu, if (hp) |x| x.gu else null, h.gu, .bf16);
            try dsp.silu(h.k, s, h.gu, h.act, n * T, I);
            try h.proj(s, h.act, n * T, p.down, if (hp) |x| x.down else null, h.y, .f32);
            try dsp.addNorm(h.k, s, h.resid, h.y, 1, n * T * H, if (layer < 2) h.w.norms[layer + 1].input else h.w.norm, h.x, n * T, H, 1e-6);
        }
        try dsp.ctxMany(h.k, s, h.x + H * 2, T * H, h.table, h.w.rnn, h.w.rnn_b, h.context, n, T - 1, H, R);
        try h.d.check(h.d.api.cuMemsetD8Async(h.state, 0, n * R * 2, s.handle), "cuMemsetD8Async");
        const factored = h.w.hi2_phi_i8 != null and h.w.hi2_beta != 0 and
            h.k.final_logits_i8_s1 != null and h.k.final_logits_i8_s2 != null and h.t.hi2 != null;
        if (factored) {
            const single = n == 1;
            const base_in = h.x + @as(u64, if (single) H * 2 else 0);
            const base_rows = if (single) max_depth else n * T;
            const base_ld = if (single) vocab else T * vocab;
            if (h.w.hi2_unembed_i4 != null and base_rows <= 8) {
                try hi2.denseGemvI4Asym(h.t.hi2.?, s, base_in, h.w.hi2_unembed_i4.?, h.base, h.part, base_rows, vocab, H, true, false);
            } else {
                const dw_unembed: dspark.DenseWeight = .{ .bf16 = h.w.hi2_unembed_bf16, .i8 = h.w.hi2_unembed_i8, .n = vocab, .k = H };
                try h.proj(s, base_in, base_rows, h.t.unembed, dw_unembed, h.base, .bf16);
            }
            const phi = h.w.hi2_phi_i8.?;
            for (0..max_depth) |step| {
                try dsp.rnnMany(h.k, s, h.context + step * 3 * R * 4, (T - 1) * 3 * R, h.w.rnn, h.w.markov, h.walk, T, step, h.state, h.latent, n, R, H);
                const base_off = (if (single) step else 1 + step) * vocab * 2;
                try dsp.finalLogitsI8(h.k, s, h.base + base_off, base_ld, phi.w_i8, phi.scale_f32, h.w.hi2_beta, h.latent, h.t.w.c.text.logit_cap, vocab, n, 256, h.partials, h.walk, h.probs, T, step);
            }
            try s.synchronize();
            try (DeviceBuffer{ .d = h.d, .ptr = h.walk, .len = n * T * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(out));
            if (probs_out) |po| {
                try (DeviceBuffer{ .d = h.d, .ptr = h.probs, .len = n * T * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(po[0 .. n * T]));
            }
            return true;
        }
        for (0..max_depth) |step| {
            try dsp.rnnMany(h.k, s, h.context + step * 3 * R * 4, (T - 1) * 3 * R, h.w.rnn, h.w.markov, h.walk, T, step, h.state, h.latent, n, R, H);
            try dsp.miniHidden(h.k, s, h.x + (step + 1) * H * 2, T * H, h.latent, h.w.hidden_w, h.w.hidden_b, h.hidden, n, H, R);
            if (h.w.hi2_unembed_i4) |ui4| {
                if (n <= 8) {
                    try hi2.denseGemvI4Asym(h.t.hi2.?, s, h.hidden, ui4, h.logits, h.part, n, vocab, H, false, false);
                } else {
                    const dw_unembed: dspark.DenseWeight = .{ .bf16 = h.w.hi2_unembed_bf16, .i8 = h.w.hi2_unembed_i8, .n = vocab, .k = H };
                    try h.proj(s, h.hidden, n, h.t.unembed, dw_unembed, h.logits, .f32);
                }
            } else {
                const dw_unembed: ?dspark.DenseWeight = if (h.w.hi2_unembed_bf16 != 0)
                    .{ .bf16 = h.w.hi2_unembed_bf16, .i8 = h.w.hi2_unembed_i8, .n = vocab, .k = H }
                else
                    null;
                try h.proj(s, h.hidden, n, h.t.unembed, dw_unembed, h.logits, .f32);
            }
            try ops.softcap(h.glue, s, h.logits, n * vocab, h.t.w.c.text.logit_cap);
            try dsp.pickMany(h.k, s, h.logits, vocab, vocab, 0, h.table, step, h.picks, n);
            try dsp.pickRows(h.k, s, h.picks, 1, n, h.walk, T, step);
        }
        try s.synchronize();
        try (DeviceBuffer{ .d = h.d, .ptr = h.walk, .len = n * T * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(out));
        return false;
    }
};

test "dspark head reserves transient draft rows past configured context without aliasing or chunk overflow" {
    for ([_]u32{ 64, 512, 1024, 2042, 4096, 8192 }) |context| {
        const cap: usize = @as(usize, context) + T;
        const ring = dspark.globalRing(context);
        const maxc = cap / dsp.chunk + 2;
        for ([_]u64{ context - 4, context - 1, context }) |end| {
            try std.testing.expect(end + T <= cap);
            try std.testing.expect(end + T <= ring);
            try std.testing.expect(dsp.chunks(0, @intCast(end + T - 1)) <= maxc);
        }
        // Even a non-zero starting offset spans at most maxc chunks.
        try std.testing.expect(dsp.chunks(dsp.chunk - 1, @intCast(dsp.chunk - 1 + context + T - 1)) <= maxc);
    }
    // Single-stream Head reserves ~1/16th of max_streams partial/output scratch (saves ~388 MiB at ctx=262144).
    const maxc_256k = (262144 + T) / dsp.chunk + 2;
    const po_one = 1 * maxc_256k * T * 24 * dsp.head_dim * 4;
    const po_sixteen = max_streams * maxc_256k * T * 24 * dsp.head_dim * 4;
    try std.testing.expect(po_sixteen - po_one > 350 * 1024 * 1024);
}
