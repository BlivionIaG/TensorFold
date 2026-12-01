//! LFM3 DSpark Drafter on CUDA sm_72+: 4-layer Qwen3-style block drafter (3 sliding + 1 full),
//! 4 taps [3, 11, 19, 23], block_size <= 8 (sample_from_anchor), d2t delta vocab (32k -> 128k),
//! low-rank Markov head (rank=256), and confidence_head probabilities, quantized W8A8 INT8 at load.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const cfg = @import("config.zig");
const wts = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const mdl = @import("cuda_model.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

pub const hidden: usize = cfg.hidden;
pub const num_taps: usize = 4;
pub const draft_layers: usize = 4;
pub const max_block: usize = 8;
pub const draft_vocab: usize = 32000;
pub const markov_rank: usize = 256;
pub const inter: usize = 6144;
pub const q_heads: usize = 16;
pub const kv_heads: usize = 4;
pub const head_dim: usize = 128;
pub const kv_width: usize = kv_heads * head_dim;
pub const sliding_window: usize = 256;
pub const sliding_ring: usize = 512;
pub const absorb_chunk: usize = 64;
const markov_parts: usize = 128;

const prior = [_]f64{ 0.80, 0.72, 0.64, 0.56, 0.48, 0.40, 0.32, 0.25 };

const window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 26.0 },
    .{ .width = 2, .ms = 26.5 },
    .{ .width = 3, .ms = 27.0 },
    .{ .width = 4, .ms = 27.5 },
    .{ .width = 5, .ms = 26.0 },
    .{ .width = 6, .ms = 26.5 },
    .{ .width = 7, .ms = 27.0 },
    .{ .width = 8, .ms = 27.5 },
    .{ .width = 9, .ms = 28.0 },
    .{ .width = 10, .ms = 29.0 },
    .{ .width = 12, .ms = 31.0 },
    .{ .width = 16, .ms = 34.0 },
};

fn envBool(name: [*:0]const u8, default_val: bool) bool {
    const p = std.c.getenv(name) orelse return default_val;
    const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    if (s.len == 0) return default_val;
    return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false");
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

pub const DSparkConfig = struct {
    taps: [num_taps]u32,
    block_size: u32,
    mask_token_id: u32,
    sample_from_anchor: bool,
    has_confidence: bool,
    eps: f32,
    rope_theta: f64,
    sliding: [draft_layers]bool,

    pub fn parse(bytes: []const u8) !DSparkConfig {
        var doc = try std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadLfm3DSparkConfig;
        const o = doc.value.object;
        const spec_type = o.get("speculators_model_type") orelse return error.BadLfm3DSparkConfig;
        if (spec_type != .string or !std.mem.eql(u8, spec_type.string, "dspark")) return error.UnsupportedLfm3DSpark;

        const aux = o.get("aux_hidden_state_layer_ids") orelse return error.BadLfm3DSparkConfig;
        if (aux != .array or aux.array.items.len != num_taps) return error.UnsupportedLfm3DSpark;
        var taps: [num_taps]u32 = undefined;
        for (aux.array.items, &taps) |item, *dst| {
            if (item != .integer or item.integer < 0 or item.integer > cfg.layers) return error.UnsupportedLfm3DSpark;
            dst.* = @intCast(item.integer);
        }

        const bs_val = o.get("block_size") orelse return error.BadLfm3DSparkConfig;
        if (bs_val != .integer or bs_val.integer < 2 or bs_val.integer > max_block) return error.UnsupportedLfm3DSpark;
        const block_size: u32 = @intCast(bs_val.integer);

        const dv_val = o.get("draft_vocab_size") orelse return error.BadLfm3DSparkConfig;
        if (dv_val != .integer or dv_val.integer != draft_vocab) return error.UnsupportedLfm3DSpark;

        const mask_val = o.get("mask_token_id") orelse return error.BadLfm3DSparkConfig;
        if (mask_val != .integer or mask_val.integer < 0 or mask_val.integer >= cfg.vocab) return error.BadLfm3DSparkConfig;
        const mask_token_id: u32 = @intCast(mask_val.integer);

        const mr_val = o.get("markov_rank") orelse return error.BadLfm3DSparkConfig;
        if (mr_val != .integer or mr_val.integer != markov_rank) return error.UnsupportedLfm3DSpark;
        if (o.get("markov_head_type")) |mht| {
            if (mht != .string or !std.mem.eql(u8, mht.string, "vanilla")) return error.UnsupportedLfm3DSpark;
        }
        const sfa = if (o.get("sample_from_anchor")) |v| (v == .bool and v.bool) else true;
        if (!sfa) return error.UnsupportedLfm3DSpark;
        if (o.get("sliding_window_non_causal")) |v| if (v == .bool and v.bool) return error.UnsupportedLfm3DSpark;

        const conf_on = if (o.get("enable_confidence_head")) |v| (v == .bool and v.bool) else false;
        const conf_markov = if (o.get("confidence_head_with_markov")) |v| (v == .bool and v.bool) else true;
        if (conf_on and !conf_markov) return error.UnsupportedLfm3DSpark;

        const tl_v = o.get("transformer_layer_config") orelse return error.BadLfm3DSparkConfig;
        if (tl_v != .object) return error.BadLfm3DSparkConfig;
        const tl = tl_v.object;
        const checks = .{
            .{ "hidden_size", hidden },
            .{ "intermediate_size", inter },
            .{ "num_attention_heads", q_heads },
            .{ "num_key_value_heads", kv_heads },
            .{ "head_dim", head_dim },
            .{ "num_hidden_layers", draft_layers },
            .{ "sliding_window", sliding_window },
        };
        inline for (checks) |chk| {
            const fv = tl.get(chk[0]) orelse return error.BadLfm3DSparkConfig;
            if (fv != .integer or fv.integer != chk[1]) return error.UnsupportedLfm3DSpark;
        }

        const lt_v = tl.get("layer_types") orelse return error.BadLfm3DSparkConfig;
        if (lt_v != .array or lt_v.array.items.len != draft_layers) return error.UnsupportedLfm3DSpark;
        var sliding: [draft_layers]bool = undefined;
        for (lt_v.array.items, &sliding) |item, *dst| {
            if (item != .string) return error.BadLfm3DSparkConfig;
            if (std.mem.eql(u8, item.string, "sliding_attention")) {
                dst.* = true;
            } else if (std.mem.eql(u8, item.string, "full_attention")) {
                dst.* = false;
            } else return error.UnsupportedLfm3DSpark;
        }

        var eps: f32 = 1e-5;
        if (tl.get("rms_norm_eps")) |ev| {
            eps = switch (ev) {
                .float => @floatCast(ev.float),
                .integer => @floatFromInt(ev.integer),
                else => return error.BadLfm3DSparkConfig,
            };
        }

        var theta: f64 = 10000.0;
        if (tl.get("rope_parameters")) |rp| if (rp == .object) {
            if (rp.object.get("rope_theta")) |tv| {
                theta = switch (tv) {
                    .float => tv.float,
                    .integer => @floatFromInt(tv.integer),
                    else => return error.BadLfm3DSparkConfig,
                };
            }
        };

        return .{
            .taps = taps,
            .block_size = block_size,
            .mask_token_id = mask_token_id,
            .sample_from_anchor = sfa,
            .has_confidence = conf_on,
            .eps = eps,
            .rope_theta = theta,
            .sliding = sliding,
        };
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !DSparkConfig {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
        defer gpa.free(bytes);
        return parse(bytes);
    }
};

const Proj = wts.Proj;

fn kvSlice(p: Proj) Proj {
    const off_rows = q_heads * head_dim; // skip q_proj rows [2048, 2048]
    const n_kv = 2 * kv_width; // k_proj + v_proj [1024, 2048]
    return switch (p) {
        .hi2_i8 => |wi| .{ .hi2_i8 = .{
            .w_i8 = wi.w_i8 + off_rows * wi.k,
            .scale_f32 = wi.scale_f32 + off_rows * 4,
            .n = n_kv,
            .k = wi.k,
        } },
        .hi2_bf16 => |wb| .{ .hi2_bf16 = .{
            .w_bf16 = wb.w_bf16 + off_rows * wb.k * 2,
            .n = n_kv,
            .k = wb.k,
        } },
        .q => unreachable,
    };
}

const Layer = struct {
    in_norm: u64,
    post_norm: u64,
    norms: u64, // bf16 [2, 128] q_norm | k_norm
    k_norm: u64, // bf16 [128] (norms + 256)
    qkv: Proj,
    kv: Proj,
    o: Proj,
    gate_up: Proj,
    down: Proj,
    sliding: bool,
};

const Weights = struct {
    gpa: std.mem.Allocator,
    c: DSparkConfig,
    fc: Proj,
    hidden_norm: u64,
    norm: u64,
    lm_head: Proj,
    markov_w1: u64, // bf16 [128000, 256]
    markov_w2: Proj, // [32000, 256]
    d2t: u64, // i32 [32000]
    conf_w: u64, // bf16 [2304] (optional)
    conf_b: f32,
    rope_inv: u64, // fp32 [64]
    layers: [draft_layers]Layer,
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        errdefer {
            var tmp = b;
            tmp.free();
        }
        try w.buffers.append(w.gpa, b);
        return b.ptr;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(d, bytes);
        errdefer {
            var tmp = b;
            tmp.free();
        }
        try w.buffers.append(w.gpa, b);
        return b.ptr;
    }

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
    }

    fn loadLinear(
        w: *Weights,
        d: *const cuda.Driver,
        s: cuda.Stream,
        k: *const kern.Kernels,
        ck: *core.checkpoint.Checkpoint,
        stage: DeviceBuffer,
        names: []const []const u8,
        ns: []const usize,
        k_dim: usize,
        as_i8: bool,
    ) !Proj {
        var n: usize = 0;
        for (names, ns) |nm, rows| {
            const t = try ck.expect(nm, .bf16, &.{ rows, k_dim });
            if ((n + rows) * k_dim * 2 > stage.len) return error.StageTooSmall;
            try stage.upload(n * k_dim * 2, t.bytes);
            n += rows;
        }
        if (as_i8) {
            const w_i8 = try w.alloc(d, n * k_dim);
            const scale_f32 = try w.alloc(d, n * 4);
            try k.quantizeBf16ToI8(s, stage.ptr, w_i8, scale_f32, n, k_dim);
            try s.synchronize();
            return .{ .hi2_i8 = .{ .w_i8 = w_i8, .scale_f32 = scale_f32, .n = n, .k = k_dim } };
        }
        const out = try w.alloc(d, n * k_dim * 2);
        try d.check(d.api.cuMemcpyDtoDAsync_v2(out, stage.ptr, n * k_dim * 2, s.handle), "cuMemcpyDtoDAsync");
        try s.synchronize();
        return .{ .hi2_bf16 = .{ .w_bf16 = out, .n = n, .k = k_dim } };
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, as_i8: bool) !Weights {
        const c = try DSparkConfig.read(gpa, io, dir);
        var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        var w: Weights = undefined;
        w.gpa = gpa;
        w.c = c;
        w.buffers = .empty;
        errdefer w.deinit();

        const stage_sz = @max(draft_vocab * hidden * 2, 12288 * hidden * 2) + 256;
        var stage = try DeviceBuffer.alloc(d, stage_sz);
        defer stage.free();

        w.fc = try w.loadLinear(d, s, k, &ck, stage, &.{"fc.weight"}, &.{hidden}, num_taps * hidden, as_i8);
        w.hidden_norm = try w.upload(d, (try ck.expect("hidden_norm.weight", .bf16, &.{hidden})).bytes);
        w.norm = try w.upload(d, (try ck.expect("norm.weight", .bf16, &.{hidden})).bytes);
        w.lm_head = try w.loadLinear(d, s, k, &ck, stage, &.{"lm_head.weight"}, &.{draft_vocab}, hidden, as_i8);
        w.markov_w1 = try w.upload(d, (try ck.expect("markov_head.markov_w1.weight", .bf16, &.{ cfg.vocab, markov_rank })).bytes);
        w.markov_w2 = try w.loadLinear(d, s, k, &ck, stage, &.{"markov_head.markov_w2.weight"}, &.{draft_vocab}, markov_rank, as_i8);

        // Convert d2t i64 deltas to i32 and validate mapped target ids are in [0, vocab).
        const d2t_t = try ck.expect("d2t", .i64, &.{draft_vocab});
        const d2t_i64: []const i64 = @alignCast(std.mem.bytesAsSlice(i64, d2t_t.bytes));
        const d2t_i32 = try gpa.alloc(i32, draft_vocab);
        defer gpa.free(d2t_i32);
        for (d2t_i64, d2t_i32, 0..) |delta, *dst, idx| {
            const target_id = @as(i64, @intCast(idx)) + delta;
            if (target_id < 0 or target_id >= cfg.vocab) return error.BadLfm3DSparkConfig;
            dst.* = @intCast(delta);
        }
        w.d2t = try w.upload(d, std.mem.sliceAsBytes(d2t_i32));

        if (c.has_confidence) {
            w.conf_w = try w.upload(d, (try ck.expect("confidence_head.proj.weight", .bf16, &.{ 1, hidden + markov_rank })).bytes);
            const cb = try ck.expect("confidence_head.proj.bias", .bf16, &.{1});
            const bits = std.mem.readInt(u16, cb.bytes[0..2], .little);
            w.conf_b = @bitCast(@as(u32, bits) << 16);
        } else {
            w.conf_w = 0;
            w.conf_b = 0;
        }

        const inv = mdl.inverseFrequencies(.{ .theta = @floatCast(c.rope_theta), .partial = 1.0 });
        w.rope_inv = try w.upload(d, std.mem.sliceAsBytes(&inv));

        for (&w.layers, c.sliding, 0..) |*l, sl, i| {
            var bn: [9][96]u8 = undefined;
            const fmt = struct {
                fn f(buf: *[96]u8, idx: usize, rel: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ idx, rel });
                }
            }.f;
            const norms = try w.alloc(d, 2 * head_dim * 2);
            const qn = try ck.expect(try fmt(&bn[0], i, "self_attn.q_norm.weight"), .bf16, &.{head_dim});
            const kn = try ck.expect(try fmt(&bn[1], i, "self_attn.k_norm.weight"), .bf16, &.{head_dim});
            const nb: DeviceBuffer = .{ .d = d, .ptr = norms, .len = 4 * head_dim, .borrowed = true };
            try nb.upload(0, qn.bytes);
            try nb.upload(2 * head_dim, kn.bytes);

            const qkv = try w.loadLinear(
                d,
                s,
                k,
                &ck,
                stage,
                &.{
                    try fmt(&bn[2], i, "self_attn.q_proj.weight"),
                    try fmt(&bn[3], i, "self_attn.k_proj.weight"),
                    try fmt(&bn[4], i, "self_attn.v_proj.weight"),
                },
                &.{ q_heads * head_dim, kv_width, kv_width },
                hidden,
                as_i8,
            );
            l.* = .{
                .in_norm = try w.upload(d, (try ck.expect(try fmt(&bn[5], i, "input_layernorm.weight"), .bf16, &.{hidden})).bytes),
                .post_norm = try w.upload(d, (try ck.expect(try fmt(&bn[6], i, "post_attention_layernorm.weight"), .bf16, &.{hidden})).bytes),
                .norms = norms,
                .k_norm = norms + head_dim * 2,
                .qkv = qkv,
                .kv = kvSlice(qkv),
                .o = try w.loadLinear(d, s, k, &ck, stage, &.{try fmt(&bn[7], i, "self_attn.o_proj.weight")}, &.{hidden}, hidden, as_i8),
                .gate_up = try w.loadLinear(
                    d,
                    s,
                    k,
                    &ck,
                    stage,
                    &.{ try fmt(&bn[2], i, "mlp.gate_proj.weight"), try fmt(&bn[3], i, "mlp.up_proj.weight") },
                    &.{ inter, inter },
                    hidden,
                    as_i8,
                ),
                .down = try w.loadLinear(d, s, k, &ck, stage, &.{try fmt(&bn[8], i, "mlp.down_proj.weight")}, &.{hidden}, inter, as_i8),
                .sliding = sl,
            };
        }
        return w;
    }
};

const LayerCache = struct {
    kc: u64,
    vc: u64,
    ring_len: usize,
};

const Context = struct {
    buf: DeviceBuffer,
    layers: [draft_layers]LayerCache,
    end: u64 = 0,
    held: [max_block]u32 = undefined,
    probs: [max_block]f32 = @splat(0),
    count: usize = 0,

    fn init(d: *const cuda.Driver, sliding: [draft_layers]bool, max_ctx: usize) !Context {
        const cap = max_ctx + max_block;
        var total: usize = 0;
        for (sliding) |sl| {
            const len = if (sl) sliding_ring else cap;
            total += align256(len * kv_width * 2) * 2;
        }
        var buf = try DeviceBuffer.alloc(d, total);
        errdefer buf.free();
        try buf.fill8(0, null);
        var layers: [draft_layers]LayerCache = undefined;
        var at: usize = buf.ptr;
        for (sliding, &layers) |sl, *lc| {
            const len = if (sl) sliding_ring else cap;
            const half = align256(len * kv_width * 2);
            lc.* = .{
                .kc = at,
                .vc = at + half,
                .ring_len = if (sl) sliding_ring else 0,
            };
            at += half * 2;
        }
        return .{ .buf = buf, .layers = layers };
    }

    fn deinit(ctx: *Context) void {
        ctx.buf.free();
    }

    fn streamBytes(sliding: [draft_layers]bool, max_ctx: usize) usize {
        const cap = max_ctx + max_block;
        var total: usize = 0;
        for (sliding) |sl| {
            const len = if (sl) sliding_ring else cap;
            total += align256(len * kv_width * 2) * 2;
        }
        return total;
    }
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target_w: *const wts.Weights,
    target_m: *mdl.Model,
    k: *const kern.Kernels,
    w: Weights,
    context_cap: usize,
    depth: u32,
    plain_guard: bool,
    scratch: DeviceBuffer,
    // Pointers inside `scratch`
    ctx_fc: u64,
    ctx_h: u64,
    ctx_pos: u64,
    ctx_kv: u64,
    ctx_kv_out: u64,
    blk_ids: u64,
    blk_pos: u64,
    blk_h: u64,
    blk_r: u64,
    blk_qkv: u64,
    blk_q: u64,
    blk_kv: u64,
    blk_att: u64,
    blk_gu: u64,
    blk_y: u64,
    blk_h_out: u64,
    blk_logits: u64,
    hi2_scratch: u64,
    part_val: u64,
    part_id: u64,
    walk_ids: u64,
    probs_dev: u64,
    entries: std.AutoHashMapUnmanaged(*Stream, *Context) = .empty,

    fn depthFromEnv(default_depth: u32) u32 {
        const p = std.c.getenv("TF_DSPARK_DEPTH") orelse return default_depth;
        const raw = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        const parsed = std.fmt.parseInt(u32, raw, 10) catch return default_depth;
        return @max(@as(u32, 1), @min(default_depth, parsed));
    }

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        s: cuda.Stream,
        target_w: *const wts.Weights,
        k: *const kern.Kernels,
        target_m: *mdl.Model,
        context_cap: usize,
        dir: []const u8,
    ) !*Drafter {
        const as_i8 = target_w.head == .hi2_i8 or wts.modeFromEnv() == .int8;
        var w = try Weights.load(gpa, io, d, s, k, dir, as_i8);
        errdefer w.deinit();

        const ac = absorb_chunk;
        const bs = max_block;
        const sizes = .{
            align256(ac * hidden * 2), // ctx_fc
            align256(ac * hidden * 2), // ctx_h
            align256(ac * 4), // ctx_pos
            align256(ac * 2 * kv_width * 2), // ctx_kv
            align256(ac * 2 * kv_width * 2), // ctx_kv_out
            align256(bs * 4), // blk_ids
            align256(bs * 4), // blk_pos
            align256(bs * hidden * 2), // blk_h
            align256(bs * hidden * 2), // blk_r
            align256(bs * (q_heads * head_dim + 2 * kv_width) * 2), // blk_qkv
            align256(bs * hidden * 2), // blk_q
            align256(bs * 2 * kv_width * 2), // blk_kv
            align256(bs * hidden * 2), // blk_att
            align256(bs * 2 * inter * 2), // blk_gu
            align256(bs * inter * 2), // blk_y
            align256(bs * hidden * 2), // blk_h_out
            align256(bs * draft_vocab * 2), // blk_logits
            align256(ac * num_taps * hidden) + align256(ac * 4), // hi2_scratch (max ac*8192 = 512KB)
            align256(markov_parts * 4), // part_val
            align256(markov_parts * 4), // part_id
            align256((max_block + 1) * 4), // walk_ids
            align256(max_block * 4), // probs_dev
        };
        var total: usize = 0;
        inline for (sizes) |sz| total += sz;
        var scratch = try DeviceBuffer.alloc(d, total);
        errdefer scratch.free();

        const out = try gpa.create(Drafter);
        errdefer gpa.destroy(out);
        var at: u64 = scratch.ptr;
        const nextPtr = struct {
            fn f(cur: *u64, sz: usize) u64 {
                const p = cur.*;
                cur.* += sz;
                return p;
            }
        }.f;

        out.* = .{
            .gpa = gpa,
            .d = d,
            .s = s,
            .target_w = target_w,
            .target_m = target_m,
            .k = k,
            .w = w,
            .context_cap = context_cap,
            .depth = depthFromEnv(w.c.block_size),
            .plain_guard = envBool("TF_DSPARK_PLAIN_GUARD", false),
            .scratch = scratch,
            .ctx_fc = nextPtr(&at, sizes[0]),
            .ctx_h = nextPtr(&at, sizes[1]),
            .ctx_pos = nextPtr(&at, sizes[2]),
            .ctx_kv = nextPtr(&at, sizes[3]),
            .ctx_kv_out = nextPtr(&at, sizes[4]),
            .blk_ids = nextPtr(&at, sizes[5]),
            .blk_pos = nextPtr(&at, sizes[6]),
            .blk_h = nextPtr(&at, sizes[7]),
            .blk_r = nextPtr(&at, sizes[8]),
            .blk_qkv = nextPtr(&at, sizes[9]),
            .blk_q = nextPtr(&at, sizes[10]),
            .blk_kv = nextPtr(&at, sizes[11]),
            .blk_att = nextPtr(&at, sizes[12]),
            .blk_gu = nextPtr(&at, sizes[13]),
            .blk_y = nextPtr(&at, sizes[14]),
            .blk_h_out = nextPtr(&at, sizes[15]),
            .blk_logits = nextPtr(&at, sizes[16]),
            .hi2_scratch = nextPtr(&at, sizes[17]),
            .part_val = nextPtr(&at, sizes[18]),
            .part_id = nextPtr(&at, sizes[19]),
            .walk_ids = nextPtr(&at, sizes[20]),
            .probs_dev = nextPtr(&at, sizes[21]),
        };
        if (!@import("builtin").is_test) {
            std.log.info(
                "LFM3 DSpark drafter ready: {s}, depth={d}, block={d}, vocab={d}, taps={any}",
                .{ if (as_i8) "W8A8 INT8 (IMMA.8816 + IDP.4A)" else "FP16 (HMMA.884)", out.depth, w.c.block_size, draft_vocab, w.c.taps },
            );
        }
        return out;
    }

    pub fn deinit(dr_p: *Drafter) void {
        dr_p.s.synchronize() catch {};
        dr_p.target_m.clearTaps();
        var it = dr_p.entries.valueIterator();
        while (it.next()) |e| {
            e.*.deinit();
            dr_p.gpa.destroy(e.*);
        }
        dr_p.entries.deinit(dr_p.gpa);
        dr_p.scratch.free();
        dr_p.w.deinit();
        dr_p.gpa.destroy(dr_p);
    }

    pub fn drafter(dr_p: *Drafter) dr.Drafter {
        return .{
            .kind = "DSpark",
            .ptr = dr_p,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .held = heldFn,
                .chances = chancesFn,
                .release = releaseFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn project(dr_p: *const Drafter, x: u64, w_proj: Proj, out: u64, rows: usize) !void {
        switch (w_proj) {
            .hi2_i8 => |wi| try dr_p.k.denseGemmI8(dr_p.s, x, wi.w_i8, wi.scale_f32, out, dr_p.hi2_scratch, rows, wi.n, wi.k),
            .hi2_bf16 => |wb| try dr_p.k.denseGemmF16(dr_p.s, x, wb.w_bf16, out, rows, wb.n, wb.k),
            .q => unreachable,
        }
    }

    fn projectPre(dr_p: *const Drafter, x: u64, w_proj: Proj, out: u64, rows: usize) !void {
        switch (w_proj) {
            .hi2_i8 => |wi| try dr_p.k.denseGemmI8PreQuantized(dr_p.s, wi.w_i8, wi.scale_f32, out, dr_p.hi2_scratch, rows, wi.n, wi.k),
            .hi2_bf16 => |wb| try dr_p.k.denseGemmF16(dr_p.s, x, wb.w_bf16, out, rows, wb.n, wb.k),
            .q => unreachable,
        }
    }

    fn absorbOne(dr_p: *Drafter, ctx: *Context, taps_buf: u64, start_pos: u64, rows: usize) !void {
        const use_i8 = dr_p.w.fc == .hi2_i8;
        const tap_row_bytes = num_taps * hidden * 2;
        var off: usize = 0;
        while (off < rows) {
            const n = @min(absorb_chunk, rows - off);
            const p0: usize = @intCast(start_pos + off);
            var pos_arr: [absorb_chunk]i32 = undefined;
            for (0..n) |i| pos_arr[i] = @intCast(p0 + i);
            try cuda.copy_source.enqueue(dr_p.d, dr_p.ctx_pos, std.mem.sliceAsBytes(pos_arr[0..n]), dr_p.s);

            try dr_p.project(taps_buf + off * tap_row_bytes, dr_p.w.fc, dr_p.ctx_fc, n);
            if (use_i8) {
                const sc_p = dr_p.hi2_scratch + align256(n * hidden);
                try dr_p.k.addRmsQuantI8(dr_p.s, dr_p.ctx_fc, null, null, dr_p.w.hidden_norm, null, dr_p.hi2_scratch, sc_p, null, 0, 0, n, hidden, dr_p.w.c.eps);
            } else {
                try dr_p.k.addRmsQuantI8(dr_p.s, dr_p.ctx_fc, null, null, dr_p.w.hidden_norm, dr_p.ctx_h, null, null, null, 0, 0, n, hidden, dr_p.w.c.eps);
            }

            const qk_ld: i64 = @intCast(2 * kv_width);
            const dh: i64 = head_dim;
            const src: cuda.qk_rows.Src = .{ .q = 0, .q_ld = 0, .q_hs = 0, .k = dr_p.ctx_kv, .k_ld = qk_ld, .k_hs = dh, .v = dr_p.ctx_kv + kv_width * 2, .v_ld = qk_ld, .v_hs = dh };
            const out_qk: cuda.qk_rows.Out = .{ .q = 0, .k = dr_p.ctx_kv_out, .v = dr_p.ctx_kv_out + kv_width * 2, .kv_ld = 2 * kv_width };
            for (dr_p.w.layers, ctx.layers) |l, lc| {
                try dr_p.projectPre(dr_p.ctx_h, l.kv, dr_p.ctx_kv, n);
                const shape: cuda.qk_rows.Shape = .{ .norms = null, .norm_k = l.k_norm, .norms_bf16 = true, .inv = dr_p.w.rope_inv, .rot = head_dim, .eps = dr_p.w.c.eps, .round = true };
                try dr_p.k.qk.rowsFrom(dr_p.s, src, .{ .h = 0, .hk = kv_heads, .dim = head_dim }, shape, dr_p.ctx_pos, null, out_qk, n);
                try dr_p.k.dsparkKvWrite(dr_p.s, dr_p.ctx_kv_out, lc.kc, lc.vc, p0, n, lc.ring_len);
            }
            off += n;
        }
        ctx.end = start_pos + rows;
    }

    fn holdOne(dr_p: *Drafter, ctx: *Context, pending: u32, want_depth: u32) !void {
        const bs = dr_p.w.c.block_size;
        const use_i8 = dr_p.w.lm_head == .hi2_i8;
        const anchor_pos: usize = @intCast(ctx.end);
        var ids_buf: [max_block]i32 = undefined;
        var pos_buf: [max_block]i32 = undefined;
        ids_buf[0] = @intCast(pending);
        pos_buf[0] = @intCast(anchor_pos);
        for (1..bs) |j| {
            ids_buf[j] = @intCast(dr_p.w.c.mask_token_id);
            pos_buf[j] = @intCast(anchor_pos + j);
        }
        try cuda.copy_source.enqueue(dr_p.d, dr_p.blk_ids, std.mem.sliceAsBytes(ids_buf[0..bs]), dr_p.s);
        try cuda.copy_source.enqueue(dr_p.d, dr_p.blk_pos, std.mem.sliceAsBytes(pos_buf[0..bs]), dr_p.s);

        if (dr_p.target_w.embed_affine) |e| {
            try dr_p.k.embed.affine4(dr_p.s, dr_p.blk_ids, e[0], e[1], e[2], dr_p.blk_h, bs, hidden);
        } else {
            try dr_p.k.embed.bf16(dr_p.s, dr_p.blk_ids, dr_p.target_w.embed, dr_p.blk_h, bs, hidden);
        }

        const scale_p = dr_p.hi2_scratch + align256(bs * hidden);
        const qk_ld: i64 = @intCast(q_heads * head_dim + 2 * kv_width);
        const dh: i64 = head_dim;
        const q_off = q_heads * head_dim * 2;
        const src: cuda.qk_rows.Src = .{
            .q = dr_p.blk_qkv,
            .q_ld = qk_ld,
            .q_hs = dh,
            .k = dr_p.blk_qkv + q_off,
            .k_ld = qk_ld,
            .k_hs = dh,
            .v = dr_p.blk_qkv + q_off + kv_width * 2,
            .v_ld = qk_ld,
            .v_hs = dh,
        };
        const qk_out: cuda.qk_rows.Out = .{ .q = dr_p.blk_q, .k = dr_p.blk_kv, .v = dr_p.blk_kv + kv_width * 2, .kv_ld = 2 * kv_width };

        var r_in: ?u64 = null;
        for (dr_p.w.layers, ctx.layers) |l, lc| {
            // Standard residual (post_w == null): add previous block's residual r_in into blk_h, norm with l.in_norm
            try dr_p.k.addRmsQuantI8(
                dr_p.s,
                r_in,
                dr_p.blk_h,
                null,
                l.in_norm,
                if (use_i8) null else dr_p.ctx_h,
                if (use_i8) dr_p.hi2_scratch else null,
                if (use_i8) scale_p else null,
                null,
                0,
                0,
                bs,
                hidden,
                dr_p.w.c.eps,
            );
            try dr_p.projectPre(dr_p.ctx_h, l.qkv, dr_p.blk_qkv, bs);
            const shape: cuda.qk_rows.Shape = .{ .norms = l.norms, .norms_bf16 = true, .inv = dr_p.w.rope_inv, .rot = head_dim, .eps = dr_p.w.c.eps, .round = true };
            try dr_p.k.qk.rowsFrom(dr_p.s, src, .{ .h = q_heads, .hk = kv_heads, .dim = head_dim }, shape, dr_p.blk_pos, null, qk_out, bs);
            try dr_p.k.dsparkAttn(
                dr_p.s,
                dr_p.blk_q,
                lc.kc,
                lc.vc,
                dr_p.blk_kv,
                dr_p.blk_kv + kv_width * 2,
                dr_p.blk_att,
                2 * kv_width,
                anchor_pos,
                bs,
                if (l.sliding) sliding_window else 0,
                lc.ring_len,
                l.sliding,
            );
            try dr_p.project(dr_p.blk_att, l.o, dr_p.blk_r, bs);
            try dr_p.k.addRmsQuantI8(
                dr_p.s,
                dr_p.blk_r,
                dr_p.blk_h,
                null,
                l.post_norm,
                if (use_i8) null else dr_p.ctx_h,
                if (use_i8) dr_p.hi2_scratch else null,
                if (use_i8) scale_p else null,
                null,
                0,
                0,
                bs,
                hidden,
                dr_p.w.c.eps,
            );
            try dr_p.projectPre(dr_p.ctx_h, l.gate_up, dr_p.blk_gu, bs);
            if (use_i8) {
                try dr_p.k.siluMulQuantI8(dr_p.s, dr_p.blk_gu, dr_p.hi2_scratch, bs, inter);
                try dr_p.projectPre(dr_p.blk_r, l.down, dr_p.blk_r, bs);
            } else {
                try dr_p.k.siluMul(dr_p.s, dr_p.blk_gu, dr_p.blk_y, bs, inter);
                try dr_p.project(dr_p.blk_y, l.down, dr_p.blk_r, bs);
            }
            r_in = dr_p.blk_r;
        }

        // Final norm: save blk_h_out BF16 (for confidence_head) AND quantize for lm_head
        try dr_p.k.addRmsQuantI8(
            dr_p.s,
            r_in,
            dr_p.blk_h,
            null,
            dr_p.w.norm,
            dr_p.blk_h_out,
            if (use_i8) dr_p.hi2_scratch else null,
            if (use_i8) scale_p else null,
            null,
            0,
            0,
            bs,
            hidden,
            dr_p.w.c.eps,
        );
        try dr_p.projectPre(dr_p.blk_h_out, dr_p.w.lm_head, dr_p.blk_logits, bs);

        // Sequential Markov walk over steps [0 .. want_depth - 1]
        var walk_init = [1]i32{@intCast(pending)};
        try cuda.copy_source.enqueue(dr_p.d, dr_p.walk_ids, std.mem.sliceAsBytes(&walk_init), dr_p.s);
        const probs_ptr: ?u64 = if (dr_p.w.c.has_confidence) dr_p.probs_dev else null;
        for (0..want_depth) |step| {
            switch (dr_p.w.markov_w2) {
                .hi2_i8 => |w2i| try dr_p.k.dsparkMarkovScoreI8(dr_p.s, dr_p.blk_logits, w2i.w_i8, w2i.scale_f32, dr_p.w.markov_w1, dr_p.walk_ids, step, draft_vocab, markov_rank, dr_p.part_val, dr_p.part_id),
                .hi2_bf16 => |w2b| try dr_p.k.dsparkMarkovScoreBf16(dr_p.s, dr_p.blk_logits, w2b.w_bf16, dr_p.w.markov_w1, dr_p.walk_ids, step, draft_vocab, markov_rank, dr_p.part_val, dr_p.part_id),
                .q => unreachable,
            }
            try dr_p.k.dsparkMarkovFinish(
                dr_p.s,
                dr_p.part_val,
                dr_p.part_id,
                markov_parts,
                dr_p.w.d2t,
                dr_p.blk_h_out + step * hidden * 2,
                dr_p.w.markov_w1,
                dr_p.w.conf_w,
                dr_p.w.conf_b,
                dr_p.walk_ids,
                probs_ptr,
                step,
                hidden,
                markov_rank,
            );
        }

        try dr_p.s.synchronize();
        var got_walk: [max_block + 1]i32 = undefined;
        try (DeviceBuffer{ .d = dr_p.d, .ptr = dr_p.walk_ids, .len = (max_block + 1) * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(got_walk[0 .. want_depth + 1]));
        for (ctx.held[0..want_depth], got_walk[1 .. want_depth + 1]) |*dst, g| {
            dst.* = @intCast(g);
        }
        if (dr_p.w.c.has_confidence) {
            try (DeviceBuffer{ .d = dr_p.d, .ptr = dr_p.probs_dev, .len = max_block * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(ctx.probs[0..want_depth]));
        }
        ctx.count = want_depth;
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return &cast(ptr).w.c.taps;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const dr_p = cast(ptr);
        return .{
            .depth = dr_p.depth,
            .step_ms = 0.6,
            .prior = &prior,
            .plain_guard = dr_p.plain_guard,
            .fixed_block = true,
            .batched = true,
            .chances = dr_p.w.c.has_confidence,
            .copy_first = true,
            .window_costs = &window_costs,
            .stream_bytes = Context.streamBytes(dr_p.w.c.sliding, dr_p.context_cap),
        };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const dr_p = cast(ptr);
        if (dr_p.entries.contains(stream)) return error.DSparkStreamAlreadyOpen;
        const entry = try dr_p.gpa.create(Context);
        errdefer dr_p.gpa.destroy(entry);
        entry.* = try Context.init(dr_p.d, dr_p.w.c.sliding, dr_p.context_cap);
        errdefer entry.deinit();
        try dr_p.entries.put(dr_p.gpa, stream, entry);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const dr_p = cast(ptr);
        if (dr_p.entries.fetchRemove(stream)) |kv| {
            dr_p.s.synchronize() catch {};
            kv.value.deinit();
            dr_p.gpa.destroy(kv.value);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const dr_p = cast(ptr);
        for (items) |item| {
            const ctx = dr_p.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (item.rows != null or f.ready != .none or f.space != .device or f.dtype != .bf16 or
                f.row_bytes != num_taps * hidden * 2 or f.rows == 0 or f.rows != item.follow.len)
                return error.DraftFeaturesUnsupported;
            try dr_p.absorbOne(ctx, f.buffer + f.offset, item.start, f.rows);
            ctx.count = 0;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const dr_p = cast(ptr);
        for (items) |item| {
            const ctx = dr_p.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            if (item.lanes != null or item.depth == 0 or item.depth > dr_p.depth or item.position != ctx.end + 1)
                return error.DSparkHoldGeometry;
            try dr_p.holdOne(ctx, item.pending, item.depth);
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, destinations: []const []u32) anyerror!void {
        const dr_p = cast(ptr);
        if (streams.len != destinations.len) return error.DraftHeldCount;
        for (streams, destinations) |stream, dest| {
            const ctx = dr_p.entries.get(stream) orelse return error.DraftStreamUnknown;
            if (dest.len > ctx.count) return error.DraftHeldFewer;
            @memcpy(dest, ctx.held[0..dest.len]);
        }
    }

    fn chancesFn(ptr: *anyopaque, stream: *Stream, out: []f64) anyerror!bool {
        const dr_p = cast(ptr);
        if (!dr_p.w.c.has_confidence) return false;
        const ctx = dr_p.entries.get(stream) orelse return false;
        if (ctx.count == 0 or out.len > ctx.count) return false;
        var reach: f64 = 1.0;
        for (out, ctx.probs[0..out.len]) |*o, p| {
            reach *= @as(f64, p);
            o.* = reach;
        }
        return true;
    }
};

test "LFM3 DSpark config parses rasyosef/LFM3-1.7B-DSpark and rejects mismatched shapes" {
    const sample =
        \\{
        \\  "aux_hidden_state_layer_ids": [3, 11, 19, 23],
        \\  "block_size": 8,
        \\  "confidence_head_with_markov": true,
        \\  "draft_vocab_size": 32000,
        \\  "enable_confidence_head": true,
        \\  "markov_head_type": "vanilla",
        \\  "markov_rank": 256,
        \\  "mask_token_id": 125033,
        \\  "sample_from_anchor": true,
        \\  "sliding_window_non_causal": false,
        \\  "speculators_model_type": "dspark",
        \\  "transformer_layer_config": {
        \\    "head_dim": 128,
        \\    "hidden_size": 2048,
        \\    "intermediate_size": 6144,
        \\    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\    "num_attention_heads": 16,
        \\    "num_hidden_layers": 4,
        \\    "num_key_value_heads": 4,
        \\    "rms_norm_eps": 1e-5,
        \\    "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
        \\    "sliding_window": 256
        \\  }
        \\}
    ;
    const c = try DSparkConfig.parse(sample);
    try std.testing.expectEqualSlices(u32, &.{ 3, 11, 19, 23 }, &c.taps);
    try std.testing.expectEqual(@as(u32, 8), c.block_size);
    try std.testing.expectEqual(@as(u32, 125033), c.mask_token_id);
    try std.testing.expect(c.has_confidence);
    try std.testing.expectEqualSlices(bool, &.{ true, true, true, false }, &c.sliding);

    const bad_taps = try std.mem.replaceOwned(u8, std.testing.allocator, sample, "[3, 11, 19, 23]", "[3, 11, 19]");
    defer std.testing.allocator.free(bad_taps);
    try std.testing.expectError(error.UnsupportedLfm3DSpark, DSparkConfig.parse(bad_taps));
}
