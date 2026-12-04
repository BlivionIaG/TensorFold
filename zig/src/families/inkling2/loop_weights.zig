//! Inkling 2 Mini's text checkpoint on one CUDA rank. Every scheduled visit shares these physical layer weights.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const modelopt = @import("modelopt.zig");
const weights = @import("weights.zig");
const hi2 = @import("hi2.zig");

pub const Controller = weights.Controller;
pub const Attention = weights.Attention;

pub const DenseLayerInt8 = struct {
    wq: ?hi2.DenseInt8 = null,
    wk: ?hi2.DenseInt8 = null,
    wv: ?hi2.DenseInt8 = null,
    wr: ?hi2.DenseInt8 = null,
    gate: ?hi2.DenseInt8 = null,
    wo: ?hi2.DenseInt8 = null,
};

pub const DenseLayerInt4 = struct {
    wq: ?hi2.DenseInt4Asym = null,
    wk: ?hi2.DenseInt4Asym = null,
    wv: ?hi2.DenseInt4Asym = null,
    wr: ?hi2.DenseInt4Asym = null,
    gate: ?hi2.DenseInt4Asym = null,
    wo: ?hi2.DenseInt4Asym = null,
};

pub fn useDenseInt4() bool {
    const p = std.c.getenv("TF_XAVIER_DENSE_I4") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
}

/// Controller order is q, k, v and MLP, matching loop_math_cuda.messages' message layout.
pub const Layer = struct {
    attn: Attention,
    attn_conv: u64,
    mlp_norm: u64,
    mlp_conv: u64,
    router: u64,
    router_bias: u64,
    experts: modelopt.Layer,
    tfq3_experts: ?cuda.tfq3.MoeLayer = null,
    tfq5_experts: ?cuda.tfq5.MoeLayer = null,
    hi2_experts: ?hi2.Layer = null,
    dense_i8: DenseLayerInt8 = .{},
    dense_i4: DenseLayerInt4 = .{},
    controllers: [4]Controller,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    c: config.Config,
    p: plan_.Plan,
    embed: u64 = 0,
    embed_norm: u64 = 0,
    norm: u64 = 0,
    unembed: u64 = 0,
    unembed_i8: ?hi2.DenseInt8 = null,
    unembed_i4: ?hi2.DenseInt4Asym = null,
    output_query: u64 = 0,
    attn_queries: []u64 = &.{},
    mlp_queries: []u64 = &.{},
    cross_qm: u64 = 0,
    cross_kv: u64 = 0,
    layers: []Layer = &.{},
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    tfq3_tables: ?cuda.DeviceBuffer = null,
    tfq4_tables: ?cuda.tfq4.UploadedTables = null,
    tfq3_layers: std.ArrayList(cuda.tfq3.OwnedMoeLayer) = .empty,
    tfq5_tables: ?cuda.tfq5.UploadedTables = null,
    tfq5_layers: std.ArrayList(cuda.tfq5.OwnedMoeLayer) = .empty,
    bytes: usize = 0,

    pub fn hasTfq3(w: *const Weights) bool {
        return w.tfq3_tables != null or w.tfq4_tables != null or w.tfq3_layers.items.len > 0;
    }

    pub fn hasTfq5(w: *const Weights) bool {
        return w.tfq5_tables != null or w.tfq5_layers.items.len > 0;
    }

    pub fn hasHi2(w: *const Weights) bool {
        for (w.layers) |l| if (l.hi2_experts != null) return true;
        return false;
    }

    /// Repack 3-bit HI2 expert codes in place into SOA-16 layout for SMEM-free warp loads.
    pub fn repackHi2Experts(w: *Weights, hk: *const hi2.Kernels, s: cuda.Stream) !void {
        if (hk.repack_3bit == null) return;
        for (w.layers) |lw| {
            if (lw.hi2_experts) |hl| {
                try hi2.repackStack3Bit(hk, s, hl.gate_up);
                try hi2.repackStack3Bit(hk, s, hl.down);
            }
        }
        try s.synchronize();
    }

    /// Pre-quantize BF16 dense attention & unembed weights to per-row symmetric INT8 (and optional g64 asym INT4) once at load for sm_72 IMMA/dp4a.
    pub fn prepareXavierDense(w: *Weights, d: *const cuda.Driver, hk: *const hi2.Kernels, s: cuda.Stream) !void {
        const align256 = struct {
            fn f(n: usize) usize {
                return std.mem.alignForward(usize, n, 256);
            }
        }.f;
        const h: usize = w.c.text.hidden;
        const c = &w.c.text;
        var total: usize = 0;
        for (w.layers, 0..) |_, k_i| {
            const hd = c.heads(@intCast(k_i));
            const q_w: usize = @as(usize, hd.q) * hd.dim;
            const kv_w: usize = @as(usize, hd.kv) * hd.dim;
            const rel_w: usize = @as(usize, hd.q) * c.d_rel;
            inline for (.{ .{ q_w, h }, .{ kv_w, h }, .{ kv_w, h }, .{ rel_w, h }, .{ q_w, h }, .{ h, q_w } }) |dims| {
                total += align256(dims[0] * dims[1]) + align256(dims[0] * 4);
            }
        }
        total += align256(@as(usize, c.unpadded_vocab) * h) + align256(@as(usize, c.unpadded_vocab) * 4);
        var buf = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
        w.buffers.append(w.gpa, buf) catch |err| {
            buf.free();
            return err;
        };
        w.bytes += buf.len;
        var cur: u64 = buf.ptr;
        const quantOne = struct {
            fn f(ptr: *u64, k_fn: *const hi2.Kernels, st: cuda.Stream, src_bf16: u64, n: usize, k_dim: usize) !hi2.DenseInt8 {
                const w_i8 = ptr.*;
                ptr.* += std.mem.alignForward(usize, n * k_dim, 256);
                const scale_f32 = ptr.*;
                ptr.* += std.mem.alignForward(usize, n * 4, 256);
                try hi2.quantizeDenseBf16ToInt8(k_fn, st, src_bf16, w_i8, scale_f32, n, k_dim);
                return .{ .w_i8 = w_i8, .scale_f32 = scale_f32, .rows = @intCast(n), .cols = @intCast(k_dim) };
            }
        }.f;
        for (w.layers, 0..) |*lw, k_i| {
            const hd = c.heads(@intCast(k_i));
            const q_w: usize = @as(usize, hd.q) * hd.dim;
            const kv_w: usize = @as(usize, hd.kv) * hd.dim;
            const rel_w: usize = @as(usize, hd.q) * c.d_rel;
            lw.dense_i8 = .{
                .wq = try quantOne(&cur, hk, s, lw.attn.wq, q_w, h),
                .wk = try quantOne(&cur, hk, s, lw.attn.wk, kv_w, h),
                .wv = try quantOne(&cur, hk, s, lw.attn.wv, kv_w, h),
                .wr = try quantOne(&cur, hk, s, lw.attn.wr, rel_w, h),
                .gate = try quantOne(&cur, hk, s, lw.attn.gate, q_w, h),
                .wo = try quantOne(&cur, hk, s, lw.attn.wo, h, q_w),
            };
        }
        w.unembed_i8 = try quantOne(&cur, hk, s, w.unembed, c.unpadded_vocab, h);

        if (useDenseInt4() and hk.quantize_bf16_to_i4_g64_asym != null and hk.dense_gemv_i4_g64_asym != null and h % 64 == 0 and h <= 4096) {
            var total_i4: usize = 0;
            for (w.layers, 0..) |_, k_i| {
                const hd = c.heads(@intCast(k_i));
                const q_w: usize = @as(usize, hd.q) * hd.dim;
                const kv_w: usize = @as(usize, hd.kv) * hd.dim;
                const rel_w: usize = @as(usize, hd.q) * c.d_rel;
                if (q_w % 64 != 0 or q_w > 4096) return error.BadHi2Shape;
                inline for (.{ .{ q_w, h }, .{ kv_w, h }, .{ kv_w, h }, .{ rel_w, h }, .{ q_w, h }, .{ h, q_w } }) |dims| {
                    total_i4 += align256(dims[0] * (dims[1] / 2)) + align256(dims[0] * (dims[1] / 64) * 4);
                }
            }
            total_i4 += align256(@as(usize, c.unpadded_vocab) * (h / 2)) + align256(@as(usize, c.unpadded_vocab) * (h / 64) * 4);
            var buf4 = try cuda.DeviceBuffer.alloc(d, @max(total_i4, 256));
            w.buffers.append(w.gpa, buf4) catch |err| {
                buf4.free();
                return err;
            };
            w.bytes += buf4.len;
            var cur4: u64 = buf4.ptr;
            const quantI4 = struct {
                fn f(ptr: *u64, k_fn: *const hi2.Kernels, st: cuda.Stream, src_bf16: u64, n: usize, k_dim: usize) !hi2.DenseInt4Asym {
                    const w_i4 = ptr.*;
                    ptr.* += std.mem.alignForward(usize, n * (k_dim / 2), 256);
                    const sz_f16 = ptr.*;
                    ptr.* += std.mem.alignForward(usize, n * (k_dim / 64) * 4, 256);
                    try hi2.quantizeDenseBf16ToInt4Asym(k_fn, st, src_bf16, w_i4, sz_f16, n, k_dim);
                    return .{ .w_i4 = w_i4, .sz_f16 = sz_f16, .rows = @intCast(n), .cols = @intCast(k_dim) };
                }
            }.f;
            for (w.layers, 0..) |*lw, k_i| {
                const hd = c.heads(@intCast(k_i));
                const q_w: usize = @as(usize, hd.q) * hd.dim;
                const kv_w: usize = @as(usize, hd.kv) * hd.dim;
                const rel_w: usize = @as(usize, hd.q) * c.d_rel;
                lw.dense_i4 = .{
                    .wq = try quantI4(&cur4, hk, s, lw.attn.wq, q_w, h),
                    .wk = try quantI4(&cur4, hk, s, lw.attn.wk, kv_w, h),
                    .wv = try quantI4(&cur4, hk, s, lw.attn.wv, kv_w, h),
                    .wr = try quantI4(&cur4, hk, s, lw.attn.wr, rel_w, h),
                    .gate = try quantI4(&cur4, hk, s, lw.attn.gate, q_w, h),
                    .wo = try quantI4(&cur4, hk, s, lw.attn.wo, h, q_w),
                };
            }
            w.unembed_i4 = try quantI4(&cur4, hk, s, w.unembed, c.unpadded_vocab, h);
        }
        try s.synchronize();
    }

    pub fn deinit(w: *Weights) void {
        for (w.tfq5_layers.items) |*l| l.deinit();
        w.tfq5_layers.deinit(w.gpa);
        if (w.tfq5_tables) |*t| t.deinit();
        for (w.tfq3_layers.items) |*l| l.deinit();
        w.tfq3_layers.deinit(w.gpa);
        if (w.tfq4_tables) |*t| t.free();
        if (w.tfq3_tables) |*t| t.free();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.gpa.free(w.attn_queries);
        w.gpa.free(w.mlp_queries);
        w.* = undefined;
    }
};

/// All text tensors occupy one aligned device arena; expert uploads use this same bump allocator.
const Loader = struct {
    w: *Weights,
    arena: cuda.DeviceBuffer,
    used: usize = 0,
    d: *const cuda.Driver,
    io: ?std.Io,
    dir: ?[]const u8,
    world: u32 = 1,
    rank: u32 = 0,

    pub fn experts(l: *Loader, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, i: u32, out: *Layer) !void {
        out.tfq3_experts = null;
        out.tfq5_experts = null;
        out.hi2_experts = null;
        out.dense_i8 = .{};
        out.dense_i4 = .{};
        if (p.layers[i].precision == .tfq5) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            const t5 = l.w.tfq5_tables orelse return error.MissingTfq5Tables;
            var owned = try cuda.tfq5.uploadMoeLayerSlice(l.w.gpa, l.io.?, l.d, t5, l.dir.?, i, c.text.experts, c.text.hidden, c.text.expert_inter, l.world, l.rank);
            errdefer owned.deinit();
            const layer_bytes = owned.bytes;
            try l.w.tfq5_layers.append(l.w.gpa, owned);
            out.tfq5_experts = owned.layer;
            l.w.bytes += layer_bytes;
        } else if (p.layers[i].precision == .hi2) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            var gu_buf: [128]u8 = undefined;
            var dn_buf: [128]u8 = undefined;
            const gu_prefix = try std.fmt.bufPrint(&gu_buf, "model.language_model.layers.{d}.mlp.experts.gate_up.", .{i});
            const dn_prefix = try std.fmt.bufPrint(&dn_buf, "model.language_model.layers.{d}.mlp.experts.down.", .{i});
            out.hi2_experts = .{
                .gate_up = try hi2.uploadStack(l, ck, gu_prefix, c.text.experts, 2, c.text.expert_inter, c.text.hidden),
                .down = try hi2.uploadStack(l, ck, dn_prefix, c.text.experts, 1, c.text.hidden, c.text.expert_inter),
            };
        } else if (p.layers[i].precision == .tfq3) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            var fname_buf: [32]u8 = undefined;
            const fname = try std.fmt.bufPrint(&fname_buf, "layer_{d:0>2}.tffpw", .{i});
            const layer_path = try std.fs.path.join(l.w.gpa, &.{ l.dir.?, fname });
            defer l.w.gpa.free(layer_path);
            const t3_ptr: u64 = if (l.w.tfq3_tables) |t| t.ptr else 0;
            const t4_ptr: u64 = if (l.w.tfq4_tables) |t| t.lutPtr() else 0;
            const t4_kind: u32 = if (l.w.tfq4_tables) |t| t.table_kind else 0;
            var owned = try cuda.tfq3_tp.uploadTfpwLayerExpertSlice(
                l.w.gpa,
                l.io.?,
                l.d,
                layer_path,
                t3_ptr,
                t4_ptr,
                t4_kind,
                c.text.experts,
                c.text.hidden,
                c.text.expert_inter,
                i,
                l.world,
                l.rank,
            );
            errdefer owned.deinit();
            const layer_bytes = owned.w_buf.len + owned.s_buf.len + owned.m_buf.len;
            try l.w.tfq3_layers.append(l.w.gpa, owned);
            out.tfq3_experts = owned.layer;
            l.w.bytes += layer_bytes;
        } else {
            var prefix: [96]u8 = undefined;
            out.experts = try modelopt.load(l, ck, try std.fmt.bufPrint(&prefix, "model.llm.layers.{d}.mlp.experts.", .{i}), if (p.layers[i].precision == .nvfp4) .nvfp4 else .mxfp8, c.text.experts, c.text.hidden, c.text.expert_inter);
        }
    }

    pub fn alloc(l: *Loader, len: usize) !u64 {
        const at = std.mem.alignForward(usize, l.used, 256);
        const end = try std.math.add(usize, at, len);
        if (end > l.arena.len) return error.LoopWeightsOverflow;
        l.used = end;
        l.w.bytes += len;
        return l.arena.ptr + at;
    }

    pub fn put(l: *Loader, bytes: []const u8) !u64 {
        const p = try l.alloc(bytes.len);
        try l.arena.upload(p - l.arena.ptr, bytes);
        return p;
    }

    pub fn tensor(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize) !u64 {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return l.put((try ck.expect(name, dtype, dims)).bytes);
    }
};

const checkpointBytes = weights.checkpointBytes;

/// Load every text tensor, including all four controller triplets and both cross-pass query matrices.
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan) !Weights {
    return loadImpl(gpa, null, d, ck, c, p, null, 1, 0);
}

/// Load every text tensor plus any directory-backed TFQ3 (`TFPW` v3 + `pw_v3_tables.bin`) expert layers.
pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, 1, 0);
}

/// Load every text tensor plus rank `rank` of `world`'s TFQ3/TFQ4 expert slice from `dir`.
pub fn loadWithRank(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8, world: u32, rank: u32) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, world, rank);
}

fn loadImpl(gpa: std.mem.Allocator, io_opt: ?std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir_opt: ?[]const u8, world: u32, rank: u32) !Weights {
    if (c.text.loop == null) return error.Inkling2LoopRequired;
    if (world > 1) _ = try cuda.tfq3_format.tfq_tp.computeExpertRange(c.text.experts, world, rank);
    var any_tfq3 = false;
    var any_tfq5 = false;
    var extra_hi2: usize = 0;
    for (p.layers[0..c.text.layers]) |layer| {
        switch (layer.precision) {
            .nvfp4, .mxfp8 => {},
            .tfq3 => any_tfq3 = true,
            .tfq5 => any_tfq5 = true,
            .hi2 => {
                extra_hi2 = try std.math.add(usize, extra_hi2, hi2.extraStackBytes(c.text.experts, 2));
                extra_hi2 = try std.math.add(usize, extra_hi2, hi2.extraStackBytes(c.text.experts, 1));
            },
            .exl3 => return error.UnsupportedExpertFormat,
        }
    }
    if ((any_tfq3 or any_tfq5) and (io_opt == null or dir_opt == null)) return error.UnsupportedExpertFormat;
    const total = try std.math.add(usize, try checkpointBytes(ck), extra_hi2);
    var arena = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
    var w: Weights = .{ .gpa = gpa, .c = c.*, .p = p };
    errdefer w.deinit();
    w.buffers.append(gpa, arena) catch |err| {
        arena.free();
        return err;
    };
    if (any_tfq5) {
        const t5 = try cuda.tfq5.uploadTables(gpa, io_opt.?, d, dir_opt.?);
        w.tfq5_tables = t5;
        w.bytes += t5.buf.len;
    }
    if (any_tfq3) {
        if (cuda.tfq3_format.hasTables(gpa, io_opt.?, dir_opt.?)) {
            const tables = try cuda.tfq3.uploadTables(gpa, io_opt.?, d, dir_opt.?);
            w.tfq3_tables = tables;
            w.bytes += tables.len;
        }
        if (try cuda.tfq4.uploadTablesOptional(gpa, io_opt.?, d, dir_opt.?)) |t4| {
            w.tfq4_tables = t4;
            w.bytes += t4.buf.len;
        }
        if (w.tfq3_tables == null and w.tfq4_tables == null) return error.MissingTfq3Tables;
    }
    w.layers = try gpa.alloc(Layer, c.text.layers);
    w.attn_queries = try gpa.alloc(u64, c.text.layers);
    w.mlp_queries = try gpa.alloc(u64, c.text.layers);
    var l: Loader = .{ .w = &w, .arena = arena, .d = d, .io = io_opt, .dir = dir_opt, .world = world, .rank = rank };
    try weights.fill(&l, ck, c, p);
    return w;
}
