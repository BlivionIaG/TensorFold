//! Inkling 2 Mini's text checkpoint on one rank of any device. Every visit shares these physical layer weights.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const modelopt = @import("modelopt.zig");

pub const Controller = struct {
    down: u64,
    forget: u64,
    gain: u64,
};

pub const Attention = struct {
    wq: u64,
    wk: u64,
    wv: u64,
    wr: u64,
    wo: u64,
    gate: u64,
    sink: u64,
    q_scale: u64,
    rel_scale: u64,
    rel_proj: u64,
    k_conv: u64,
    v_conv: u64,
    k_dynamic: u64 = 0,
    v_dynamic: u64 = 0,
    /// Sliding layers use entry zero for q, k and v. Global layers use the three separate norms.
    norms: [3]u64,
};

/// Controller order is q, k, v and MLP, matching loop_math_cuda.messages' message layout.
pub const Layer = struct {
    attn: Attention,
    attn_conv: u64,
    mlp_norm: u64,
    mlp_conv: u64,
    router: u64,
    router_bias: u64,
    experts: modelopt.Layer,
    controllers: [4]Controller,
};

/// The device addresses of every text tensor; `Buffer` is the device's buffer: `alloc`, `ptr`, `len`, `upload`, `free`.
pub fn Weights(comptime Buffer: type) type {
    return struct {
        gpa: std.mem.Allocator,
        c: config.Config,
        p: plan_.Plan,
        embed: u64 = 0,
        embed_norm: u64 = 0,
        norm: u64 = 0,
        unembed: u64 = 0,
        output_query: u64 = 0,
        attn_queries: []u64 = &.{},
        mlp_queries: []u64 = &.{},
        cross_qm: u64 = 0,
        cross_kv: u64 = 0,
        layers: []Layer = &.{},
        buffers: std.ArrayList(Buffer) = .empty,
        bytes: usize = 0,

        pub fn deinit(w: *@This()) void {
            for (w.buffers.items) |*b| b.free();
            w.buffers.deinit(w.gpa);
            w.gpa.free(w.layers);
            w.gpa.free(w.attn_queries);
            w.gpa.free(w.mlp_queries);
            w.* = undefined;
        }
    };
}

/// All text tensors occupy one aligned device arena; expert uploads use this same bump allocator.
pub fn Loader(comptime Buffer: type) type {
    return struct {
        w: *Weights(Buffer),
        arena: Buffer,
        used: usize = 0,

        pub fn experts(l: *@This(), ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, i: u32, out: *Layer) !void {
            const format: modelopt.Format = switch (p.layers[i].precision) {
                .nvfp4 => .nvfp4,
                .mxfp8 => .mxfp8,
                else => return error.UnsupportedExpertFormat,
            };
            var prefix: [96]u8 = undefined;
            out.experts = try modelopt.load(l, ck, try std.fmt.bufPrint(&prefix, "model.llm.layers.{d}.mlp.experts.", .{i}), format, c.text.experts, c.text.hidden, c.text.expert_inter);
        }

        pub fn alloc(l: *@This(), len: usize) !u64 {
            const at = std.mem.alignForward(usize, l.used, 256);
            const end = try std.math.add(usize, at, len);
            if (end > l.arena.len) return error.LoopWeightsOverflow;
            l.used = end;
            l.w.bytes += len;
            return l.arena.ptr + at;
        }

        pub fn put(l: *@This(), bytes: []const u8) !u64 {
            const p = try l.alloc(bytes.len);
            try l.arena.upload(p - l.arena.ptr, bytes);
            return p;
        }

        pub fn tensor(l: *@This(), ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize) !u64 {
            var buf: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, fmt, args);
            return l.put((try ck.expect(name, dtype, dims)).bytes);
        }
    };
}

/// The arena's size: every text tensor's bytes, each rounded up to the loader's 256-byte alignment.
/// HF checkpoints (`model.language_model.` / `lm_head.`) receive 4 MiB headroom for host-derived tables and split queries.
pub fn checkpointBytes(ck: *const core.Checkpoint) !usize {
    var total: usize = 0;
    var has_hf = false;
    for (ck.files.items) |file| for (file.names.keys(), file.names.values()) |name, entry| {
        const is_hf = std.mem.startsWith(u8, name, "model.language_model.") or std.mem.startsWith(u8, name, "lm_head.");
        if (!std.mem.startsWith(u8, name, "model.llm.") and !is_hf) continue;
        if (is_hf) has_hf = true;
        const padded = std.mem.alignForward(usize, entry.end - entry.begin, 256);
        total = try std.math.add(usize, total, padded);
    };
    if (has_hf) total = try std.math.add(usize, total, 4 * 1024 * 1024);
    return total;
}

/// Split HF `message_input.query` `[core_layers, 4, hidden]` (`0=q, 1=k, 2=v, 3=mlp`) into
/// `cross_qm` `[2 * core_layers, hidden]` (`q, mlp`) and `cross_kv` `[2 * core_layers, hidden]` (`k, v`).
pub fn splitMessageQueries(src: []const u8, core_layers: usize, hidden: usize, qm_dst: []u8, kv_dst: []u8) void {
    const row_bytes = hidden * @sizeOf(f32);
    std.debug.assert(src.len == core_layers * 4 * row_bytes);
    std.debug.assert(qm_dst.len == 2 * core_layers * row_bytes);
    std.debug.assert(kv_dst.len == 2 * core_layers * row_bytes);
    for (0..core_layers) |j| {
        const src_base = j * 4 * row_bytes;
        const dst_base = 2 * j * row_bytes;
        @memcpy(qm_dst[dst_base..][0..row_bytes], src[src_base + 0 * row_bytes ..][0..row_bytes]);
        @memcpy(qm_dst[dst_base + row_bytes ..][0..row_bytes], src[src_base + 3 * row_bytes ..][0..row_bytes]);
        @memcpy(kv_dst[dst_base..][0..row_bytes], src[src_base + 1 * row_bytes ..][0..row_bytes]);
        @memcpy(kv_dst[dst_base + row_bytes ..][0..row_bytes], src[src_base + 2 * row_bytes ..][0..row_bytes]);
    }
}

fn controllers(l: anytype, ck: *core.Checkpoint, hf: bool, c: *const config.Text, i: u32, rank: u32, out: *[4]Controller) !void {
    const h: usize = c.hidden;
    const srv_names = [4][]const u8{ "attn", "k", "v", "mlp" };
    const hf_names = [4][]const u8{ "q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate" };
    for (0..4) |idx| {
        const g = &out[idx];
        if (hf) {
            const gate = hf_names[idx];
            g.* = .{
                .down = try l.tensor(ck, "model.language_model.layers.{d}.{s}.down_proj.weight", .{ i, gate }, .bf16, &.{ rank, 2 * h }),
                .forget = try l.tensor(ck, "model.language_model.layers.{d}.{s}.forget_gate_proj.weight", .{ i, gate }, .bf16, &.{ h, rank }),
                .gain = try l.tensor(ck, "model.language_model.layers.{d}.{s}.message_gate_proj.weight", .{ i, gate }, .bf16, &.{ h, rank }),
            };
        } else {
            const role = srv_names[idx];
            g.* = .{
                .down = try l.tensor(ck, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ i, role }, .bf16, &.{ rank, 2 * h }),
                .forget = try l.tensor(ck, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ i, role }, .bf16, &.{ h, rank }),
                .gain = try l.tensor(ck, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ i, role }, .bf16, &.{ h, rank }),
            };
        }
    }
}

/// Load every text tensor, including all four controller triplets and both cross-pass query matrices.
pub fn load(comptime Buffer: type, gpa: std.mem.Allocator, d: anytype, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan) !Weights(Buffer) {
    if (c.text.loop == null) return error.Inkling2LoopRequired;
    if (c.quant != .modelopt_nvfp4) return error.UnsupportedQuant;
    for (p.layers[0..c.text.layers]) |layer| switch (layer.precision) {
        .nvfp4, .mxfp8 => {},
        else => return error.UnsupportedExpertFormat,
    };
    const total = try checkpointBytes(ck);
    var arena = try Buffer.alloc(d, @max(total, 256));
    var w: Weights(Buffer) = .{ .gpa = gpa, .c = c.*, .p = p };
    errdefer w.deinit();
    w.buffers.append(gpa, arena) catch |err| {
        arena.free();
        return err;
    };
    w.layers = try gpa.alloc(Layer, c.text.layers);
    w.attn_queries = try gpa.alloc(u64, c.text.layers);
    w.mlp_queries = try gpa.alloc(u64, c.text.layers);
    var l: Loader(Buffer) = .{ .w = &w, .arena = arena };
    try fill(&l, ck, c, p);
    return w;
}

/// Shared tensor traversal; the backend owns optional expert formats and their cleanup.
pub fn fill(l: anytype, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan) !void {
    const hf = ck.has("model.language_model.embed_tokens.weight");
    const w = l.w;
    const h: usize = c.text.hidden;
    const core_layers: usize = c.text.loop.?.core_end - c.text.loop.?.core_start;
    if (hf) {
        w.embed = try l.tensor(ck, "model.language_model.embed_tokens.weight", .{}, .bf16, &.{ c.text.vocab, h });
        w.embed_norm = try l.tensor(ck, "model.language_model.embed_tokens.embed_norm.weight", .{}, .bf16, &.{h});
        w.norm = try l.tensor(ck, "model.language_model.norm.weight", .{}, .bf16, &.{h});
        w.unembed = try l.tensor(ck, "lm_head.weight", .{}, .bf16, &.{ c.text.unpadded_vocab, h });
        w.output_query = try l.tensor(ck, "model.language_model.final_input.query", .{}, .f32, &.{h});
        const msg_q = try ck.expect("model.language_model.message_input.query", .f32, &.{ core_layers, 4, h });
        const split_bytes = 2 * core_layers * h * @sizeOf(f32);
        const qm_buf = try w.gpa.alloc(u8, split_bytes);
        defer w.gpa.free(qm_buf);
        const kv_buf = try w.gpa.alloc(u8, split_bytes);
        defer w.gpa.free(kv_buf);
        splitMessageQueries(msg_q.bytes, core_layers, h, qm_buf, kv_buf);
        w.cross_qm = try l.put(qm_buf);
        w.cross_kv = try l.put(kv_buf);
    } else {
        w.embed = try l.tensor(ck, "model.llm.embed.weight", .{}, .bf16, &.{ c.text.vocab, h });
        w.embed_norm = try l.tensor(ck, "model.llm.embed_norm.weight", .{}, .bf16, &.{h});
        w.norm = try l.tensor(ck, "model.llm.norm.weight", .{}, .bf16, &.{h});
        w.unembed = try l.tensor(ck, "model.llm.unembed.weight", .{}, .bf16, &.{ c.text.vocab, h });
        w.output_query = try l.tensor(ck, "model.llm.attn_res.output_query", .{}, .f32, &.{h});
        w.cross_qm = try l.tensor(ck, "model.llm.middle_cycle_cross_pass_queries", .{}, .f32, &.{ 2 * core_layers, h });
        w.cross_kv = try l.tensor(ck, "model.llm.middle_cycle_cross_pass_kv_queries", .{}, .f32, &.{ 2 * core_layers, h });
    }

    for (w.layers, 0..) |*layer, k| {
        const i: u32 = @intCast(k);
        const L = .{i};
        const hd = c.text.heads(i);
        const q: usize = @as(usize, hd.q) * hd.dim;
        const kv: usize = @as(usize, hd.kv) * hd.dim;
        w.mlp_queries[k] = if (hf)
            try l.tensor(ck, "model.language_model.layers.{d}.mlp_input.query", L, .f32, &.{h})
        else
            try l.tensor(ck, "model.llm.attn_res.mlp_queries.{d}", L, .f32, &.{h});
        if (i == 0) {
            w.attn_queries[k] = 0;
        } else {
            const q_dims: []const usize = if (config.isGlobal(i)) &.{ 3, h } else &.{h};
            w.attn_queries[k] = if (hf)
                try l.tensor(ck, "model.language_model.layers.{d}.attention_input.query", L, .f32, q_dims)
            else
                try l.tensor(ck, "model.llm.attn_res.attn_queries.{d}", .{i - 1}, .f32, q_dims);
        }
        const A = struct {
            fn put(loader: anytype, checkpoint: *core.Checkpoint, is_hf: bool, comptime srv_fmt: []const u8, comptime hf_fmt: []const u8, args: anytype, dims: []const usize) !u64 {
                return if (is_hf)
                    loader.tensor(checkpoint, hf_fmt, args, .bf16, dims)
                else
                    loader.tensor(checkpoint, srv_fmt, args, .bf16, dims);
            }
        };
        layer.attn = .{
            .wq = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.wq_du.weight", "model.language_model.layers.{d}.self_attn.q_proj.linear.weight", L, &.{ q, h }),
            .wk = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.wk_dv.weight", "model.language_model.layers.{d}.self_attn.k_proj.linear.weight", L, &.{ kv, h }),
            .wv = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.wv_dv.weight", "model.language_model.layers.{d}.self_attn.v_proj.linear.weight", L, &.{ kv, h }),
            .wr = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.wr_du.weight", "model.language_model.layers.{d}.self_attn.relative_position_bias.linear.weight", L, &.{ @as(usize, hd.q) * c.text.d_rel, h }),
            .wo = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.wo_ud.weight", "model.language_model.layers.{d}.self_attn.o_proj.linear.weight", L, &.{ h, q }),
            .gate = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.gate_attn.weight", "model.language_model.layers.{d}.self_attn.o_proj.gate_proj.weight", L, &.{ q, h }),
            .sink = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.attn_sink_proj.weight", "model.language_model.layers.{d}.self_attn.sink_proj.weight", L, &.{ hd.q, h }),
            .q_scale = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.q_l2_clip.scale", "model.language_model.layers.{d}.self_attn.q_proj.norm.scale", L, &.{ hd.q, hd.dim }),
            .rel_scale = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.rel_l2_clip.scale", "model.language_model.layers.{d}.self_attn.relative_position_bias.norm.scale", L, &.{ hd.q, c.text.d_rel }),
            .rel_proj = try A.put(l, ck, hf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", "model.language_model.layers.{d}.self_attn.relative_position_bias.proj", L, &.{ c.text.d_rel, c.text.extent(i) }),
            .k_conv = undefined,
            .v_conv = undefined,
            .norms = undefined,
        };
        inline for ([2][]const u8{ "k", "v" }, 0..) |kind, j| {
            const conv = if (config.isGlobal(i))
                try A.put(l, ck, hf, "model.llm.layers.{d}.attn." ++ kind ++ "_sconv.static_w", "model.language_model.layers.{d}.self_attn." ++ kind ++ "_proj.sconv.static_weight", L, &.{ config.conv_taps, kv })
            else
                try A.put(l, ck, hf, "model.llm.layers.{d}.attn." ++ kind ++ "_sconv.weight", "model.language_model.layers.{d}.self_attn." ++ kind ++ "_proj.sconv.conv1d.weight", L, &.{ kv, 1, config.conv_taps });
            if (j == 0) layer.attn.k_conv = conv else layer.attn.v_conv = conv;
            if (config.isGlobal(i)) {
                const dyn = try A.put(l, ck, hf, "model.llm.layers.{d}.attn." ++ kind ++ "_sconv.weight_proj", "model.language_model.layers.{d}.self_attn." ++ kind ++ "_proj.sconv.weight_proj.weight", L, &.{ @as(usize, hd.kv) * config.conv_taps, h });
                if (j == 0) layer.attn.k_dynamic = dyn else layer.attn.v_dynamic = dyn;
            }
            const norm = if (config.isGlobal(i))
                try A.put(l, ck, hf, "model.llm.layers.{d}." ++ kind ++ "_input_norm.weight", "model.language_model.layers.{d}." ++ kind ++ "_input_layernorm.weight", L, &.{h})
            else if (j == 0)
                try A.put(l, ck, hf, "model.llm.layers.{d}.attn_norm.weight", "model.language_model.layers.{d}.input_layernorm.weight", L, &.{h})
            else
                layer.attn.norms[1]; // a sliding layer's k and v share one attn_norm upload
            layer.attn.norms[j + 1] = norm;
        }
        layer.attn.norms[0] = if (config.isGlobal(i))
            try A.put(l, ck, hf, "model.llm.layers.{d}.q_input_norm.weight", "model.language_model.layers.{d}.q_input_layernorm.weight", L, &.{h})
        else
            layer.attn.norms[1];
        layer.attn_conv = try A.put(l, ck, hf, "model.llm.layers.{d}.attn_sconv.weight", "model.language_model.layers.{d}.post_attention_convolution.conv1d.weight", L, &.{ h, 1, config.conv_taps });
        layer.mlp_norm = try A.put(l, ck, hf, "model.llm.layers.{d}.mlp_norm.weight", "model.language_model.layers.{d}.post_attention_layernorm.weight", L, &.{h});
        layer.mlp_conv = try A.put(l, ck, hf, "model.llm.layers.{d}.mlp_sconv.weight", "model.language_model.layers.{d}.post_mlp_convolution.conv1d.weight", L, &.{ h, 1, config.conv_taps });
        layer.router = try A.put(l, ck, hf, "model.llm.layers.{d}.mlp.gate.weight", "model.language_model.layers.{d}.mlp.gate.weight", L, &.{ c.text.experts, h });
        layer.router_bias = if (hf)
            try l.tensor(ck, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", L, .f32, &.{c.text.experts})
        else
            try l.tensor(ck, "model.llm.layers.{d}.mlp.gate.bias", L, .f32, &.{c.text.experts});
        try l.experts(ck, c, p, i, layer);
        @memset(&layer.controllers, .{ .down = 0, .forget = 0, .gain = 0 });
        const lp = c.text.loop.?;
        if (i >= lp.core_start and i < lp.core_end) try controllers(l, ck, hf, &c.text, i, lp.gate_rank, &layer.controllers);
    }
    if (ck.unused() != 0) return error.UnusedCheckpointTensor;
}

test "splitMessageQueries maps [core, 4, h] qkvm slots into cross_qm (q, mlp) and cross_kv (k, v)" {
    const core_layers: usize = 2;
    const hidden: usize = 4;
    var src_vals: [core_layers * 4 * hidden]f32 = undefined;
    for (0..core_layers) |j| {
        for (0..4) |slot| {
            for (0..hidden) |d| {
                src_vals[(j * 4 + slot) * hidden + d] = @floatFromInt(j * 100 + slot * 10 + d);
            }
        }
    }
    var qm: [2 * core_layers * hidden]f32 = undefined;
    var kv: [2 * core_layers * hidden]f32 = undefined;
    splitMessageQueries(std.mem.sliceAsBytes(&src_vals), core_layers, hidden, std.mem.sliceAsBytes(&qm), std.mem.sliceAsBytes(&kv));

    // Layer 0: q (slot 0 -> 0..3), mlp (slot 3 -> 30..33), k (slot 1 -> 10..13), v (slot 2 -> 20..23)
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 2, 3 }, qm[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 30, 31, 32, 33 }, qm[4..8]);
    try std.testing.expectEqualSlices(f32, &.{ 10, 11, 12, 13 }, kv[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 20, 21, 22, 23 }, kv[4..8]);
    // Layer 1: q (100..103), mlp (130..133), k (110..113), v (120..123)
    try std.testing.expectEqualSlices(f32, &.{ 100, 101, 102, 103 }, qm[8..12]);
    try std.testing.expectEqualSlices(f32, &.{ 130, 131, 132, 133 }, qm[12..16]);
    try std.testing.expectEqualSlices(f32, &.{ 110, 111, 112, 113 }, kv[8..12]);
    try std.testing.expectEqualSlices(f32, &.{ 120, 121, 122, 123 }, kv[12..16]);
}

test "checkpointBytes includes HF model.language_model.* and lm_head.* with 4 MiB headroom while keeping model.llm.* exact" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Serving checkpoint: exact 256-aligned sum, no extra headroom.
    var srv_names: core.safetensors.Header = .empty;
    try srv_names.put(a, "model.llm.embed.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 4, 1, 1, 1 }, .begin = 0, .end = 32 });
    try srv_names.put(a, "model.visual.ignore", .{ .dtype = .bf16, .rank = 1, .shape = .{ 4, 1, 1, 1, 1 }, .begin = 32, .end = 40 });
    var srv_file: core.safetensors.File = undefined;
    srv_file.names = srv_names;
    var srv_ck: core.Checkpoint = .{ .gpa = std.testing.allocator, .io = undefined };
    defer srv_ck.files.deinit(std.testing.allocator);
    try srv_ck.files.append(std.testing.allocator, srv_file);
    try std.testing.expectEqual(@as(usize, 256), try checkpointBytes(&srv_ck));

    // HF checkpoint: includes model.language_model.* + lm_head.* + 4 MiB headroom.
    var hf_names: core.safetensors.Header = .empty;
    try hf_names.put(a, "model.language_model.embed_tokens.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 4, 1, 1, 1 }, .begin = 0, .end = 32 });
    try hf_names.put(a, "lm_head.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 4, 1, 1, 1 }, .begin = 32, .end = 64 });
    var hf_file: core.safetensors.File = undefined;
    hf_file.names = hf_names;
    var hf_ck: core.Checkpoint = .{ .gpa = std.testing.allocator, .io = undefined };
    defer hf_ck.files.deinit(std.testing.allocator);
    try hf_ck.files.append(std.testing.allocator, hf_file);
    try std.testing.expectEqual(@as(usize, 512 + 4 * 1024 * 1024), try checkpointBytes(&hf_ck));
}
