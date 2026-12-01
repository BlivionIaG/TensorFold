//! LFM3's launches on CUDA: the shared operators (linears, norms, QK rows, attention, gates), lfm3.cu's 7-tap conv.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

/// prefill_attention.cu's pattn_kernel<128, 8, 4, 8> over paged caches: eight 32-key slots, 32 rows a block.
const pattn_sym = "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
const pattn_smem: u32 = 8 * 32 * 16 * 16;
const pattn_rows = 32;
/// Positions a KV page holds (nemotron_attention.cu's PAGE and prefill_attention_rows.cuh's 512).
pub const page = 512;
/// Streams one shared-window attention launch takes (nemotron_attention.cu's MAXSEG).
pub const max_segs = 8;
/// The attention's softmax scale: head_dim^-0.5.
pub const scale: f32 = 1.0 / @sqrt(@as(f32, c.head_dim));

/// nemotron_attention.cu's AttnSegs: each stream's caches, position, page table and first row.
pub const AttnSegs = extern struct { kc: [max_segs]u64, vc: [max_segs]u64, meta: [max_segs]u64, pt: [max_segs]u64, ps: i64, row0: [max_segs]c_int, n: c_int };

const images = .{ "sample", "tree_round", "nemotron_attention", "lfm2", "lfm3", "inkling2_hi2" };

fn int(x: usize) c_int {
    return @intCast(x);
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

pub const Kernels = struct {
    mods: [images.len]cuda.Module,
    pattn_mod: ?cuda.Module = null,
    affine_mods: [4]?cuda.Module = .{ null, null, null, null },
    lane: ?cuda.qmmf.Lane = null,
    prompt16: ?cuda.nvfp4.Prompt = null,
    affine: ?cuda.qlinear.Affine4Kernels = null, // MLX 4-bit projections and the head
    pack: ?cuda.modelopt.Packer = null,
    draws: cuda.sample.Draws,
    round: cuda.tree_round.Kernels,
    embed: cuda.embed_rows.EmbedRows,
    norms: cuda.norms.Norms,
    qk: cuda.qk_rows.QkRows,
    act: cuda.act_rows.ActRows,
    win: ?cuda.window_attention.WindowAttention = null,
    pattn: ?Function = null,
    pattn_sm72: Function,
    pattn_wmma_sm72: Function,
    pattn_i8_sm72: Function,
    pattn_i8_wmma_sm72: Function,
    wattn_prefill_sm72: Function,
    wattn_decode_sm72: Function,
    kv_write: Function,
    kv_write_i8: Function,
    chunk: Function,
    decode_i8_chunk: Function,
    merge: Function,
    decode_i8_merge: Function,
    silu_mul: Function,
    conv: Function,
    commit: Function,
    // Fused W8A8 INT8 activation + quant & fast sm_72 GEMV/DB-GEMM kernels (lfm3)
    add_rms_quant_i8: Function,
    tap_copy: Function,
    silu_mul_quant_i8: Function,
    head_gate_quant_i8: Function,
    conv_7_quant_i8: Function,
    gemv_i8_m1: Function,
    gemv_i8_m24: Function,
    gemm_i8_m16_db: Function,
    gemm_i8_m64_db: Function,
    // DSpark drafter kernels (lfm3)
    dspark_kv_write: Function,
    dspark_kv_write_i8: Function,
    dspark_attn: Function,
    dspark_attn_batched: Function,
    dspark_attn_batched_i8: Function,
    dspark_markov_score_i8: Function,
    dspark_markov_score_bf16: Function,
    dspark_markov_finish: Function,
    // W8A8 INT8 Tensor Core & FP16 reference dense kernels (inkling2_hi2)
    quantize_i8: Function,
    gemv_i8: Function,
    gemm_i8_m16: Function,
    gemm_i8_m64: Function,
    gemv_f16: Function,
    gemm_f16_m16: Function,
    gemm_f16_m64: Function,
    router_bf16: Function,
    // Vision tower & multimodal projector kernels (lfm3)
    v_rms: Function,
    v_add: Function,
    v_conv3x3: Function,
    v_conv3x3_quant_i8: Function,
    v_qk_rope: Function,
    v_qk_rope_packed: Function,
    v_attn: Function,
    v_attn_packed: Function,
    v_layer_norm: Function,
    v_layer_norm_quant_i8: Function,
    v_layer_norm_merge4_quant_i8: Function,
    v_bias_gelu: Function,
    v_bias_gelu_quant_i8: Function,
    v_bias_add: Function,

    pub fn load(ctx: *const cuda.Context) !Kernels {
        const d = ctx.d;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        k.pattn_mod = null;
        k.pattn = null;
        k.affine_mods = .{ null, null, null, null };
        k.affine = null;
        k.lane = null;
        k.prompt16 = null;
        k.pack = null;
        k.win = null;
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        inline for (images, 0..) |name, i| {
            k.mods[i] = try cuda.Module.load(d, @field(cuda.kernels, name));
            loaded += 1;
        }
        errdefer k.unloadOptional();
        const m = &k.mods;
        k.draws = try cuda.sample.Draws.resolve(m[0]);
        k.round = try cuda.tree_round.Kernels.resolve(m[1]);
        k.kv_write = try m[2].function("tf_nemo_kv_write_segs");
        k.chunk = try m[2].function("tf_nemo_attn_chunk_segs");
        k.merge = try m[2].function("tf_nemo_attn_merge_segs");
        k.silu_mul = try m[3].function("tf_lfm2_silu_mul");
        k.conv = try m[4].function("tf_liquid_conv_7");
        k.commit = try m[4].function("tf_liquid_commit_7");
        k.pattn_sm72 = try m[4].function("tf_lfm3_full_prefill_sm72");
        k.pattn_wmma_sm72 = try m[4].function("tf_lfm3_full_prefill_wmma_sm72");
        k.pattn_i8_sm72 = try m[4].function("tf_lfm3_full_prefill_i8_sm72");
        k.pattn_i8_wmma_sm72 = try m[4].function("tf_lfm3_full_prefill_i8_wmma_sm72");
        k.kv_write_i8 = try m[4].function("tf_lfm3_kv_write_i8_segs");
        k.decode_i8_chunk = try m[4].function("tf_lfm3_full_decode_i8_chunk");
        k.decode_i8_merge = try m[4].function("tf_lfm3_full_decode_i8_merge");
        k.wattn_prefill_sm72 = try m[4].function("tf_lfm3_sliding_prefill_sm72");
        k.wattn_decode_sm72 = try m[4].function("tf_lfm3_sliding_decode_sm72");
        k.add_rms_quant_i8 = try m[4].function("tf_lfm3_add_rms_quant_i8");
        k.tap_copy = try m[4].function("tf_lfm3_tap_copy");
        k.silu_mul_quant_i8 = try m[4].function("tf_lfm3_silu_mul_quant_i8");
        k.head_gate_quant_i8 = try m[4].function("tf_lfm3_head_gate_quant_i8");
        k.conv_7_quant_i8 = try m[4].function("tf_lfm3_conv_7_quant_i8");
        k.gemv_i8_m1 = try m[4].function("tf_lfm3_gemv_i8_m1");
        k.gemv_i8_m24 = try m[4].function("tf_lfm3_gemv_i8_m24");
        k.gemm_i8_m16_db = try m[4].function("tf_lfm3_gemm_i8_m16_db");
        k.gemm_i8_m64_db = try m[4].function("tf_lfm3_gemm_i8_m64_db");
        k.dspark_kv_write = try m[4].function("tf_lfm3_dspark_kv_write");
        k.dspark_kv_write_i8 = try m[4].function("tf_lfm3_dspark_kv_write_i8");
        k.dspark_attn = try m[4].function("tf_lfm3_dspark_attn_sm72");
        k.dspark_attn_batched = try m[4].function("tf_lfm3_dspark_attn_batched_sm72");
        k.dspark_attn_batched_i8 = try m[4].function("tf_lfm3_dspark_attn_batched_i8_sm72");
        k.dspark_markov_score_i8 = try m[4].function("tf_lfm3_dspark_markov_score_i8");
        k.dspark_markov_score_bf16 = try m[4].function("tf_lfm3_dspark_markov_score_bf16");
        k.dspark_markov_finish = try m[4].function("tf_lfm3_dspark_markov_finish");
        k.v_rms = try m[4].function("tf_lfm3v_rms");
        k.v_add = try m[4].function("tf_lfm3v_add");
        k.v_conv3x3 = try m[4].function("tf_lfm3v_conv3x3");
        k.v_conv3x3_quant_i8 = try m[4].function("tf_lfm3v_conv3x3_quant_i8");
        k.v_qk_rope = try m[4].function("tf_lfm3v_qk_axial_rope");
        k.v_qk_rope_packed = try m[4].function("tf_lfm3v_qk_axial_rope_packed");
        k.v_attn = try m[4].function("tf_lfm3v_attention");
        k.v_attn_packed = try m[4].function("tf_lfm3v_attention_packed");
        k.v_layer_norm = try m[4].function("tf_lfm3v_layer_norm");
        k.v_layer_norm_quant_i8 = try m[4].function("tf_lfm3v_layer_norm_quant_i8");
        k.v_layer_norm_merge4_quant_i8 = try m[4].function("tf_lfm3v_layer_norm_merge4_quant_i8");
        k.v_bias_gelu = try m[4].function("tf_lfm3v_bias_gelu");
        k.v_bias_gelu_quant_i8 = try m[4].function("tf_lfm3v_bias_gelu_quant_i8");
        k.v_bias_add = try m[4].function("tf_lfm3v_bias_add");
        k.quantize_i8 = try m[5].function("tf_ink2_hi2_quantize_bf16_to_i8");
        k.gemv_i8 = try m[5].function("tf_ink2_hi2_dense_gemv_i8");
        k.gemm_i8_m16 = try m[5].function("tf_ink2_hi2_dense_gemm_i8_m16");
        k.gemm_i8_m64 = try m[5].function("tf_ink2_hi2_dense_gemm_i8_m64");
        k.gemv_f16 = try m[5].function("tf_ink2_hi2_dense_gemv_f16");
        k.gemm_f16_m16 = try m[5].function("tf_ink2_hi2_dense_gemm_f16_m16");
        k.gemm_f16_m64 = try m[5].function("tf_ink2_hi2_dense_gemm_f16_m64");
        k.router_bf16 = try m[5].function("tf_ink2_hi2_router_bf16");
        if (cuda.kernels.prefill_attention.len > 0) {
            k.pattn_mod = try cuda.Module.load(d, cuda.kernels.prefill_attention);
            k.pattn = try k.pattn_mod.?.function(pattn_sym);
            try k.pattn.?.allowDynamicShared(pattn_smem);
        }
        if (cuda.kernels.qmm_group.len > 0 and cuda.kernels.qmm_prefill.len > 0 and cuda.kernels.lane_gemv.len > 0 and cuda.kernels.affine4_pack.len > 0) {
            const aff_imgs = .{ cuda.kernels.qmm_group, cuda.kernels.qmm_prefill, cuda.kernels.lane_gemv, cuda.kernels.affine4_pack };
            inline for (aff_imgs, 0..) |img, i| k.affine_mods[i] = try cuda.Module.load(d, img);
            const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
            k.affine = try cuda.qlinear.Affine4Kernels.resolve(d, k.affine_mods[0].?, k.affine_mods[1].?, k.affine_mods[2].?, k.affine_mods[3].?, sms, try ctx.capability() == 121);
        }
        if (cuda.kernels.qmmf.len > 0) k.lane = try cuda.qmmf.Lane.load(d, (try ctx.capability()) / 10);
        if (cuda.kernels.prompt16.len > 0) k.prompt16 = try cuda.nvfp4.Prompt.load(d);
        if (cuda.kernels.modelopt_pack.len > 0) k.pack = try cuda.modelopt.Packer.load(d);
        k.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer k.embed.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.qk = try cuda.qk_rows.QkRows.load(d);
        errdefer k.qk.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        if (cuda.kernels.window_attention.len > 0 and cuda.kernels.window_rows.len > 0) {
            k.win = try cuda.window_attention.WindowAttention.load(d);
        }
        return k;
    }

    fn unloadOptional(k: *Kernels) void {
        if (k.win) |*w| w.unload();
        if (k.pack) |*p| p.unload();
        if (k.prompt16) |*p| p.unload();
        if (k.lane) |*l| l.unload();
        if (k.affine) |*a| a.deinit();
        for (&k.affine_mods) |*m_opt| if (m_opt.*) |*md| md.unload();
        if (k.pattn_mod) |*md| md.unload();
    }

    pub fn deinit(k: *Kernels) void {
        k.act.unload();
        k.qk.unload();
        k.norms.unload();
        k.embed.unload();
        k.unloadOptional();
        for (&k.mods) |*m| m.unload();
    }

    /// The lane for every row of a decode forward and the bf16 projections, prompt16 for an FP4 prompt chunk.
    pub fn linear(k: *const Kernels) !cuda.qlinear.Linear {
        const lane_p: *const cuda.qmmf.Lane = &(k.lane orelse return error.BuiltWithoutKernels);
        const prompt_p: *const cuda.nvfp4.Prompt = &(k.prompt16 orelse return error.BuiltWithoutKernels);
        const aff_p: *const cuda.qlinear.Affine4Kernels = &(k.affine orelse return error.BuiltWithoutKernels);
        return .{ .lane = lane_p, .nvfp4_prompt = prompt_p, .affine4 = aff_p };
    }

    fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
        const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
        try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem }, s, a);
    }

    /// Short conv over bcx [rows, 3 hidden]: each row's slot and offset; a slot's [6, hidden] state every `ss`.
    pub fn convRows(k: *const Kernels, s: Stream, bcx: u64, w: u64, state: u64, ss: usize, slot: u64, off: u64, y: u64, snap: ?u64, snap0: usize, rows: usize) !void {
        var a: Args = .{};
        for ([_]u64{ bcx, w, state, slot, off, y, snap orelse 0 }) |v| a.add(v);
        a.add(int(snap0));
        a.add(int(c.hidden));
        a.add(@as(i64, @intCast(ss)));
        try go(k.conv, s, .{ rows, c.hidden / 256, 1 }, 256, 0, &a);
    }

    /// Each stream k's conv states (every conv layer) set to its snapshot row rows[k] (int32; < 0: kept).
    pub fn commitRows(k: *const Kernels, s: Stream, state: u64, snap: u64, slots: u64, rows: u64, streams: usize, layers: usize, state_stride: usize, snap_stride: usize, ss: usize) !void {
        if (streams == 0) return;
        var a: Args = .{};
        for ([_]u64{ state, snap, slots, rows }) |v| a.add(v);
        a.add(int(c.hidden));
        a.add(@as(i64, @intCast(state_stride)));
        a.add(@as(i64, @intCast(snap_stride)));
        a.add(@as(i64, @intCast(ss)));
        try go(k.commit, s, .{ layers, streams, 1 }, 256, 0, &a);
    }

    /// out [rows, f] = bf16(bf16(silu(gate)) * up) from rows gate | up [rows, 2 f] (lfm2.cu, torch's points).
    pub fn siluMul(k: *const Kernels, s: Stream, g: u64, out: u64, rows: usize, f: usize) !void {
        var a: Args = .{};
        a.add(g);
        a.add(out);
        a.add(int(f));
        try go(k.silu_mul, s, .{ rows, (f + 255) / 256, 1 }, 256, 0, &a);
    }

    /// Rows k, v (kv [rows, 2 kv width]) into each stream's pages at its position on.
    pub fn kvWrite(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize) !void {
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(2 * c.kv_heads * c.head_dim));
        a.add(@as(c_int, 0));
        a.add(int(c.kv_heads * c.head_dim));
        try go(k.kv_write, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    /// Decode rows: q [rows, heads, 128] over each stream's pages in 512-key chunks, merged in order (xs: sums).
    pub fn attend(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, nch: usize, z: usize) !void {
        const h = c.query_heads;
        const hk = c.kv_heads;
        const g = h / hk;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ h * c.head_dim, h, hk, g, page, nch }) |v| a.add(int(v));
        a.add(scale);
        try go(k.chunk, s, .{ rows, hk, z }, 256, 0, &a);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
        for ([_]usize{ h, hk, g, page, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, hk, 1 }, 256, 0, &b);
    }

    /// A prompt chunk's rows at positions p0.. against its stream's pages (filled through them): out [rows, 16, 128].
    pub fn prompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, pt: u64, ps: usize) !void {
        if (k.pattn) |f| {
            const g = c.query_heads / c.kv_heads;
            var a: Args = .{};
            for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
            for ([_]usize{ p0, rows, c.query_heads, c.kv_heads, g }) |v| a.add(int(v));
            a.add(scale);
            a.add(pt);
            a.add(@as(i64, @intCast(ps)));
            return go(f, s, .{ (rows + pattn_rows - 1) / pattn_rows, c.kv_heads * (g / 4), 1 }, 256, pattn_smem, &a);
        }
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        a.add(int(p0));
        a.add(int(rows));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        if (rows >= 4) {
            return go(k.pattn_wmma_sm72, s, .{ c.kv_heads, (rows + 15) / 16, 1 }, 128, 0, &a);
        }
        try go(k.pattn_sm72, s, .{ c.kv_heads, (rows + 1) / 2, 1 }, 256, 0, &a);
    }

    pub fn kvWriteI8(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(rows));
        try go(k.kv_write_i8, s, .{ rows, 2 * c.kv_heads, 1 }, 32, 0, &a);
    }

    pub fn promptI8(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, pt: u64, ps_bytes: usize) !void {
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        a.add(int(p0));
        a.add(int(rows));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps_bytes)));
        if (rows >= 4) {
            return go(k.pattn_i8_wmma_sm72, s, .{ c.kv_heads, (rows + 15) / 16, 1 }, 128, 0, &a);
        }
        try go(k.pattn_i8_sm72, s, .{ c.kv_heads, (rows + 1) / 2, 1 }, 256, 0, &a);
    }

    pub fn attendI8(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, rows: usize, n_splits: usize) !void {
        if (rows == 0) return;
        const splits = @max(@as(usize, 1), n_splits);
        var a: Args = .{};
        a.add(sg);
        for ([_]u64{ q, po, pm, pl, if (splits == 1) out else 0 }) |v| a.add(v);
        a.add(int(splits));
        a.add(scale);
        try go(k.decode_i8_chunk, s, .{ rows, c.kv_heads, splits }, 128, 0, &a);
        if (splits > 1) {
            var b: Args = .{};
            for ([_]u64{ po, pm, pl, out }) |v| b.add(v);
            b.add(int(splits));
            try go(k.decode_i8_merge, s, .{ rows, c.query_heads, 1 }, 128, 0, &b);
        }
    }

    pub fn slidingPrompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, ring_len: usize) !void {
        if (k.win) |w| {
            const win_cfg: cuda.window_attention.Window = .{ .h = c.query_heads, .hk = c.kv_heads, .d = c.head_dim, .win = c.sliding_window, .ring = ring_len, .scale = scale };
            return w.prompt(s, q, kc, vc, out, p0, rows, win_cfg);
        }
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        a.add(int(p0));
        a.add(int(rows));
        a.add(int(c.sliding_window));
        a.add(int(ring_len));
        a.add(scale);
        try go(k.wattn_prefill_sm72, s, .{ c.kv_heads, (rows + 1) / 2, 1 }, 256, 0, &a);
    }

    pub fn slidingDecode(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, pos: u64, slot: u64, rows: usize, ring_len: usize) !void {
        if (k.win) |w| {
            const win_cfg: cuda.window_attention.Window = .{ .h = c.query_heads, .hk = c.kv_heads, .d = c.head_dim, .win = c.sliding_window, .ring = ring_len, .scale = scale };
            return w.decode(s, q, kc, vc, out, pos, slot, win_cfg, 0, rows);
        }
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out, pos, slot }) |v| a.add(v);
        a.add(int(c.sliding_window));
        a.add(int(ring_len));
        a.add(scale);
        try go(k.wattn_decode_sm72, s, .{ rows, c.kv_heads, 1 }, 128, 0, &a);
    }

    pub fn addRmsQuantI8(
        k: *const Kernels,
        s: Stream,
        r: ?u64,
        h: ?u64,
        post_w: ?u64,
        norm_w: u64,
        out_bf16: ?u64,
        out_i8: ?u64,
        out_scale: ?u64,
        tap_dst: ?u64,
        tap_stride_elems: usize,
        tap_col_off: usize,
        rows: usize,
        d_width: usize,
        eps: f32,
    ) !void {
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ r orelse 0, h orelse 0, post_w orelse 0, norm_w, out_bf16 orelse 0, out_i8 orelse 0, out_scale orelse 0, tap_dst orelse 0 }) |v| a.add(v);
        a.add(int(tap_stride_elems));
        a.add(int(tap_col_off));
        a.add(int(rows));
        a.add(int(d_width));
        a.add(eps);
        try go(k.add_rms_quant_i8, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn tapCopy(k: *const Kernels, s: Stream, h: u64, tap_dst: u64, rows: usize, d_width: usize, n_taps: usize, slot: usize) !void {
        if (rows == 0) return;
        var a: Args = .{};
        a.add(h);
        a.add(tap_dst);
        a.add(int(rows));
        a.add(int(d_width));
        a.add(int(n_taps));
        a.add(int(slot));
        try go(k.tap_copy, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn siluMulQuantI8(k: *const Kernels, s: Stream, gate_up: u64, scratch: u64, rows: usize, f_width: usize) !void {
        if (rows == 0) return;
        const out_i8 = scratch;
        const out_scale = scratch + align256(rows * f_width);
        var a: Args = .{};
        for ([_]u64{ gate_up, out_i8, out_scale }) |v| a.add(v);
        a.add(int(rows));
        a.add(int(f_width));
        try go(k.silu_mul_quant_i8, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn headGateQuantI8(k: *const Kernels, s: Stream, att: u64, gate: u64, gate_ld: usize, scratch: u64, rows: usize, heads: usize, head_dim: usize) !void {
        if (rows == 0) return;
        const out_i8 = scratch;
        const out_scale = scratch + align256(rows * heads * head_dim);
        var a: Args = .{};
        a.add(att);
        a.add(gate);
        a.add(int(gate_ld));
        a.add(out_i8);
        a.add(out_scale);
        a.add(int(rows));
        a.add(int(heads));
        a.add(int(head_dim));
        try go(k.head_gate_quant_i8, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn conv7QuantI8(k: *const Kernels, s: Stream, bcx: u64, wc: u64, state: u64, slot: u64, off: u64, snap_ptr: ?u64, snap0: usize, scratch: u64, ss: usize, rows: usize) !void {
        if (rows == 0) return;
        const out_i8 = scratch;
        const out_scale = scratch + align256(rows * c.hidden);
        var a: Args = .{};
        for ([_]u64{ bcx, wc, state, slot, off, snap_ptr orelse 0 }) |v| a.add(v);
        a.add(int(snap0));
        a.add(out_i8);
        a.add(out_scale);
        a.add(int(c.hidden));
        a.add(@as(i64, @intCast(ss)));
        try go(k.conv_7_quant_i8, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn quantizeBf16ToI8(k: *const Kernels, s: Stream, src_bf16: u64, dst_i8: u64, dst_scale: u64, rows: usize, cols: usize) !void {
        var a: Args = .{};
        for ([_]u64{ src_bf16, dst_i8, dst_scale }) |v| a.add(v);
        a.add(int(rows));
        a.add(int(cols));
        try go(k.quantize_i8, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn quantizeAct(k: *const Kernels, s: Stream, x_bf16: u64, scratch: u64, rows: usize, k_dim: usize) !void {
        try k.quantizeBf16ToI8(s, x_bf16, scratch, scratch + align256(rows * k_dim), rows, k_dim);
    }

    pub fn denseGemmI8Rows(k: *const Kernels, s: Stream, x_i8: u64, x_scale: u64, w_i8: u64, w_scale: u64, out: u64, rows: usize, n: usize, k_dim: usize) !void {
        if (rows == 0) return;
        if (rows == 1 and k_dim % 256 == 0 and k_dim <= 8192) {
            var a: Args = .{};
            for ([_]u64{ x_i8, x_scale, w_i8, w_scale, out }) |v| a.add(v);
            a.add(int(n));
            a.add(int(k_dim));
            try go(k.gemv_i8_m1, s, .{ (n + 31) / 32, 1, 1 }, 256, 0, &a);
            return;
        }
        if (rows >= 2 and rows <= 4 and k_dim % 16 == 0) {
            var a: Args = .{};
            for ([_]u64{ x_i8, x_scale, w_i8, w_scale, out }) |v| a.add(v);
            a.add(int(rows));
            a.add(int(n));
            a.add(int(k_dim));
            try go(k.gemv_i8_m24, s, .{ (n + 7) / 8, 1, 1 }, 256, 0, &a);
            return;
        }
        if (rows <= 4) {
            var a: Args = .{};
            for ([_]u64{ x_i8, x_scale, w_i8, w_scale, out }) |v| a.add(v);
            for ([_]c_int{ int(rows), int(n), int(k_dim), 1, 0 }) |v| a.add(v);
            const smem: u32 = if (k_dim % 16 == 0 and rows * k_dim <= 24576) @intCast(rows * k_dim) else 0;
            try go(k.gemv_i8, s, .{ (n + 7) / 8, 1, 1 }, 256, smem, &a);
            return;
        }
        var a: Args = .{};
        for ([_]u64{ x_i8, x_scale, w_i8, w_scale, out }) |v| a.add(v);
        a.add(int(rows));
        a.add(int(n));
        a.add(int(k_dim));
        if (rows <= 32) {
            try go(k.gemm_i8_m16_db, s, .{ (n + 63) / 64, (rows + 15) / 16, 1 }, 128, 0, &a);
        } else {
            try go(k.gemm_i8_m64_db, s, .{ (n + 63) / 64, (rows + 63) / 64, 1 }, 128, 0, &a);
        }
    }

    pub fn denseGemmI8PreQuantized(k: *const Kernels, s: Stream, w_i8: u64, w_scale: u64, out: u64, scratch: u64, rows: usize, n: usize, k_dim: usize) !void {
        const x_i8 = scratch;
        const x_scale = scratch + align256(rows * k_dim);
        try k.denseGemmI8Rows(s, x_i8, x_scale, w_i8, w_scale, out, rows, n, k_dim);
    }

    pub fn denseGemmI8(k: *const Kernels, s: Stream, x_bf16: u64, w_i8: u64, w_scale: u64, out: u64, scratch: u64, rows: usize, n: usize, k_dim: usize) !void {
        try k.quantizeAct(s, x_bf16, scratch, rows, k_dim);
        try k.denseGemmI8PreQuantized(s, w_i8, w_scale, out, scratch, rows, n, k_dim);
    }

    pub fn denseGemmF16(k: *const Kernels, s: Stream, x_bf16: u64, w_bf16: u64, out: u64, rows: usize, n: usize, k_dim: usize) !void {
        if (rows == 0) return;
        if (n <= 32 and k_dim % 8 == 0 and k_dim * 2 <= 32768) {
            const step = @min(@as(usize, 8), 32768 / (k_dim * 2));
            var at: usize = 0;
            while (at < rows) : (at += step) {
                const cur = @min(step, rows - at);
                var a: Args = .{};
                for ([_]u64{ x_bf16 + at * k_dim * 2, w_bf16, out + at * n * 2 }) |v| a.add(v);
                for ([_]c_int{ int(cur), int(n), int(k_dim), 1, 0 }) |v| a.add(v);
                try go(k.router_bf16, s, .{ (n + 3) / 4, 1, 1 }, 128, @intCast(cur * k_dim * 2), &a);
            }
            return;
        }
        var a: Args = .{};
        for ([_]u64{ x_bf16, w_bf16, out }) |v| a.add(v);
        for ([_]c_int{ int(rows), int(n), int(k_dim), 1, 0 }) |v| a.add(v);
        if (rows <= 8) {
            if (k_dim % 8 == 0 and rows * k_dim * 2 <= 32768) {
                try go(k.router_bf16, s, .{ (n + 3) / 4, 1, 1 }, 128, @intCast(rows * k_dim * 2), &a);
            } else {
                try go(k.gemv_f16, s, .{ (n + 7) / 8, 1, 1 }, 256, 0, &a);
            }
        } else if (rows <= 32) {
            try go(k.gemm_f16_m16, s, .{ (n + 63) / 64, (rows + 15) / 16, 1 }, 128, 0, &a);
        } else {
            try go(k.gemm_f16_m64, s, .{ (n + 63) / 64, (rows + 63) / 64, 1 }, 128, 0, &a);
        }
    }

    pub fn dsparkKvWrite(k: *const Kernels, s: Stream, kv_in: u64, kc: u64, vc: u64, start_pos: usize, rows: usize, ring_len: usize) !void {
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ kv_in, kc, vc }) |v| a.add(v);
        a.add(int(start_pos));
        a.add(int(rows));
        a.add(int(ring_len));
        try go(k.dspark_kv_write, s, .{ rows, 1, 1 }, 64, 0, &a);
    }

    pub fn dsparkKvWriteI8(k: *const Kernels, s: Stream, kv_in: u64, kc: u64, vc: u64, start_pos: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ kv_in, kc, vc }) |v| a.add(v);
        a.add(int(start_pos));
        a.add(int(rows));
        try go(k.dspark_kv_write_i8, s, .{ rows, 2 * c.kv_heads, 1 }, 32, 0, &a);
    }

    pub fn dsparkAttnBatched(
        k: *const Kernels,
        s: Stream,
        q: u64,
        kc_ptrs: u64,
        vc_ptrs: u64,
        k_blk: u64,
        v_blk: u64,
        out: u64,
        anchor_pos_arr: u64,
        start_pos_arr: u64,
        blk_kv_stride: usize,
        block_size: usize,
        n_streams: usize,
        win: usize,
        ring_len: usize,
        is_causal: bool,
        kv_i8: bool,
    ) !void {
        var a: Args = .{};
        for ([_]u64{ q, kc_ptrs, vc_ptrs, k_blk, v_blk, out, anchor_pos_arr, start_pos_arr }) |v| a.add(v);
        a.add(int(blk_kv_stride));
        a.add(int(block_size));
        a.add(int(win));
        a.add(int(ring_len));
        a.add(@as(c_int, @intFromBool(is_causal)));
        a.add(scale);
        const fn_ptr = if (kv_i8) k.dspark_attn_batched_i8 else k.dspark_attn_batched;
        try go(fn_ptr, s, .{ c.kv_heads, block_size, n_streams }, 128, 0, &a);
    }

    pub fn dsparkAttn(
        k: *const Kernels,
        s: Stream,
        q: u64,
        kc_base: u64,
        vc_base: u64,
        k_blk: u64,
        v_blk: u64,
        out: u64,
        blk_kv_stride: usize,
        anchor_pos: usize,
        block_size: usize,
        win: usize,
        ring_len: usize,
        is_causal: bool,
    ) !void {
        var a: Args = .{};
        for ([_]u64{ q, kc_base, vc_base, k_blk, v_blk, out }) |v| a.add(v);
        a.add(int(blk_kv_stride));
        a.add(int(anchor_pos));
        a.add(int(block_size));
        a.add(int(win));
        a.add(int(ring_len));
        a.add(@as(c_int, @intFromBool(is_causal)));
        a.add(scale);
        try go(k.dspark_attn, s, .{ c.kv_heads, block_size, 1 }, 128, 0, &a);
    }

    pub fn dsparkMarkovScoreI8(
        k: *const Kernels,
        s: Stream,
        base_logits: u64,
        w2_i8: u64,
        w2_scale: u64,
        w1_bf16: u64,
        walk_ids: u64,
        step: usize,
        vocab: usize,
        rank: usize,
        part_val: u64,
        part_id: u64,
        n_streams: usize,
        block_size: usize,
        walk_stride: usize,
    ) !void {
        var a: Args = .{};
        for ([_]u64{ base_logits, w2_i8, w2_scale, w1_bf16, walk_ids }) |v| a.add(v);
        a.add(int(step));
        a.add(int(vocab));
        a.add(int(rank));
        a.add(part_val);
        a.add(part_id);
        a.add(int(block_size));
        a.add(int(walk_stride));
        try go(k.dspark_markov_score_i8, s, .{ 128, n_streams, 1 }, 256, 0, &a);
    }

    pub fn dsparkMarkovScoreBf16(
        k: *const Kernels,
        s: Stream,
        base_logits: u64,
        w2_bf16: u64,
        w1_bf16: u64,
        walk_ids: u64,
        step: usize,
        vocab: usize,
        rank: usize,
        part_val: u64,
        part_id: u64,
        n_streams: usize,
        block_size: usize,
        walk_stride: usize,
    ) !void {
        var a: Args = .{};
        for ([_]u64{ base_logits, w2_bf16, w1_bf16, walk_ids }) |v| a.add(v);
        a.add(int(step));
        a.add(int(vocab));
        a.add(int(rank));
        a.add(part_val);
        a.add(part_id);
        a.add(int(block_size));
        a.add(int(walk_stride));
        try go(k.dspark_markov_score_bf16, s, .{ 128, n_streams, 1 }, 256, 0, &a);
    }

    pub fn dsparkMarkovFinish(
        k: *const Kernels,
        s: Stream,
        part_val: u64,
        part_id: u64,
        n_parts: usize,
        d2t: u64,
        h_out_row: u64,
        w1_bf16: u64,
        conf_w: u64,
        conf_b: f32,
        walk_ids: u64,
        out_probs: ?u64,
        step: usize,
        hidden: usize,
        rank: usize,
        n_streams: usize,
        block_size: usize,
        walk_stride: usize,
        prob_stride: usize,
    ) !void {
        var a: Args = .{};
        for ([_]u64{ part_val, part_id }) |v| a.add(v);
        a.add(int(n_parts));
        for ([_]u64{ d2t, h_out_row, w1_bf16, conf_w }) |v| a.add(v);
        a.add(conf_b);
        a.add(walk_ids);
        a.add(out_probs orelse 0);
        a.add(int(step));
        a.add(int(hidden));
        a.add(int(rank));
        a.add(int(block_size));
        a.add(int(walk_stride));
        a.add(int(prob_stride));
        try go(k.dspark_markov_finish, s, .{ n_streams, 1, 1 }, 128, 0, &a);
    }

    pub fn visionRms(k: *const Kernels, s: Stream, x: u64, w: u64, y: u64, rows: usize) !void {
        var a: Args = .{};
        for ([_]u64{ x, w, y }) |v| a.add(v);
        a.add(int(rows));
        try go(k.v_rms, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn visionAdd(k: *const Kernels, s: Stream, branch: u64, resid: u64, count: usize) !void {
        var a: Args = .{};
        a.add(branch);
        a.add(resid);
        a.add(int(count));
        try go(k.v_add, s, .{ (count + 255) / 256, 1, 1 }, 256, 0, &a);
    }

    pub fn visionConv3x3(k: *const Kernels, s: Stream, bcx: u64, spatial_w: u64, y: u64, gh: u32, gw: u32, patches: usize) !void {
        var a: Args = .{};
        for ([_]u64{ bcx, spatial_w, y }) |v| a.add(v);
        a.add(gh);
        a.add(gw);
        try go(k.v_conv3x3, s, .{ 1024 / 256, patches, 1 }, 256, 0, &a);
    }

    pub fn visionConv3x3QuantI8(k: *const Kernels, s: Stream, bcx: u64, spatial_w: u64, scratch: u64, gh: u32, gw: u32, patches: usize) !void {
        if (patches == 0) return;
        const out_i8 = scratch;
        const out_scale = scratch + align256(patches * 1024);
        var a: Args = .{};
        for ([_]u64{ bcx, spatial_w, out_i8, out_scale }) |v| a.add(v);
        a.add(gh);
        a.add(gw);
        try go(k.v_conv3x3_quant_i8, s, .{ patches, 1, 1 }, 256, 0, &a);
    }

    pub fn visionQkRope(k: *const Kernels, s: Stream, q: u64, k_buf: u64, q_norm: u64, k_norm: u64, gw: u32, patches: usize) !void {
        var a: Args = .{};
        for ([_]u64{ q, k_buf, q_norm, k_norm }) |v| a.add(v);
        a.add(gw);
        try go(k.v_qk_rope, s, .{ 24, patches, 1 }, 32, 0, &a);
    }

    pub fn visionQkRopePacked(k: *const Kernels, s: Stream, qkv: u64, q_norm: u64, k_norm: u64, gw: u32, patches: usize) !void {
        if (patches == 0) return;
        var a: Args = .{};
        for ([_]u64{ qkv, q_norm, k_norm }) |v| a.add(v);
        a.add(gw);
        try go(k.v_qk_rope_packed, s, .{ 24, patches, 1 }, 32, 0, &a);
    }

    pub fn visionAttention(k: *const Kernels, s: Stream, q: u64, k_buf: u64, v_buf: u64, y: u64, patches: u32) !void {
        var a: Args = .{};
        for ([_]u64{ q, k_buf, v_buf, y }) |v| a.add(v);
        a.add(patches);
        try go(k.v_attn, s, .{ 8, (@as(usize, patches) + 3) / 4, 1 }, 256, 0, &a);
    }

    pub fn visionAttentionPacked(k: *const Kernels, s: Stream, qkv: u64, y: u64, patches: u32) !void {
        if (patches == 0) return;
        var a: Args = .{};
        a.add(qkv);
        a.add(y);
        a.add(patches);
        try go(k.v_attn_packed, s, .{ 8, (@as(usize, patches) + 3) / 4, 1 }, 256, 0, &a);
    }

    pub fn visionLayerNorm(k: *const Kernels, s: Stream, x: u64, w: u64, b: u64, y: u64, rows: usize) !void {
        var a: Args = .{};
        for ([_]u64{ x, w, b, y }) |v| a.add(v);
        a.add(int(rows));
        try go(k.v_layer_norm, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn visionLayerNormQuantI8(k: *const Kernels, s: Stream, x: u64, w: u64, b: u64, scratch: u64, rows: usize) !void {
        const out_i8 = scratch;
        const out_scale = scratch + align256(rows * 1024);
        var a: Args = .{};
        for ([_]u64{ x, w, b, out_i8, out_scale }) |v| a.add(v);
        a.add(int(rows));
        try go(k.v_layer_norm_quant_i8, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn visionLayerNormMerge4QuantI8(k: *const Kernels, s: Stream, h: u64, r_opt: ?u64, w: u64, b: u64, scratch: u64, tokens: usize) !void {
        if (tokens == 0) return;
        const out_i8 = scratch;
        const out_scale = scratch + align256(tokens * 4096);
        var a: Args = .{};
        for ([_]u64{ h, r_opt orelse 0, w, b, out_i8, out_scale }) |v| a.add(v);
        a.add(int(tokens));
        try go(k.v_layer_norm_merge4_quant_i8, s, .{ tokens, 1, 1 }, 256, 0, &a);
    }

    pub fn visionBiasGelu(k: *const Kernels, s: Stream, x: u64, b: u64, rows: usize, cols: usize) !void {
        var a: Args = .{};
        a.add(x);
        a.add(b);
        a.add(int(rows));
        a.add(int(cols));
        try go(k.v_bias_gelu, s, .{ (rows * cols + 255) / 256, 1, 1 }, 256, 0, &a);
    }

    pub fn visionBiasGeluQuantI8(k: *const Kernels, s: Stream, x: u64, b: u64, scratch: u64, rows: usize, cols: usize) !void {
        const out_i8 = scratch;
        const out_scale = scratch + align256(rows * cols);
        var a: Args = .{};
        for ([_]u64{ x, b, out_i8, out_scale }) |v| a.add(v);
        a.add(int(rows));
        a.add(int(cols));
        try go(k.v_bias_gelu_quant_i8, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn visionBiasAdd(k: *const Kernels, s: Stream, x: u64, b: u64, rows: usize, cols: usize) !void {
        var a: Args = .{};
        a.add(x);
        a.add(b);
        a.add(int(rows));
        a.add(int(cols));
        try go(k.v_bias_add, s, .{ (rows * cols + 255) / 256, 1, 1 }, 256, 0, &a);
    }
};

test "the attention launches' geometry: 4 query heads a KV head, a pattn block's 4 heads, head 128" {
    try std.testing.expectEqual(@as(usize, 4), c.query_heads / c.kv_heads);
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs)); // nemotron_attention.cu's struct, padded to 8
    try std.testing.expectEqual(@as(u32, 65536), pattn_smem); // lfm3_cuda_records.zig's dynamic bytes
    try std.testing.expectEqual(@as(usize, 0), c.hidden % 256); // the conv's channel blocks
}
