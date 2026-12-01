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
    wattn_prefill_sm72: Function,
    wattn_decode_sm72: Function,
    kv_write: Function,
    chunk: Function,
    merge: Function,
    silu_mul: Function,
    conv: Function,
    commit: Function,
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
    v_qk_rope: Function,
    v_attn: Function,
    v_layer_norm: Function,
    v_bias_gelu: Function,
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
        k.wattn_prefill_sm72 = try m[4].function("tf_lfm3_sliding_prefill_sm72");
        k.wattn_decode_sm72 = try m[4].function("tf_lfm3_sliding_decode_sm72");
        k.v_rms = try m[4].function("tf_lfm3v_rms");
        k.v_add = try m[4].function("tf_lfm3v_add");
        k.v_conv3x3 = try m[4].function("tf_lfm3v_conv3x3");
        k.v_qk_rope = try m[4].function("tf_lfm3v_qk_axial_rope");
        k.v_attn = try m[4].function("tf_lfm3v_attention");
        k.v_layer_norm = try m[4].function("tf_lfm3v_layer_norm");
        k.v_bias_gelu = try m[4].function("tf_lfm3v_bias_gelu");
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
        try go(k.pattn_sm72, s, .{ c.query_heads, (rows + 3) / 4, 1 }, 128, 0, &a);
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
        try go(k.wattn_prefill_sm72, s, .{ c.query_heads, (rows + 3) / 4, 1 }, 128, 0, &a);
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
        try go(k.wattn_decode_sm72, s, .{ rows, c.query_heads, 1 }, 128, 0, &a);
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

    pub fn denseGemmI8PreQuantized(k: *const Kernels, s: Stream, w_i8: u64, w_scale: u64, out: u64, scratch: u64, rows: usize, n: usize, k_dim: usize) !void {
        const x_i8 = scratch;
        const x_scale = scratch + align256(rows * k_dim);
        var a: Args = .{};
        for ([_]u64{ x_i8, x_scale, w_i8, w_scale, out }) |v| a.add(v);
        for ([_]c_int{ int(rows), int(n), int(k_dim), 1, 0 }) |v| a.add(v);
        if (rows <= 8) {
            const smem: u32 = if (k_dim % 16 == 0 and rows * k_dim <= 24576) @intCast(rows * k_dim) else 0;
            try go(k.gemv_i8, s, .{ (n + 7) / 8, 1, 1 }, 256, smem, &a);
        } else if (rows <= 32) {
            try go(k.gemm_i8_m16, s, .{ (n + 63) / 64, (rows + 15) / 16, 1 }, 128, 0, &a);
        } else {
            try go(k.gemm_i8_m64, s, .{ (n + 63) / 64, (rows + 63) / 64, 1 }, 128, 0, &a);
        }
    }

    pub fn denseGemmI8(k: *const Kernels, s: Stream, x_bf16: u64, w_i8: u64, w_scale: u64, out: u64, scratch: u64, rows: usize, n: usize, k_dim: usize) !void {
        try k.quantizeAct(s, x_bf16, scratch, rows, k_dim);
        try k.denseGemmI8PreQuantized(s, w_i8, w_scale, out, scratch, rows, n, k_dim);
    }

    pub fn denseGemmF16(k: *const Kernels, s: Stream, x_bf16: u64, w_bf16: u64, out: u64, rows: usize, n: usize, k_dim: usize) !void {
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

    pub fn visionQkRope(k: *const Kernels, s: Stream, q: u64, k_buf: u64, q_norm: u64, k_norm: u64, gw: u32, patches: usize) !void {
        var a: Args = .{};
        for ([_]u64{ q, k_buf, q_norm, k_norm }) |v| a.add(v);
        a.add(gw);
        try go(k.v_qk_rope, s, .{ 24, patches, 1 }, 32, 0, &a);
    }

    pub fn visionAttention(k: *const Kernels, s: Stream, q: u64, k_buf: u64, v_buf: u64, y: u64, patches: u32) !void {
        var a: Args = .{};
        for ([_]u64{ q, k_buf, v_buf, y }) |v| a.add(v);
        a.add(patches);
        try go(k.v_attn, s, .{ 16, (@as(usize, patches) + 3) / 4, 1 }, 128, 0, &a);
    }

    pub fn visionLayerNorm(k: *const Kernels, s: Stream, x: u64, w: u64, b: u64, y: u64, rows: usize) !void {
        var a: Args = .{};
        for ([_]u64{ x, w, b, y }) |v| a.add(v);
        a.add(int(rows));
        try go(k.v_layer_norm, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    pub fn visionBiasGelu(k: *const Kernels, s: Stream, x: u64, b: u64, rows: usize, cols: usize) !void {
        var a: Args = .{};
        a.add(x);
        a.add(b);
        a.add(int(rows));
        a.add(int(cols));
        try go(k.v_bias_gelu, s, .{ (rows * cols + 255) / 256, 1, 1 }, 256, 0, &a);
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
