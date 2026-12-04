//! HI2 v4.1 MoE and Inkling 2 Mini dense projection runtime (CUDA sm_72+ / sm_80+).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const Mode = enum(u8) { int8, fp16 };

pub const Stack = struct {
    codes: u64,
    code_off: u64,
    part_off: u64,
    row_nbits: u64,
    row_scale: u64,
    col_scale: u64,
    cb3_f16: u64,
    cb4_f16: u64,
    cb3_i8: u64,
    cb4_i8: u64,
    cb3_scale: u64,
    cb4_scale: u64,
    n_experts: u32,
    n_parts: u32,
    n_rows: u32, // rows_per_part (e.g. 1152 for gate_up, 2304 for down)
    k: u32,
};

pub const Layer = struct {
    gate_up: Stack,
    down: Stack,
};

pub const DenseInt8 = struct {
    w_i8: u64,
    scale_f32: u64,
    rows: u32,
    cols: u32,
};

pub const DenseInt4 = struct {
    w_i4: u64,
    scale_f16: u64,
    rows: u32,
    cols: u32,
};

pub const DenseInt4Asym = struct {
    w_i4: u64,
    sz_f16: u64,
    rows: u32,
    cols: u32,
};

pub const DenseTarget = struct {
    w_i8: DenseInt8,
    out: u64,
    n: usize,
    x_row: i32 = 0,
};

pub const DenseTargetI4Asym = struct {
    w_i4: DenseInt4Asym,
    out: u64,
    n: usize,
    x_row: i32 = 0,
};

pub const CombineConvArgs = struct {
    state: u64,
    conv_w: u64,
    resid: u64,
    hist: u64,
};

/// C-ABI mirror of hi2::MultiDenseArgs in hi2_sm72.cu.
pub const MultiDenseArgs = extern struct {
    w: [5]u64 = .{ 0, 0, 0, 0, 0 },
    w_scale: [5]u64 = .{ 0, 0, 0, 0, 0 },
    out: [5]u64 = .{ 0, 0, 0, 0, 0 },
    n: [5]i32 = .{ 0, 0, 0, 0, 0 },
    cum_blocks: [6]i32 = .{ 0, 0, 0, 0, 0, 0 },
    x_row: [5]i32 = .{ 0, 0, 0, 0, 0 },
    n_mats: i32 = 0,
    k: i32 = 0,
    rows: i32 = 1,
};

/// C-ABI mirror of hi2::Hi2Stack in hi2_sm72.cu.
const DeviceStack = extern struct {
    codes: u64,
    code_off: u64,
    part_off: u64,
    row_nbits: u64,
    row_scale: u64,
    col_scale: u64,
    cb3_f16: u64,
    cb4_f16: u64,
    cb3_i8: u64,
    cb4_i8: u64,
    cb3_scale: u64,
    cb4_scale: u64,
    n_experts: u32,
    n_parts: u32,
    n_rows: u32,
    k: u32,

    fn from(s: Stack) DeviceStack {
        return .{
            .codes = s.codes,
            .code_off = s.code_off,
            .part_off = s.part_off,
            .row_nbits = s.row_nbits,
            .row_scale = s.row_scale,
            .col_scale = s.col_scale,
            .cb3_f16 = s.cb3_f16,
            .cb4_f16 = s.cb4_f16,
            .cb3_i8 = s.cb3_i8,
            .cb4_i8 = s.cb4_i8,
            .cb3_scale = s.cb3_scale,
            .cb4_scale = s.cb4_scale,
            .n_experts = s.n_experts,
            .n_parts = s.n_parts,
            .n_rows = s.n_rows,
            .k = s.k,
        };
    }
};

pub const Kernels = struct {
    mod: cuda.Module,
    moe_plan: cuda.Function,
    moe_prep_i8: cuda.Function,
    moe_prep_f16: cuda.Function,
    moe_gu_decode_i8: cuda.Function,
    moe_down_decode_i8: cuda.Function,
    moe_gu_decode_f16: cuda.Function,
    moe_down_decode_f16: cuda.Function,
    moe_gu_prefill_i8: cuda.Function,
    moe_down_prefill_i8: cuda.Function,
    moe_gu_prefill_f16: cuda.Function,
    moe_down_prefill_f16: cuda.Function,
    moe_combine: cuda.Function,
    quantize_bf16_to_i8: cuda.Function,
    dense_gemv_i8: cuda.Function,
    dense_gemv_f16: cuda.Function,
    dense_gemm_i8_m16: cuda.Function,
    dense_gemm_i8_m64: cuda.Function,
    dense_gemm_f16_m16: cuda.Function,
    dense_gemm_f16_m64: cuda.Function,
    moe_gu_decode_i8_m1: ?cuda.Function = null,
    moe_down_decode_i8_m1: ?cuda.Function = null,
    moe_gu_decode_i8_m4: ?cuda.Function = null,
    moe_down_decode_i8_m4: ?cuda.Function = null,
    moe_gu_prefill_i8_m64: ?cuda.Function = null,
    moe_down_prefill_i8_m64: ?cuda.Function = null,
    moe_gu_prefill_f16_m64: ?cuda.Function = null,
    moe_down_prefill_f16_m64: ?cuda.Function = null,
    dense_gemv_i8_multi: ?cuda.Function = null,
    quantize_bf16_to_i4_g128: ?cuda.Function = null,
    dense_gemv_i4_g128: ?cuda.Function = null,
    repack_3bit: ?cuda.Function = null,
    moe_combine_conv: ?cuda.Function = null,
    quantize_bf16_to_i4_g64_asym: ?cuda.Function = null,
    dense_gemv_i4_g64_asym: ?cuda.Function = null,
    dense_gemv_i4_g64_asym_multi: ?cuda.Function = null,
    router_bf16: ?cuda.Function = null,
    dense_gemv_i8_cap: ?cuda.Function = null,
    dense_gemv_i4_g64_asym_cap: ?cuda.Function = null,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const image = if (@hasDecl(cuda.kernels, "inkling2_hi2"))
            cuda.kernels.inkling2_hi2
        else
            return error.BuiltWithoutKernels;
        return loadFromImage(d, image);
    }

    pub fn loadFromImage(d: *const cuda.Driver, image: []const u8) !Kernels {
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .moe_plan = try mod.function("tf_ink2_hi2_moe_plan"),
            .moe_prep_i8 = try mod.function("tf_ink2_hi2_moe_prep_i8"),
            .moe_prep_f16 = try mod.function("tf_ink2_hi2_moe_prep_f16"),
            .moe_gu_decode_i8 = try mod.function("tf_ink2_hi2_moe_gu_decode_i8"),
            .moe_down_decode_i8 = try mod.function("tf_ink2_hi2_moe_down_decode_i8"),
            .moe_gu_decode_f16 = try mod.function("tf_ink2_hi2_moe_gu_decode_f16"),
            .moe_down_decode_f16 = try mod.function("tf_ink2_hi2_moe_down_decode_f16"),
            .moe_gu_prefill_i8 = try mod.function("tf_ink2_hi2_moe_gu_prefill_i8"),
            .moe_down_prefill_i8 = try mod.function("tf_ink2_hi2_moe_down_prefill_i8"),
            .moe_gu_prefill_f16 = try mod.function("tf_ink2_hi2_moe_gu_prefill_f16"),
            .moe_down_prefill_f16 = try mod.function("tf_ink2_hi2_moe_down_prefill_f16"),
            .moe_combine = try mod.function("tf_ink2_hi2_moe_combine"),
            .quantize_bf16_to_i8 = try mod.function("tf_ink2_hi2_quantize_bf16_to_i8"),
            .dense_gemv_i8 = try mod.function("tf_ink2_hi2_dense_gemv_i8"),
            .dense_gemv_f16 = try mod.function("tf_ink2_hi2_dense_gemv_f16"),
            .dense_gemm_i8_m16 = try mod.function("tf_ink2_hi2_dense_gemm_i8_m16"),
            .dense_gemm_i8_m64 = try mod.function("tf_ink2_hi2_dense_gemm_i8_m64"),
            .dense_gemm_f16_m16 = try mod.function("tf_ink2_hi2_dense_gemm_f16_m16"),
            .dense_gemm_f16_m64 = try mod.function("tf_ink2_hi2_dense_gemm_f16_m64"),
            .moe_gu_decode_i8_m1 = mod.function("tf_ink2_hi2_moe_gu_decode_i8_m1") catch null,
            .moe_down_decode_i8_m1 = mod.function("tf_ink2_hi2_moe_down_decode_i8_m1") catch null,
            .moe_gu_decode_i8_m4 = mod.function("tf_ink2_hi2_moe_gu_decode_i8_m4") catch null,
            .moe_down_decode_i8_m4 = mod.function("tf_ink2_hi2_moe_down_decode_i8_m4") catch null,
            .moe_gu_prefill_i8_m64 = mod.function("tf_ink2_hi2_moe_gu_prefill_i8_m64") catch null,
            .moe_down_prefill_i8_m64 = mod.function("tf_ink2_hi2_moe_down_prefill_i8_m64") catch null,
            .moe_gu_prefill_f16_m64 = mod.function("tf_ink2_hi2_moe_gu_prefill_f16_m64") catch null,
            .moe_down_prefill_f16_m64 = mod.function("tf_ink2_hi2_moe_down_prefill_f16_m64") catch null,
            .dense_gemv_i8_multi = mod.function("tf_ink2_hi2_dense_gemv_i8_multi") catch null,
            .quantize_bf16_to_i4_g128 = mod.function("tf_ink2_hi2_quantize_bf16_to_i4_g128") catch null,
            .dense_gemv_i4_g128 = mod.function("tf_ink2_hi2_dense_gemv_i4_g128") catch null,
            .repack_3bit = mod.function("tf_ink2_hi2_repack_3bit") catch null,
            .moe_combine_conv = mod.function("tf_ink2_hi2_moe_combine_conv") catch null,
            .quantize_bf16_to_i4_g64_asym = mod.function("tf_ink2_hi2_quantize_bf16_to_i4_g64_asym") catch null,
            .dense_gemv_i4_g64_asym = mod.function("tf_ink2_hi2_dense_gemv_i4_g64_asym") catch null,
            .dense_gemv_i4_g64_asym_multi = mod.function("tf_ink2_hi2_dense_gemv_i4_g64_asym_multi") catch null,
            .router_bf16 = mod.function("tf_ink2_hi2_router_bf16") catch null,
            .dense_gemv_i8_cap = mod.function("tf_ink2_hi2_dense_gemv_i8_cap") catch null,
            .dense_gemv_i4_g64_asym_cap = mod.function("tf_ink2_hi2_dense_gemv_i4_g64_asym_cap") catch null,
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

pub fn modeFromEnv(env_val: ?[]const u8) Mode {
    const raw = env_val orelse return .int8;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(trimmed, "fp16")) return .fp16;
    return .int8;
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

pub fn repackStack3Bit(k: *const Kernels, s: cuda.Stream, stack: Stack) !void {
    const f = k.repack_3bit orelse return;
    const total_rows: usize = @as(usize, stack.n_experts) * @as(usize, stack.n_parts) * @as(usize, stack.n_rows);
    if (total_rows == 0) return;
    var a: cuda.Args = .{};
    a.add(DeviceStack.from(stack));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(total_rows) }, .block = .{ .x = 64 } }, s, &a);
}

pub fn extraStackBytes(n_experts: u32, n_parts: u32) usize {
    const total_parts: usize = @as(usize, n_experts) * @as(usize, n_parts);
    return align256(total_parts * 8) + // cb3_i8
        align256(total_parts * 16) + // cb4_i8
        align256(total_parts * 4) + // cb3_scale
        align256(total_parts * 4); // cb4_scale
}

fn quantizeCodebookRows(gpa: std.mem.Allocator, f16_bytes: []const u8, rows: usize, width: usize) !struct { i8_bytes: []u8, scale_bytes: []u8 } {
    const i8_bytes = try gpa.alloc(u8, rows * width);
    errdefer gpa.free(i8_bytes);
    const scale_bytes = try gpa.alloc(u8, rows * 4);
    errdefer gpa.free(scale_bytes);

    for (0..rows) |r| {
        const row_off = r * width;
        var amax: f32 = 0.0;
        for (0..width) |c| {
            const raw = std.mem.readInt(u16, f16_bytes[(row_off + c) * 2 ..][0..2], .little);
            const v: f32 = @floatCast(@as(f16, @bitCast(raw)));
            amax = @max(amax, @abs(v));
        }
        const scale: f32 = if (amax > 1e-30) amax / 127.0 else 1.0;
        const inv_scale: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
        std.mem.writeInt(u32, scale_bytes[r * 4 ..][0..4], @bitCast(scale), .little);
        for (0..width) |c| {
            const raw = std.mem.readInt(u16, f16_bytes[(row_off + c) * 2 ..][0..2], .little);
            const v: f32 = @floatCast(@as(f16, @bitCast(raw)));
            const qf = std.math.clamp(@round(v * inv_scale), -127.0, 127.0);
            const qi: i8 = @intFromFloat(qf);
            i8_bytes[row_off + c] = @bitCast(qi);
        }
    }
    return .{ .i8_bytes = i8_bytes, .scale_bytes = scale_bytes };
}

fn tensorName(buf: *[256]u8, prefix: []const u8, field: []const u8) ![]const u8 {
    if (std.mem.endsWith(u8, prefix, "hi2v4_")) {
        return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, field });
    }
    return std.fmt.bufPrint(buf, "{s}hi2v4_{s}", .{ prefix, field });
}

pub fn uploadStack(l: anytype, ck: *core.Checkpoint, prefix: []const u8, n_experts: u32, n_parts: u32, rows_per_part: u32, k: u32) !Stack {
    if (n_experts == 0 or n_parts == 0 or rows_per_part == 0 or k == 0 or k % 128 != 0) return error.BadHi2Stack;
    const total_parts: usize = @as(usize, n_experts) * @as(usize, n_parts);
    const total_rows: usize = total_parts * @as(usize, rows_per_part);

    var name_buf: [256]u8 = undefined;
    const part_off_t = try ck.expect(try tensorName(&name_buf, prefix, "part_off"), .i32, &.{total_parts + 1});
    const code_off_t = try ck.expect(try tensorName(&name_buf, prefix, "code_off"), .i32, &.{total_rows + 1});
    const row_nbits_t = try ck.expect(try tensorName(&name_buf, prefix, "row_nbits"), .u8, &.{total_rows});
    const row_scale_t = try ck.expect(try tensorName(&name_buf, prefix, "row_scale"), .f16, &.{total_rows});
    const col_scale_t = try ck.expect(try tensorName(&name_buf, prefix, "col_scale"), .f16, &.{ n_experts, k });
    const cb3_t = try ck.expect(try tensorName(&name_buf, prefix, "cb3"), .f16, &.{ total_parts, 8 });
    const cb4_t = try ck.expect(try tensorName(&name_buf, prefix, "cb4"), .f16, &.{ total_parts, 16 });

    const first_part = std.mem.readInt(i32, part_off_t.bytes[0..4], .little);
    const last_part = std.mem.readInt(i32, part_off_t.bytes[total_parts * 4 ..][0..4], .little);
    if (first_part != 0 or last_part != @as(i32, @intCast(total_rows))) return error.BadHi2Stack;

    const first_code = std.mem.readInt(i32, code_off_t.bytes[0..4], .little);
    const total_words = std.mem.readInt(i32, code_off_t.bytes[total_rows * 4 ..][0..4], .little);
    if (first_code != 0 or total_words <= 0) return error.BadHi2Stack;

    const codes_t = try ck.expect(try tensorName(&name_buf, prefix, "codes"), .i32, &.{@intCast(total_words)});

    const q3 = try quantizeCodebookRows(ck.gpa, cb3_t.bytes, total_parts, 8);
    defer {
        ck.gpa.free(q3.i8_bytes);
        ck.gpa.free(q3.scale_bytes);
    }
    const q4 = try quantizeCodebookRows(ck.gpa, cb4_t.bytes, total_parts, 16);
    defer {
        ck.gpa.free(q4.i8_bytes);
        ck.gpa.free(q4.scale_bytes);
    }

    return .{
        .codes = try l.put(codes_t.bytes),
        .code_off = try l.put(code_off_t.bytes),
        .part_off = try l.put(part_off_t.bytes),
        .row_nbits = try l.put(row_nbits_t.bytes),
        .row_scale = try l.put(row_scale_t.bytes),
        .col_scale = try l.put(col_scale_t.bytes),
        .cb3_f16 = try l.put(cb3_t.bytes),
        .cb4_f16 = try l.put(cb4_t.bytes),
        .cb3_i8 = try l.put(q3.i8_bytes),
        .cb4_i8 = try l.put(q4.i8_bytes),
        .cb3_scale = try l.put(q3.scale_bytes),
        .cb4_scale = try l.put(q4.scale_bytes),
        .n_experts = n_experts,
        .n_parts = n_parts,
        .n_rows = rows_per_part,
        .k = k,
    };
}

const MoeScratchLayout = struct {
    expert_counts: u64,
    expert_offsets: u64,
    members: u64,
    items: u64,
    item_count: u64,
    act_bf16: u64,
    down_bf16: u64,
    x_rot: u64,
    x_rot_scale: u64,
    max_items: usize,
    bytes: usize,
};

fn moeLayout(base: u64, rows: usize, topk: usize, hidden: usize, inter: usize, experts: usize) MoeScratchLayout {
    const pairs = rows * topk;
    const max_items = (pairs + 15) / 16 + @min(pairs, experts);
    var at = base;
    const take = struct {
        fn f(p: *u64, nbytes: usize) u64 {
            const r = p.*;
            p.* = r + align256(nbytes);
            return r;
        }
    }.f;
    const expert_counts = take(&at, experts * 4);
    const expert_offsets = take(&at, (experts + 1) * 4);
    const members = take(&at, pairs * 4);
    const items = take(&at, max_items * 12);
    const item_count = take(&at, 4);
    const act_bf16 = take(&at, pairs * inter * 2);
    const down_bf16 = take(&at, pairs * hidden * 2);
    const x_rot = take(&at, pairs * @max(hidden, inter) * 2);
    const x_rot_scale = take(&at, pairs * 4);
    return .{
        .expert_counts = expert_counts,
        .expert_offsets = expert_offsets,
        .members = members,
        .items = items,
        .item_count = item_count,
        .act_bf16 = act_bf16,
        .down_bf16 = down_bf16,
        .x_rot = x_rot,
        .x_rot_scale = x_rot_scale,
        .max_items = max_items,
        .bytes = at - base,
    };
}

pub fn scratchBytes(rows: usize, topk: usize, hidden: usize, inter: usize, experts: usize) usize {
    const moe_bytes = moeLayout(0, rows, topk, hidden, inter, experts).bytes;
    const dense_bytes = align256(3 * rows * @max(hidden, 3072)) + align256(3 * rows * 4);
    return @max(moe_bytes, dense_bytes);
}

fn i32d(v: usize) i32 {
    return @intCast(v);
}

const MoeStageKind = enum { gate_up, down };

fn runMoeStage(
    k: *const Kernels,
    s: cuda.Stream,
    stack: Stack,
    mode: Mode,
    kind: MoeStageKind,
    x_bf16: u64,
    pick_i32: u64,
    sc: MoeScratchLayout,
    pairs: usize,
    topk: usize,
    experts: usize,
    k_dim: usize,
    n_dim: usize,
    decode: bool,
    prefill_m64: bool,
    active_items: usize,
    active_items_m64: usize,
    use_m1: bool,
    use_m4: bool,
    gate_cap: f32,
    up_cap: f32,
) !void {
    const st = DeviceStack.from(stack);
    const out_buf = if (kind == .gate_up) sc.act_bf16 else sc.down_bf16;
    const part_flag: i32 = if (kind == .gate_up) 0 else 1;
    if (mode == .int8) {
        {
            var a: cuda.Args = .{};
            for ([_]u64{ x_bf16, stack.col_scale, pick_i32, sc.x_rot, sc.x_rot_scale }) |v| a.add(v);
            for ([_]i32{ i32d(pairs), i32d(topk), i32d(experts), i32d(k_dim), part_flag }) |v| a.add(v);
            try cuda.launch.launch(k.moe_prep_i8, .{ .grid = .{ .x = @intCast(pairs) }, .block = .{ .x = 256 }, .shared = if (k_dim <= 3072) 0 else @intCast(k_dim * 4) }, s, &a);
        }
        var a: cuda.Args = .{};
        a.add(st);
        for ([_]u64{ sc.x_rot, sc.x_rot_scale, sc.items, sc.item_count, sc.members, out_buf }) |v| a.add(v);
        a.add(i32d(n_dim));
        if (kind == .gate_up) {
            a.add(gate_cap);
            a.add(up_cap);
        }
        const m1_fn = if (kind == .gate_up) k.moe_gu_decode_i8_m1 else k.moe_down_decode_i8_m1;
        const m4_fn = if (kind == .gate_up) k.moe_gu_decode_i8_m4 else k.moe_down_decode_i8_m4;
        const dec_fn = if (kind == .gate_up) k.moe_gu_decode_i8 else k.moe_down_decode_i8;
        const m64_fn = if (kind == .gate_up) k.moe_gu_prefill_i8_m64 else k.moe_down_prefill_i8_m64;
        const pre_fn = if (kind == .gate_up) k.moe_gu_prefill_i8 else k.moe_down_prefill_i8;
        if (use_m1 and m1_fn != null) {
            const smem: u32 = @intCast(k_dim);
            try cuda.launch.launch(m1_fn.?, .{ .grid = .{ .x = @intCast((n_dim + 15) / 16), .y = @intCast(active_items) }, .block = .{ .x = 256 }, .shared = smem }, s, &a);
        } else if (use_m4 and m4_fn != null) {
            const smem: u32 = @intCast(4 * k_dim);
            try cuda.launch.launch(m4_fn.?, .{ .grid = .{ .x = @intCast((n_dim + 15) / 16), .y = @intCast(active_items) }, .block = .{ .x = 256 }, .shared = smem }, s, &a);
        } else if (decode) {
            const smem: u32 = @intCast(4 * k_dim);
            try cuda.launch.launch(dec_fn, .{ .grid = .{ .x = @intCast((n_dim + 7) / 8), .y = @intCast(active_items) }, .block = .{ .x = 256 }, .shared = smem }, s, &a);
        } else if (prefill_m64) {
            try cuda.launch.launch(m64_fn.?, .{ .grid = .{ .x = @intCast((n_dim + 63) / 64), .y = @intCast(active_items_m64) }, .block = .{ .x = 128 } }, s, &a);
        } else {
            try cuda.launch.launch(pre_fn, .{ .grid = .{ .x = @intCast((n_dim + 127) / 128), .y = @intCast(active_items) }, .block = .{ .x = 256 } }, s, &a);
        }
        return;
    }

    {
        var a: cuda.Args = .{};
        for ([_]u64{ x_bf16, stack.col_scale, pick_i32, sc.x_rot }) |v| a.add(v);
        for ([_]i32{ i32d(pairs), i32d(topk), i32d(experts), i32d(k_dim), part_flag }) |v| a.add(v);
        try cuda.launch.launch(k.moe_prep_f16, .{ .grid = .{ .x = @intCast(pairs) }, .block = .{ .x = 256 } }, s, &a);
    }
    var a: cuda.Args = .{};
    a.add(st);
    for ([_]u64{ sc.x_rot, sc.items, sc.item_count, sc.members, out_buf }) |v| a.add(v);
    a.add(i32d(n_dim));
    if (kind == .gate_up) {
        a.add(gate_cap);
        a.add(up_cap);
    }
    const dec_fn = if (kind == .gate_up) k.moe_gu_decode_f16 else k.moe_down_decode_f16;
    const m64_fn = if (kind == .gate_up) k.moe_gu_prefill_f16_m64 else k.moe_down_prefill_f16_m64;
    const pre_fn = if (kind == .gate_up) k.moe_gu_prefill_f16 else k.moe_down_prefill_f16;
    if (decode) {
        const smem: u32 = @intCast(4 * k_dim * 2);
        try cuda.launch.launch(dec_fn, .{ .grid = .{ .x = @intCast((n_dim + 7) / 8), .y = @intCast(active_items) }, .block = .{ .x = 256 }, .shared = smem }, s, &a);
    } else if (prefill_m64) {
        try cuda.launch.launch(m64_fn.?, .{ .grid = .{ .x = @intCast((n_dim + 63) / 64), .y = @intCast(active_items_m64) }, .block = .{ .x = 128 } }, s, &a);
    } else {
        try cuda.launch.launch(pre_fn, .{ .grid = .{ .x = @intCast((n_dim + 63) / 64), .y = @intCast(active_items) }, .block = .{ .x = 128 } }, s, &a);
    }
}

pub fn moeDecodeMaxRows() usize {
    const raw = std.c.getenv("TF_XAVIER_MOE_DECODE_MAX_ROWS") orelse return 8;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const parsed = std.fmt.parseInt(usize, trimmed, 10) catch return 8;
    if (parsed == 0) return 8;
    return @min(@as(usize, 16), parsed);
}

pub fn runMoe(
    k: *const Kernels,
    s: cuda.Stream,
    layer: Layer,
    mode: Mode,
    x_bf16: u64,
    pick_i32: u64,
    weights_f32: u64,
    out_bf16: u64,
    scratch: u64,
    rows: usize,
    hidden: usize,
    inter: usize,
    topk: usize,
    experts: usize,
    gate_cap: f32,
    up_cap: f32,
) !void {
    return runMoeImpl(k, s, layer, mode, x_bf16, pick_i32, weights_f32, out_bf16, scratch, rows, hidden, inter, topk, experts, gate_cap, up_cap, null);
}

pub fn runMoeWithCombineConv(
    k: *const Kernels,
    s: cuda.Stream,
    layer: Layer,
    mode: Mode,
    x_bf16: u64,
    pick_i32: u64,
    weights_f32: u64,
    out_bf16: u64,
    scratch: u64,
    rows: usize,
    hidden: usize,
    inter: usize,
    topk: usize,
    experts: usize,
    gate_cap: f32,
    up_cap: f32,
    combine_conv: CombineConvArgs,
) !void {
    return runMoeImpl(k, s, layer, mode, x_bf16, pick_i32, weights_f32, out_bf16, scratch, rows, hidden, inter, topk, experts, gate_cap, up_cap, combine_conv);
}

fn runMoeImpl(
    k: *const Kernels,
    s: cuda.Stream,
    layer: Layer,
    mode: Mode,
    x_bf16: u64,
    pick_i32: u64,
    weights_f32: u64,
    out_bf16: u64,
    scratch: u64,
    rows: usize,
    hidden: usize,
    inter: usize,
    topk: usize,
    experts: usize,
    gate_cap: f32,
    up_cap: f32,
    combine_conv: ?CombineConvArgs,
) !void {
    if (rows == 0 or topk == 0 or topk > 32 or experts == 0 or experts > 1024) return error.BadHi2Shape;
    if (hidden % 128 != 0 or inter % 128 != 0) return error.BadHi2Shape;
    if (layer.gate_up.n_experts != experts or layer.gate_up.n_parts != 2 or layer.gate_up.n_rows != inter or layer.gate_up.k != hidden) return error.BadHi2Shape;
    if (layer.down.n_experts != experts or layer.down.n_parts != 1 or layer.down.n_rows != hidden or layer.down.k != inter) return error.BadHi2Shape;

    const pairs = rows * topk;
    const sc = moeLayout(scratch, rows, topk, hidden, inter, experts);
    const prefill_m64 = rows >= 128 and switch (mode) {
        .int8 => k.moe_gu_prefill_i8_m64 != null and k.moe_down_prefill_i8_m64 != null,
        .fp16 => k.moe_gu_prefill_f16_m64 != null and k.moe_down_prefill_f16_m64 != null,
    };
    const tile_m: i32 = if (prefill_m64) 64 else 16;

    // 1. Plan: group (token, slot) pairs by expert ID into tile_m-row tiles.
    {
        var a: cuda.Args = .{};
        for ([_]u64{ pick_i32, sc.expert_counts, sc.expert_offsets, sc.members, sc.items, sc.item_count }) |v| a.add(v);
        for ([_]i32{ i32d(rows), i32d(topk), i32d(experts), tile_m }) |v| a.add(v);
        try cuda.launch.launch(k.moe_plan, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    const decode_max = moeDecodeMaxRows();
    const decode = rows <= decode_max;
    const use_m1 = rows == 1;
    const use_m4 = rows >= 2 and rows <= decode_max;
    const active_items = @min(sc.max_items, pairs);
    const active_items_m64 = @min(sc.max_items, @min(experts + (pairs + 63) / 64, pairs));

    // 2. Prep + gate_up (fused softcapped SwiGLU) -> act_bf16[pairs, inter]
    try runMoeStage(k, s, layer.gate_up, mode, .gate_up, x_bf16, pick_i32, sc, pairs, topk, experts, hidden, inter, decode, prefill_m64, active_items, active_items_m64, use_m1 and hidden <= 4096, use_m4 and hidden <= 4096, gate_cap, up_cap);
    // 3. Prep + down -> down_bf16[pairs, hidden]
    try runMoeStage(k, s, layer.down, mode, .down, sc.act_bf16, pick_i32, sc, pairs, topk, experts, inter, hidden, decode, prefill_m64, active_items, active_items_m64, use_m1 and inter <= 4096, use_m4 and inter <= 4096, 0, 0);

    // 4. Weighted combine over topk slots -> out_bf16[rows, hidden] (optionally fused with static mconv)
    if (combine_conv) |cc| {
        const f = k.moe_combine_conv orelse return error.BuiltWithoutKernels;
        var a: cuda.Args = .{};
        for ([_]u64{ pick_i32, weights_f32, sc.down_bf16, cc.state, cc.conv_w, cc.resid, out_bf16, cc.hist }) |v| a.add(v);
        for ([_]i32{ i32d(rows), i32d(hidden), i32d(topk), i32d(experts) }) |v| a.add(v);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((hidden + 127) / 128) }, .block = .{ .x = 128 } }, s, &a);
        return;
    }
    {
        var a: cuda.Args = .{};
        for ([_]u64{ pick_i32, weights_f32, sc.down_bf16, out_bf16 }) |v| a.add(v);
        for ([_]i32{ i32d(rows), i32d(hidden), i32d(topk), i32d(experts) }) |v| a.add(v);
        try cuda.launch.launch(k.moe_combine, .{ .grid = .{ .x = @intCast((rows * hidden + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }
}

pub fn quantizeDenseBf16ToInt8(k: *const Kernels, s: cuda.Stream, w_bf16: u64, w_i8: u64, w_scale: u64, n: usize, k_dim: usize) !void {
    if (n == 0 or k_dim == 0) return error.BadHi2Shape;
    var a: cuda.Args = .{};
    for ([_]u64{ w_bf16, w_i8, w_scale }) |v| a.add(v);
    for ([_]i32{ i32d(n), i32d(k_dim) }) |v| a.add(v);
    try cuda.launch.launch(k.quantize_bf16_to_i8, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, s, &a);
}

pub fn quantizeActivation(k: *const Kernels, s: cuda.Stream, mode: Mode, x_bf16: u64, scratch: u64, rows: usize, k_dim: usize) !void {
    if (mode != .int8) return;
    if (rows == 0 or k_dim == 0) return error.BadHi2Shape;
    const x_i8 = scratch;
    const x_scale = scratch + align256(rows * k_dim);
    try quantizeDenseBf16ToInt8(k, s, x_bf16, x_i8, x_scale, rows, k_dim);
}

pub fn denseGemm(
    k: *const Kernels,
    s: cuda.Stream,
    mode: Mode,
    x_bf16: u64,
    w_bf16: u64,
    w_i8_opt: ?DenseInt8,
    out: u64,
    scratch: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
    out_bf16: bool,
    sigmoid: bool,
) !void {
    if (mode == .int8 and w_i8_opt != null) try quantizeActivation(k, s, mode, x_bf16, scratch, rows, k_dim);
    try denseGemmPreQuantized(k, s, mode, x_bf16, w_bf16, w_i8_opt, out, scratch, rows, n, k_dim, out_bf16, sigmoid);
}

pub fn denseGemmPreQuantized(
    k: *const Kernels,
    s: cuda.Stream,
    mode: Mode,
    x_bf16: u64,
    w_bf16: u64,
    w_i8_opt: ?DenseInt8,
    out: u64,
    scratch: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
    out_bf16: bool,
    sigmoid: bool,
) !void {
    if (rows == 0 or n == 0 or k_dim == 0) return error.BadHi2Shape;
    const bf_flag: i32 = if (out_bf16) 1 else 0;
    const sig_flag: i32 = if (sigmoid) 1 else 0;

    if (mode == .int8 and w_i8_opt != null) {
        const wi = w_i8_opt.?;
        if (wi.rows != n or wi.cols != k_dim) return error.BadHi2Shape;
        const x_i8 = scratch;
        const x_scale = scratch + align256(rows * k_dim);

        var a: cuda.Args = .{};
        for ([_]u64{ x_i8, x_scale, wi.w_i8, wi.scale_f32, out }) |v| a.add(v);
        for ([_]i32{ i32d(rows), i32d(n), i32d(k_dim), bf_flag, sig_flag }) |v| a.add(v);

        if (rows <= 8) {
            const smem: u32 = if (k_dim % 16 == 0 and rows * k_dim <= 24576) @intCast(rows * k_dim) else 0;
            try cuda.launch.launch(k.dense_gemv_i8, .{ .grid = .{ .x = @intCast((n + 7) / 8) }, .block = .{ .x = 256 }, .shared = smem }, s, &a);
        } else if (rows <= 32) {
            try cuda.launch.launch(k.dense_gemm_i8_m16, .{ .grid = .{ .x = @intCast((n + 63) / 64), .y = @intCast((rows + 15) / 16) }, .block = .{ .x = 128 } }, s, &a);
        } else {
            try cuda.launch.launch(k.dense_gemm_i8_m64, .{ .grid = .{ .x = @intCast((n + 63) / 64), .y = @intCast((rows + 63) / 64) }, .block = .{ .x = 128 } }, s, &a);
        }
        return;
    }

    var a: cuda.Args = .{};
    for ([_]u64{ x_bf16, w_bf16, out }) |v| a.add(v);
    for ([_]i32{ i32d(rows), i32d(n), i32d(k_dim), bf_flag, sig_flag }) |v| a.add(v);

    if (rows <= 8) {
        try cuda.launch.launch(k.dense_gemv_f16, .{ .grid = .{ .x = @intCast((n + 7) / 8) }, .block = .{ .x = 256 } }, s, &a);
    } else if (rows <= 32) {
        try cuda.launch.launch(k.dense_gemm_f16_m16, .{ .grid = .{ .x = @intCast((n + 63) / 64), .y = @intCast((rows + 15) / 16) }, .block = .{ .x = 128 } }, s, &a);
    } else {
        try cuda.launch.launch(k.dense_gemm_f16_m64, .{ .grid = .{ .x = @intCast((n + 63) / 64), .y = @intCast((rows + 63) / 64) }, .block = .{ .x = 128 } }, s, &a);
    }
}

/// Fused multi-row INT8 GEMV over up to 5 matrices sharing pre-quantized `x_rows` in `scratch`.
pub fn denseGemvMultiPreQuantized(
    k: *const Kernels,
    s: cuda.Stream,
    scratch: u64,
    x_rows: usize,
    rows: usize,
    k_dim: usize,
    targets: []const DenseTarget,
) !void {
    if (targets.len == 0 or targets.len > 5 or x_rows == 0 or rows == 0 or rows > 8) return error.BadHi2Shape;
    if (k_dim == 0 or k_dim % 16 != 0 or rows * k_dim > 24576) return error.BadHi2Shape;
    const f = k.dense_gemv_i8_multi orelse return error.BuiltWithoutKernels;

    var args: MultiDenseArgs = .{
        .n_mats = @intCast(targets.len),
        .k = i32d(k_dim),
        .rows = i32d(rows),
    };
    var cum: i32 = 0;
    for (targets, 0..) |t, idx| {
        if (t.n == 0 or t.w_i8.rows != t.n or t.w_i8.cols != k_dim) return error.BadHi2Shape;
        if (t.x_row < 0 or t.x_row + i32d(rows) > i32d(x_rows)) return error.BadHi2Shape;
        args.w[idx] = t.w_i8.w_i8;
        args.w_scale[idx] = t.w_i8.scale_f32;
        args.out[idx] = t.out;
        args.n[idx] = i32d(t.n);
        args.cum_blocks[idx] = cum;
        args.x_row[idx] = t.x_row;
        cum += @intCast((t.n + 7) / 8);
    }
    args.cum_blocks[targets.len] = cum;

    const x_i8 = scratch;
    const x_scale = scratch + align256(x_rows * k_dim);
    var a: cuda.Args = .{};
    a.add(x_i8);
    a.add(x_scale);
    a.add(args);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cum) }, .block = .{ .x = 256 }, .shared = @intCast(rows * k_dim) }, s, &a);
}

pub fn quantizeDenseBf16ToInt4(k: *const Kernels, s: cuda.Stream, w_bf16: u64, w_i4: u64, w_scale: u64, n: usize, k_dim: usize) !void {
    if (n == 0 or k_dim == 0 or k_dim % 128 != 0) return error.BadHi2Shape;
    const f = k.quantize_bf16_to_i4_g128 orelse return error.BuiltWithoutKernels;
    var a: cuda.Args = .{};
    for ([_]u64{ w_bf16, w_i4, w_scale }) |v| a.add(v);
    for ([_]i32{ i32d(n), i32d(k_dim) }) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, s, &a);
}

pub fn denseGemvI4(
    k: *const Kernels,
    s: cuda.Stream,
    x_bf16: u64,
    w_i4: DenseInt4,
    out_f32: u64,
    scratch: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
) !void {
    if (rows == 0 or rows > 4 or n == 0 or k_dim == 0 or k_dim % 128 != 0) return error.BadHi2Shape;
    if (w_i4.rows != n or w_i4.cols != k_dim) return error.BadHi2Shape;
    const f = k.dense_gemv_i4_g128 orelse return error.BuiltWithoutKernels;
    try quantizeActivation(k, s, .int8, x_bf16, scratch, rows, k_dim);
    const x_i8 = scratch;
    const x_scale = scratch + align256(rows * k_dim);
    const smem: u32 = if (rows * k_dim <= 24576) @intCast(rows * k_dim) else 0;
    var a: cuda.Args = .{};
    for ([_]u64{ x_i8, x_scale, w_i4.w_i4, w_i4.scale_f16, out_f32 }) |v| a.add(v);
    for ([_]i32{ i32d(rows), i32d(n), i32d(k_dim) }) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((n + 15) / 16) }, .block = .{ .x = 256 }, .shared = smem }, s, &a);
}

pub fn quantizeDenseBf16ToInt4Asym(k: *const Kernels, s: cuda.Stream, w_bf16: u64, w_i4: u64, sz_f16: u64, n: usize, k_dim: usize) !void {
    if (n == 0 or k_dim == 0 or k_dim % 64 != 0) return error.BadHi2Shape;
    const f = k.quantize_bf16_to_i4_g64_asym orelse return error.BuiltWithoutKernels;
    var a: cuda.Args = .{};
    for ([_]u64{ w_bf16, w_i4, sz_f16 }) |v| a.add(v);
    for ([_]i32{ i32d(n), i32d(k_dim) }) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, s, &a);
}

pub fn denseGemvI4AsymPreQuantized(
    k: *const Kernels,
    s: cuda.Stream,
    w_i4: DenseInt4Asym,
    out: u64,
    scratch: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
    out_bf16: bool,
    sigmoid: bool,
) !void {
    if (rows == 0 or rows > 8 or n == 0 or k_dim == 0 or k_dim % 64 != 0 or k_dim > 4096 or rows * k_dim > 24576) return error.BadHi2Shape;
    if (w_i4.rows != n or w_i4.cols != k_dim) return error.BadHi2Shape;
    const f = k.dense_gemv_i4_g64_asym orelse return error.BuiltWithoutKernels;
    const x_i8 = scratch;
    const x_scale = scratch + align256(rows * k_dim);
    var a: cuda.Args = .{};
    for ([_]u64{ x_i8, x_scale, w_i4.w_i4, w_i4.sz_f16, out }) |v| a.add(v);
    for ([_]i32{ i32d(rows), i32d(n), i32d(k_dim), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((n + 15) / 16) }, .block = .{ .x = 256 }, .shared = @intCast(rows * k_dim) }, s, &a);
}

pub fn denseGemvI4Asym(
    k: *const Kernels,
    s: cuda.Stream,
    x_bf16: u64,
    w_i4: DenseInt4Asym,
    out: u64,
    scratch: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
    out_bf16: bool,
    sigmoid: bool,
) !void {
    if (rows == 0 or rows > 8 or n == 0 or k_dim == 0 or k_dim % 64 != 0 or k_dim > 4096 or rows * k_dim > 24576) return error.BadHi2Shape;
    try quantizeActivation(k, s, .int8, x_bf16, scratch, rows, k_dim);
    try denseGemvI4AsymPreQuantized(k, s, w_i4, out, scratch, rows, n, k_dim, out_bf16, sigmoid);
}

pub fn denseGemvI4AsymMultiPreQuantized(
    k: *const Kernels,
    s: cuda.Stream,
    scratch: u64,
    x_rows: usize,
    rows: usize,
    k_dim: usize,
    targets: []const DenseTargetI4Asym,
) !void {
    if (targets.len == 0 or targets.len > 5 or x_rows == 0 or rows == 0 or rows > 8) return error.BadHi2Shape;
    if (k_dim == 0 or k_dim % 64 != 0 or k_dim > 4096 or rows * k_dim > 24576) return error.BadHi2Shape;
    const f = k.dense_gemv_i4_g64_asym_multi orelse return error.BuiltWithoutKernels;

    var args: MultiDenseArgs = .{
        .n_mats = @intCast(targets.len),
        .k = i32d(k_dim),
        .rows = i32d(rows),
    };
    var cum: i32 = 0;
    for (targets, 0..) |t, idx| {
        if (t.n == 0 or t.w_i4.rows != t.n or t.w_i4.cols != k_dim) return error.BadHi2Shape;
        if (t.x_row < 0 or t.x_row + i32d(rows) > i32d(x_rows)) return error.BadHi2Shape;
        args.w[idx] = t.w_i4.w_i4;
        args.w_scale[idx] = t.w_i4.sz_f16;
        args.out[idx] = t.out;
        args.n[idx] = i32d(t.n);
        args.cum_blocks[idx] = cum;
        args.x_row[idx] = t.x_row;
        cum += @intCast((t.n + 15) / 16);
    }
    args.cum_blocks[targets.len] = cum;

    const x_i8 = scratch;
    const x_scale = scratch + align256(x_rows * k_dim);
    var a: cuda.Args = .{};
    a.add(x_i8);
    a.add(x_scale);
    a.add(args);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cum) }, .block = .{ .x = 256 }, .shared = @intCast(rows * k_dim) }, s, &a);
}

pub fn routerBf16(
    k: *const Kernels,
    s: cuda.Stream,
    x_bf16: u64,
    w_bf16: u64,
    out: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
    out_bf16: bool,
    sigmoid: bool,
) !void {
    if (rows == 0 or rows > 8 or n == 0 or k_dim == 0 or k_dim % 8 != 0 or rows * k_dim * 2 > 49152) return error.BadHi2Shape;
    const f = k.router_bf16 orelse return error.BuiltWithoutKernels;
    var a: cuda.Args = .{};
    for ([_]u64{ x_bf16, w_bf16, out }) |v| a.add(v);
    for ([_]i32{ i32d(rows), i32d(n), i32d(k_dim), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((n + 3) / 4) }, .block = .{ .x = 128 }, .shared = @intCast(rows * k_dim * 2) }, s, &a);
}

pub fn denseGemvI8Cap(
    k: *const Kernels,
    s: cuda.Stream,
    x_bf16: u64,
    w_i8: DenseInt8,
    out: u64,
    scratch: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
    logit_cap: f32,
) !void {
    if (rows == 0 or rows > 8 or n == 0 or k_dim == 0 or w_i8.rows != n or w_i8.cols != k_dim) return error.BadHi2Shape;
    const f = k.dense_gemv_i8_cap orelse return error.BuiltWithoutKernels;
    try quantizeActivation(k, s, .int8, x_bf16, scratch, rows, k_dim);
    const x_i8 = scratch;
    const x_scale = scratch + align256(rows * k_dim);
    var a: cuda.Args = .{};
    for ([_]u64{ x_i8, x_scale, w_i8.w_i8, w_i8.scale_f32, out }) |v| a.add(v);
    for ([_]i32{ i32d(rows), i32d(n), i32d(k_dim) }) |v| a.add(v);
    a.add(logit_cap);
    const smem: u32 = if (k_dim % 16 == 0 and rows * k_dim <= 24576) @intCast(rows * k_dim) else 0;
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((n + 7) / 8) }, .block = .{ .x = 256 }, .shared = smem }, s, &a);
}

pub fn denseGemvI4AsymCap(
    k: *const Kernels,
    s: cuda.Stream,
    x_bf16: u64,
    w_i4: DenseInt4Asym,
    out: u64,
    scratch: u64,
    rows: usize,
    n: usize,
    k_dim: usize,
    logit_cap: f32,
) !void {
    if (rows == 0 or rows > 8 or n == 0 or k_dim == 0 or k_dim % 64 != 0 or k_dim > 4096 or rows * k_dim > 24576) return error.BadHi2Shape;
    if (w_i4.rows != n or w_i4.cols != k_dim) return error.BadHi2Shape;
    const f = k.dense_gemv_i4_g64_asym_cap orelse return error.BuiltWithoutKernels;
    try quantizeActivation(k, s, .int8, x_bf16, scratch, rows, k_dim);
    const x_i8 = scratch;
    const x_scale = scratch + align256(rows * k_dim);
    var a: cuda.Args = .{};
    for ([_]u64{ x_i8, x_scale, w_i4.w_i4, w_i4.sz_f16, out }) |v| a.add(v);
    for ([_]i32{ i32d(rows), i32d(n), i32d(k_dim) }) |v| a.add(v);
    a.add(logit_cap);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((n + 15) / 16) }, .block = .{ .x = 256 }, .shared = @intCast(rows * k_dim) }, s, &a);
}

test "hi2 modeFromEnv, DeviceStack ABI, and scratch/extra bytes" {
    try std.testing.expectEqual(Mode.int8, modeFromEnv(null));
    try std.testing.expectEqual(Mode.int8, modeFromEnv("int8"));
    try std.testing.expectEqual(Mode.fp16, modeFromEnv("fp16"));
    try std.testing.expectEqual(Mode.fp16, modeFromEnv(" FP16 "));
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(DeviceStack));
    try std.testing.expectEqual(@as(usize, 200), @sizeOf(MultiDenseArgs));
    try std.testing.expectEqual(@as(usize, 164), @offsetOf(MultiDenseArgs, "x_row"));
    try std.testing.expectEqual(@as(usize, 192), @offsetOf(MultiDenseArgs, "rows"));
    try std.testing.expectEqual(@as(usize, 8192), extraStackBytes(128, 2));
    try std.testing.expectEqual(@as(usize, 4096), extraStackBytes(128, 1));
    try std.testing.expect(scratchBytes(2048, 8, 2304, 1152, 128) > 150_000_000);
}
