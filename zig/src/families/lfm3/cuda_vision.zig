//! LFM3-VL / LFM3-Omni vision tower + multimodal projector on CUDA sm_72+ with W8A8 INT8 Tensor Cores (IMMA.8816).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const picture = core.picture;
const geometry = core.qwen_vl.geometry;
const bf16_round = core.bf16_round;
const layout = @import("vision_layout.zig");
const wts = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;

pub const patch: u32 = 16;
pub const merge: u32 = 2;
pub const temporal: u32 = 2;
pub const patch_width: usize = 1536;
pub const min_pixels: u64 = 65536;
pub const max_pixels: u64 = 16777216;
pub const min_budget: u32 = 64;
pub const max_budget: u32 = 4096;
pub const default_budget: u32 = 256;

/// Chat template writes `<|vision_start|><|image|><|vision_end|>` for parts of type `"image"`.
pub const template_wraps = true;
pub const part_type = "image";

pub const Limits = struct { image_tokens: u32 = default_budget, max_images: u32 = 16 };
pub const Marks = struct { open: u32 = 125009, image: u32 = 125030, close: u32 = 125010 };
pub const Prepared = struct { pixels: []f32, gh: u32, gw: u32, tokens: u32, hash: u64 };

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

pub fn explain(err: anyerror) ?[]const u8 {
    if (err == error.ImageTooSmall) return "LFM3 images require at least 64 tokens after resizing and a budget of at least 64 tokens";
    if (err == error.ImageTooLarge) return "the resized LFM3 image exceeds the image token budget";
    return geometry.problem(err);
}

pub fn patchify(a: std.mem.Allocator, rgb: picture.Rgb) ![]f32 {
    if (rgb.width % 32 != 0 or rgb.height % 32 != 0 or rgb.width == 0 or rgb.height == 0)
        return error.BadLfm3PatchGrid;
    const gh = rgb.height / patch;
    const gw = rgb.width / patch;
    const pixels = try a.alloc(f32, gh * gw * patch_width);
    var lut: [256]f32 = undefined;
    for (&lut, 0..) |*value, i| value.* = (@as(f32, @floatFromInt(i)) - 127.5) / 127.5;
    var row: usize = 0;
    for (0..gh / merge) |by| for (0..gw / merge) |bx| for (0..merge) |dy| for (0..merge) |dx| {
        const dst = pixels[row * patch_width ..][0..patch_width];
        for (0..3) |channel| for (0..temporal) |frame| for (0..patch) |y| for (0..patch) |x| {
            const iy = (by * merge + dy) * patch + y;
            const ix = (bx * merge + dx) * patch + x;
            dst[((channel * temporal + frame) * patch + y) * patch + x] = lut[rgb.pixels[(iy * rgb.width + ix) * 3 + channel]];
        };
        row += 1;
    };
    return pixels;
}

pub fn validate(inputs: anytype, prompt_len: usize, budget: usize, max_images: usize) !void {
    if (inputs.len > max_images) return error.TooManyImages;
    var previous: usize = 0;
    var total: usize = 0;
    for (inputs) |img| {
        if (img.gh == 0 or img.gw == 0 or img.gh % 2 != 0 or img.gw % 2 != 0)
            return error.BadLfm3ImageShape;
        const patches_n = std.math.mul(usize, img.gh, img.gw) catch return error.BadLfm3ImageShape;
        if (patches_n > max_pixels / (patch * patch) or img.tokens != patches_n / 4 or
            img.pixels.len != patches_n * patch_width) return error.BadLfm3ImageShape;
        if (patches_n < min_pixels / (patch * patch)) return error.ImageTooSmall;
        if (img.at < previous or img.at > prompt_len or img.tokens > prompt_len - img.at)
            return error.BadLfm3ImageSpans;
        previous = @as(usize, img.at) + img.tokens;
        if (img.tokens > budget -| total) return error.ImageTooLarge;
        total += img.tokens;
    }
}

const Ref = core.checkpoint.Tensor;

const CkSource = struct {
    ck: *core.checkpoint.Checkpoint,

    const Names = struct {
        ck: *const core.checkpoint.Checkpoint,
        file_idx: usize = 0,
        key_idx: usize = 0,

        pub fn next(self: *Names) ?[]const u8 {
            while (self.file_idx < self.ck.files.items.len) {
                const keys_slice = self.ck.files.items[self.file_idx].names.keys();
                if (self.key_idx < keys_slice.len) {
                    defer self.key_idx += 1;
                    return keys_slice[self.key_idx];
                }
                self.file_idx += 1;
                self.key_idx = 0;
            }
            return null;
        }
    };

    pub fn find(self: CkSource, name: []const u8) !?layout.Found(Ref) {
        const t = (try self.ck.stored(name)) orelse return null;
        return .{
            .ref = t,
            .bf16 = t.dtype == .bf16,
            .rank = t.rank,
            .shape = t.shape,
            .offset = 0,
            .bytes = t.bytes.len,
            .storage = t.bytes.len,
        };
    }

    pub fn keys(self: CkSource) Names {
        return .{ .ck = self.ck };
    }
};

const Proj = union(enum) {
    i8: wts.DenseInt8,
    bf16: wts.DenseBf16,
};

const Block = struct {
    operator_norm: u64,
    ffn_norm: u64,
    gate_up: Proj,
    down: Proj,
    mixer: union(enum) {
        conv: struct { in: Proj, out: Proj, spatial: u64 },
        attention: struct { qkv: Proj, out: Proj, q_norm: u64, k_norm: u64 },
    },
};

pub const Vision = struct {
    pub const template_wraps = true;
    pub const part_type = "image";
    pub fn explain(err: anyerror) ?[]const u8 {
        if (err == error.ImageTooSmall) return "LFM3 images require at least 64 tokens after resizing and a budget of at least 64 tokens";
        if (err == error.ImageTooLarge) return "the resized LFM3 image exceeds the image token budget";
        return geometry.problem(err);
    }
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    k: *const kern.Kernels,
    marks: Marks = .{},
    mark_ids: [3]u32 = .{ 125009, 125030, 125010 },
    limits: Limits,
    mode: wts.Mode,
    // Vision weights
    patch_w: Proj = undefined,
    norm_w: u64 = 0,
    blocks: [layout.depth]Block = undefined,
    projector_norm: u64 = 0,
    projector_norm_bias: u64 = 0,
    linear1: Proj = undefined,
    bias1: u64 = 0,
    linear2: Proj = undefined,
    bias2: u64 = 0,
    // Device buffers owned by this tower (weights + scratch)
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    // Bounded pass scratch for up to limits.image_tokens * 4 patches
    patches: u64 = 0,
    h: u64 = 0,
    x: u64 = 0,
    r: u64 = 0,
    y: u64 = 0,
    qkv: u64 = 0,
    bcx: u64 = 0,
    gate_up: u64 = 0,
    act: u64 = 0,
    projected: u64 = 0,
    hi2_scratch: u64 = 0,
    host_bf16: []u16 = &.{},

    pub fn workspaceBytes(limits: Limits) u64 {
        const t = @as(u64, limits.image_tokens);
        const p = t * 4;
        const wts_est: u64 = 200 << 20; // ~188 MiB W8A8 INT8 weights (or ~365 MiB FP16)
        const scratch: u64 = p * (patch_width + 5 * layout.width + 3 * layout.width + 2 * 512 + 3 * layout.intermediate) * 2 +
            t * 4096 * 2 + align256(p * layout.intermediate) + align256(p * 4);
        return wts_est + scratch;
    }

    fn alloc(v: *Vision, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(v.d, @max(bytes, 256));
        errdefer {
            var tmp = b;
            tmp.free();
        }
        try v.buffers.append(v.gpa, b);
        return b.ptr;
    }

    fn uploadRaw(v: *Vision, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(v.d, bytes);
        errdefer {
            var tmp = b;
            tmp.free();
        }
        try v.buffers.append(v.gpa, b);
        return b.ptr;
    }

    fn loadLinear(v: *Vision, s: cuda.Stream, stage: DeviceBuffer, srcs: []const Ref, n: usize, k_dim: usize, as_int8: bool) !Proj {
        var at: usize = 0;
        for (srcs) |src| {
            try stage.upload(at, src.bytes);
            at += src.bytes.len;
        }
        if (at != n * k_dim * 2) return error.UnexpectedLfm3VisionTensor;
        if (as_int8) {
            const w_i8 = try v.alloc(n * k_dim);
            const scale_f32 = try v.alloc(n * 4);
            try v.k.quantizeBf16ToI8(s, stage.ptr, w_i8, scale_f32, n, k_dim);
            try s.synchronize();
            return .{ .i8 = .{ .w_i8 = w_i8, .scale_f32 = scale_f32, .n = n, .k = k_dim } };
        }
        const out = try v.alloc(n * k_dim * 2);
        try v.d.check(v.d.api.cuMemcpyDtoDAsync_v2(out, stage.ptr, n * k_dim * 2, s.handle), "cuMemcpyDtoDAsync");
        try s.synchronize();
        return .{ .bf16 = .{ .w_bf16 = out, .n = n, .k = k_dim } };
    }

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, limits: Limits) !*Vision {
        if (limits.image_tokens < min_budget or limits.image_tokens > max_budget or limits.max_images == 0)
            return error.InvalidLfm3ImageBudget;
        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        const mode = wts.modeFromEnv();
        v.* = .{ .gpa = gpa, .io = io, .d = d, .k = k, .limits = limits, .mode = mode };
        errdefer v.deinit();

        var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        const wl = try layout.load(Ref, gpa, CkSource{ .ck = &ck });

        var stage = try DeviceBuffer.alloc(d, 4096 * 4096 * 2);
        defer stage.free();

        const as_i8 = mode == .int8;
        v.patch_w = try v.loadLinear(s, stage, &.{wl.patch}, layout.width, patch_width, as_i8);
        v.norm_w = try v.uploadRaw(wl.norm.bytes);
        v.projector_norm = try v.uploadRaw(wl.projector_norm.bytes);
        v.projector_norm_bias = try v.uploadRaw(wl.projector_norm_bias.bytes);
        v.linear1 = try v.loadLinear(s, stage, &.{wl.linear1}, 4096, 4096, as_i8);
        v.bias1 = try v.uploadRaw(wl.bias1.bytes);
        v.linear2 = try v.loadLinear(s, stage, &.{wl.linear2}, 2048, 4096, as_i8);
        v.bias2 = try v.uploadRaw(wl.bias2.bytes);

        for (wl.blocks, &v.blocks) |src, *dst| {
            dst.* = .{
                .operator_norm = try v.uploadRaw(src.operator_norm.bytes),
                .ffn_norm = try v.uploadRaw(src.ffn_norm.bytes),
                .gate_up = try v.loadLinear(s, stage, &.{ src.gate, src.up }, 2 * layout.intermediate, layout.width, as_i8),
                .down = try v.loadLinear(s, stage, &.{src.down}, layout.width, layout.intermediate, as_i8),
                .mixer = switch (src.mixer) {
                    .conv => |cv| .{ .conv = .{
                        .in = try v.loadLinear(s, stage, &.{cv.in}, 3 * layout.width, layout.width, as_i8),
                        .out = try v.loadLinear(s, stage, &.{cv.out}, layout.width, layout.width, as_i8),
                        .spatial = try v.uploadRaw(cv.spatial.bytes),
                    } },
                    .attention => |a| .{ .attention = .{
                        .qkv = try v.loadLinear(s, stage, &.{ a.q, a.k, a.v }, 2 * layout.width, layout.width, as_i8),
                        .out = try v.loadLinear(s, stage, &.{a.out}, layout.width, layout.width, as_i8),
                        .q_norm = try v.uploadRaw(a.q_norm.bytes),
                        .k_norm = try v.uploadRaw(a.k_norm.bytes),
                    } },
                },
            };
        }

        const max_p: usize = @as(usize, limits.image_tokens) * 4;
        v.host_bf16 = try gpa.alloc(u16, max_p * patch_width);
        v.patches = try v.alloc(max_p * patch_width * 2);
        v.h = try v.alloc(max_p * layout.width * 2);
        v.x = try v.alloc(max_p * layout.width * 2);
        v.r = try v.alloc(max_p * layout.width * 2);
        v.y = try v.alloc(max_p * layout.width * 2);
        v.qkv = try v.alloc(max_p * 2 * layout.width * 2);
        v.bcx = try v.alloc(max_p * 3 * layout.width * 2);
        v.gate_up = try v.alloc(max_p * 2 * layout.intermediate * 2);
        v.act = try v.alloc(max_p * layout.intermediate * 2);
        v.projected = try v.alloc(@as(usize, limits.image_tokens) * 4096 * 2);
        v.hi2_scratch = try v.alloc(align256(max_p * layout.intermediate) + align256(max_p * 4));
        if (!@import("builtin").is_test) {
            std.log.info("LFM3 vision tower on CUDA ready: {s} (budget {d} tokens)", .{ if (as_i8) "W8A8 INT8 (IMMA.8816)" else "FP16 (HMMA.884)", limits.image_tokens });
        }
        return v;
    }

    pub fn deinit(v: *Vision) void {
        if (v.host_bf16.len > 0) v.gpa.free(v.host_bf16);
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
        v.gpa.destroy(v);
    }

    pub fn prepare(v: *const Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !Prepared {
        var rgb = try picture.decode(v.io, a, bytes);
        defer rgb.deinit(a);
        const cap = @min(max_tokens, v.limits.image_tokens);
        if (rgb.width == 0 or rgb.height == 0 or cap < min_budget) return error.ImageTooSmall;
        const budget = @min(max_pixels, @as(u64, cap) * 1024);
        const size = try geometry.smartResize(@intCast(rgb.height), @intCast(rgb.width), 32, min_pixels, budget);
        const gh = size.h / patch;
        const gw = size.w / patch;
        const tokens = gh * gw / 4;
        if (tokens > cap) return error.ImageTooLarge;
        const resized = try picture.resample.resize(a, .torch, .of(rgb.pixels, rgb.width, rgb.height), size.w, size.h);
        defer a.free(resized);
        const pixels = try patchify(a, .{ .pixels = resized, .width = size.w, .height = size.h });
        return .{ .pixels = pixels, .gh = gh, .gw = gw, .tokens = tokens, .hash = picture.identity.withGrid(picture.identity.ofBytes(0x1f33, bytes), .{ gh, gw }) };
    }

    fn project(v: *Vision, s: cuda.Stream, in: u64, w: Proj, out: u64, rows: usize) !void {
        switch (w) {
            .i8 => |wi| try v.k.denseGemmI8(s, in, wi.w_i8, wi.scale_f32, out, v.hi2_scratch, rows, wi.n, wi.k),
            .bf16 => |wb| try v.k.denseGemmF16(s, in, wb.w_bf16, out, rows, wb.n, wb.k),
        }
    }

    fn projectPre(v: *Vision, s: cuda.Stream, in: u64, w: Proj, out: u64, rows: usize) !void {
        switch (w) {
            .i8 => |wi| try v.k.denseGemmI8PreQuantized(s, wi.w_i8, wi.scale_f32, out, v.hi2_scratch, rows, wi.n, wi.k),
            .bf16 => |wb| try v.k.denseGemmF16(s, in, wb.w_bf16, out, rows, wb.n, wb.k),
        }
    }

    /// Encode prepared patch rows into `out` [tokens, 2048] bf16 on GPU stream `s`.
    pub fn encode(v: *Vision, s: cuda.Stream, pixels: []const f32, gh: u32, gw: u32, out: u64) !void {
        if (gh == 0 or gw == 0 or gh % 2 != 0 or gw % 2 != 0) return error.BadLfm3ImageShape;
        const patches_n = std.math.mul(usize, gh, gw) catch return error.BadLfm3ImageShape;
        if (patches_n > @as(usize, v.limits.image_tokens) * 4 or pixels.len != patches_n * patch_width) return error.BadLfm3ImageShape;
        const tokens = patches_n / 4;
        var pi: usize = 0;
        const n8 = pixels.len & ~@as(usize, 7);
        while (pi < n8) : (pi += 8) {
            const fv: @Vector(8, f32) = pixels[pi..][0..8].*;
            const bits: @Vector(8, u32) = @bitCast(fv);
            const exp_mask: @Vector(8, u32) = @splat(0x7f80_0000);
            if (@reduce(.Or, (bits & exp_mask) == exp_mask)) return error.NonfiniteLfm3Image;
            const sixteen: @Vector(8, u5) = @splat(16);
            const rounded = (bits + @as(@Vector(8, u32), @splat(0x7fff)) + ((bits >> sixteen) & @as(@Vector(8, u32), @splat(1)))) >> sixteen;
            const out_v: @Vector(8, u16) = @truncate(rounded);
            v.host_bf16[pi..][0..8].* = out_v;
        }
        while (pi < pixels.len) : (pi += 1) {
            const px = pixels[pi];
            if (!std.math.isFinite(px)) return error.NonfiniteLfm3Image;
            v.host_bf16[pi] = bf16_round.bits(px);
        }
        try cuda.copy_source.enqueue(v.d, v.patches, std.mem.sliceAsBytes(v.host_bf16[0..pixels.len]), s);

        try v.project(s, v.patches, v.patch_w, v.r, patches_n);
        try v.k.visionRms(s, v.r, v.norm_w, v.h, patches_n);
        const use_i8 = v.mode == .int8;
        const scale_p = v.hi2_scratch + align256(patches_n * layout.width);
        var r_pending: ?u64 = null;
        for (v.blocks) |blk| {
            if (use_i8) {
                try v.k.addRmsQuantI8(s, r_pending, v.h, null, blk.operator_norm, null, v.hi2_scratch, scale_p, null, 0, 0, patches_n, layout.width, 1e-5);
            } else {
                try v.k.visionRms(s, v.h, blk.operator_norm, v.x, patches_n);
            }
            switch (blk.mixer) {
                .conv => |cv| {
                    try v.projectPre(s, v.x, cv.in, v.bcx, patches_n);
                    if (use_i8) {
                        try v.k.visionConv3x3QuantI8(s, v.bcx, cv.spatial, v.hi2_scratch, gh, gw, patches_n);
                        try v.projectPre(s, v.y, cv.out, v.r, patches_n);
                    } else {
                        try v.k.visionConv3x3(s, v.bcx, cv.spatial, v.y, gh, gw, patches_n);
                        try v.project(s, v.y, cv.out, v.r, patches_n);
                    }
                },
                .attention => |a| {
                    try v.projectPre(s, v.x, a.qkv, v.qkv, patches_n);
                    try v.k.visionQkRopePacked(s, v.qkv, a.q_norm, a.k_norm, gw, patches_n);
                    try v.k.visionAttentionPacked(s, v.qkv, v.y, @intCast(patches_n));
                    try v.project(s, v.y, a.out, v.r, patches_n);
                },
            }
            if (use_i8) {
                try v.k.addRmsQuantI8(s, v.r, v.h, null, blk.ffn_norm, null, v.hi2_scratch, scale_p, null, 0, 0, patches_n, layout.width, 1e-5);
                try v.projectPre(s, v.x, blk.gate_up, v.gate_up, patches_n);
                try v.k.siluMulQuantI8(s, v.gate_up, v.hi2_scratch, patches_n, layout.intermediate);
                try v.projectPre(s, v.act, blk.down, v.r, patches_n);
                r_pending = v.r;
            } else {
                try v.k.visionAdd(s, v.r, v.h, patches_n * layout.width);
                try v.k.visionRms(s, v.h, blk.ffn_norm, v.x, patches_n);
                try v.project(s, v.x, blk.gate_up, v.gate_up, patches_n);
                try v.k.siluMul(s, v.gate_up, v.act, patches_n, layout.intermediate);
                try v.project(s, v.act, blk.down, v.r, patches_n);
                try v.k.visionAdd(s, v.r, v.h, patches_n * layout.width);
            }
        }
        if (use_i8) {
            try v.k.visionLayerNormMerge4QuantI8(s, v.h, r_pending, v.projector_norm, v.projector_norm_bias, v.hi2_scratch, tokens);
            try v.projectPre(s, v.x, v.linear1, v.projected, tokens);
            try v.k.visionBiasGeluQuantI8(s, v.projected, v.bias1, v.hi2_scratch, tokens, 4096);
            try v.projectPre(s, v.projected, v.linear2, out, tokens);
        } else {
            try v.k.visionLayerNorm(s, v.h, v.projector_norm, v.projector_norm_bias, v.x, patches_n);
            try v.project(s, v.x, v.linear1, v.projected, tokens);
            try v.k.visionBiasGelu(s, v.projected, v.bias1, tokens, 4096);
            try v.project(s, v.projected, v.linear2, out, tokens);
        }
        try v.k.visionBiasAdd(s, out, v.bias2, tokens, 2048);
    }
};
