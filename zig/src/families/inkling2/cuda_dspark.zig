//! CUDA DSpark adapter: committed target taps into per-stream speculative heads.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const dspark = @import("dspark.zig");
const engine = @import("loop_engine.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const prior = [_]f64{ 0.65, 0.50, 0.40, 0.30 };
const sm72_prior = [_]f64{ 0.80, 0.74, 0.68, 0.62, 0.56, 0.50, 0.44 };
const force_prior = [_]f64{ 0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.78 };

fn envBool(name: [*:0]const u8, default_val: bool) bool {
    const p = std.c.getenv(name) orelse return default_val;
    const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    if (s.len == 0) return default_val;
    return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false");
}

const Entry = struct {
    context: dspark.Context,
    held: [dspark.depth]u32 = undefined,
    probs: [dspark.depth]f32 = @splat(0),
    count: usize = 0,
    has_probs: bool = false,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target: *engine.Model,
    kernels: *engine.Kernels,
    context: u32,
    depth: u32 = 3,
    plain_guard: bool = true,
    use_force_prior: bool = false,
    lane: ?cuda.qmmf.Lane = null,
    weights: dspark.Weights,
    head: dspark.Head,
    entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,

    fn depthFromEnv(default_depth: u32) u32 {
        const p = std.c.getenv("TF_DSPARK_DEPTH") orelse return default_depth;
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        const parsed = std.fmt.parseInt(u32, s, 10) catch return default_depth;
        return @max(@as(u32, 1), @min(@as(u32, dspark.depth), parsed));
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *engine.Model, kernels: *engine.Kernels, s: cuda.Stream, target_dir: []const u8, dir: []const u8) !*Drafter {
        const out = try gpa.create(Drafter);
        errdefer gpa.destroy(out);
        const mtp = target.w.c.mtp orelse return error.DSparkNotConfigured;
        if (mtp.layers != 3 or mtp.q_heads != 24 or mtp.kv_heads != 8 or mtp.head_dim != 128 or
            mtp.inter != dspark.inter or mtp.window != 1024 or mtp.block != dspark.rows or
            mtp.rank != dspark.rank or mtp.rope_theta != 1e6 or mtp.taps_n != dspark.taps.len or
            !std.mem.eql(u32, mtp.taps[0..mtp.taps_n], &dspark.taps) or
            !mtp.local[0] or mtp.local[1] or !mtp.local[2])
            return error.UnsupportedDSparkConfig;
        const d = target.d;
        const cap = try d.currentCapability();
        const use_hi2 = cap < 80 and kernels.hi2 != null;
        var weights = if (use_hi2)
            try dspark.loadWith(gpa, io, d, target_dir, dir, target.w.c.text.vocab, target.w.c.text.unpadded_vocab, &kernels.hi2.?, s, target.w, kernels.xavier_mode)
        else
            try dspark.load(gpa, io, d, target_dir, dir, target.w.c.text.vocab, target.w.c.text.unpadded_vocab);
        errdefer weights.deinit(gpa);
        if (use_hi2) try weights.prepareFactored(gpa, d, &kernels.hi2.?, &kernels.draft.?, s, target.w.c.text.unpadded_vocab);
        var lane: ?cuda.qmmf.Lane = if (use_hi2) null else try cuda.qmmf.Lane.load(d, cap / 10);
        errdefer if (lane) |*l| l.unload();
        const target_ref: dspark.Target = if (use_hi2)
            .{ .w = target.w, .lane = null, .hi2 = &kernels.hi2.?, .hi2_mode = kernels.xavier_mode }
        else
            .{ .w = target.w, .lane = &lane.?, .unembed = weights.unembed };
        const head = try dspark.Head.initFor(gpa, d, &weights, &kernels.draft.?, &kernels.glue, target_ref, target.context, 1);
        const factored = weights.hi2_phi_i8 != null;
        out.* = .{
            .gpa = gpa,
            .target = target,
            .kernels = kernels,
            .d = d,
            .s = s,
            .context = @intCast(target.context),
            .depth = depthFromEnv(if (use_hi2) dspark.depth else 2),
            .plain_guard = envBool("TF_DSPARK_PLAIN_GUARD", if (factored) false else use_hi2),
            .use_force_prior = envBool("TF_DSPARK_FORCE_PRIOR", false),
            .lane = lane,
            .weights = weights,
            .head = head,
        };
        // A Head points at the owners, not the temporary values from load.
        out.head.w = &out.weights;
        if (out.lane) |*l| out.head.t.lane = l;
        return out;
    }

    pub fn deinit(out: *Drafter) void {
        out.s.synchronize() catch {};
        var it = out.entries.valueIterator();
        while (it.next()) |entry| {
            entry.*.context.deinit();
            out.gpa.destroy(entry.*);
        }
        out.entries.deinit(out.gpa);
        out.head.deinit(out.gpa);
        if (out.lane) |*l| l.unload();
        out.weights.deinit(out.gpa);
        out.gpa.destroy(out);
    }

    pub fn reserve(out: *Drafter, streams: u32) !void {
        if (streams > engine.max_slots) return error.Inkling2TooManyStreams;
        if (streams <= out.head.streams_cap) return;
        try out.s.synchronize();
        var next_head = try dspark.Head.initFor(out.gpa, out.d, &out.weights, &out.kernels.draft.?, &out.kernels.glue, out.head.t, out.context, streams);
        errdefer next_head.deinit(out.gpa);
        out.head.deinit(out.gpa);
        out.head = next_head;
        out.head.w = &out.weights;
        if (out.lane) |*l| out.head.t.lane = l;
    }

    pub fn drafter(out: *Drafter) dr.Drafter {
        return .{ .kind = "DSpark", .ptr = out, .vtable = &.{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .held = heldFn,
            .chances = chancesFn,
            .release = releaseFn,
        } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &dspark.taps;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const out = cast(ptr);
        const factored = out.weights.hi2_phi_i8 != null;
        return .{
            .depth = out.depth,
            .step_ms = if (factored) 1.0 else if (out.weights.hi2_unembed_i4 != null) 1.8 else if (out.head.t.hi2 != null) 2.8 else 4.2,
            .prior = if (out.use_force_prior) &force_prior else if (out.head.t.hi2 != null) &sm72_prior else &prior,
            .plain_guard = out.plain_guard,
            .fixed_block = true,
            .batched = true,
            .chances = factored,
            .copy_first = true,
            .stream_bytes = 2 * (@as(usize, 2 * dspark.local_ring) + dspark.globalRing(out.context)) * dspark.kv * 2 + dspark.hidden * 2,
        };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const out = cast(ptr);
        if (out.entries.contains(stream)) return error.DSparkStreamAlreadyOpen;
        if (out.entries.count() >= engine.max_slots) return error.Inkling2TooManyStreams;
        const entry = try out.gpa.create(Entry);
        errdefer out.gpa.destroy(entry);
        entry.* = .{ .context = try dspark.Context.init(out.d, out.context) };
        errdefer entry.context.deinit();
        try out.entries.put(out.gpa, stream, entry);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const out = cast(ptr);
        if (out.entries.fetchRemove(stream)) |owned| {
            out.s.synchronize() catch {};
            owned.value.context.deinit();
            out.gpa.destroy(owned.value);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const out = cast(ptr);
        for (items) |item| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (item.rows != null or f.ready != .none or f.space != .device or f.dtype != .bf16 or
                f.row_bytes != dspark.taps.len * dspark.hidden * 2 or f.rows == 0 or f.rows != item.follow.len)
                return error.DraftFeaturesUnsupported;
            try out.head.absorb(out.s, &entry.context, f.buffer + f.offset, item.start, f.rows);
            entry.count = 0;
            entry.has_probs = false;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const out = cast(ptr);
        if (items.len == 0 or items.len > engine.max_slots) return error.DSparkHoldGeometry;
        var contexts: [engine.max_slots]*dspark.Context = undefined;
        var pending: [engine.max_slots]u32 = undefined;
        var max_depth: usize = 0;
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            if (item.lanes != null or item.depth == 0 or item.depth > dspark.depth or
                item.position != entry.context.end + 1) return error.DSparkHoldGeometry;
            contexts[i] = &entry.context;
            pending[i] = item.pending;
            max_depth = @max(max_depth, item.depth);
        }
        var picks: [engine.max_slots * dspark.rows]u32 = undefined;
        var probs: [engine.max_slots * dspark.rows]f32 = undefined;
        const got_probs = try out.head.draftManyWithProbs(out.s, contexts[0..items.len], pending[0..items.len], max_depth, picks[0 .. items.len * dspark.rows], probs[0 .. items.len * dspark.rows]);
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream).?;
            @memcpy(entry.held[0..item.depth], picks[i * dspark.rows + 1 ..][0..item.depth]);
            if (got_probs) {
                @memcpy(entry.probs[0..item.depth], probs[i * dspark.rows ..][0..item.depth]);
                entry.has_probs = true;
            } else {
                entry.has_probs = false;
            }
            entry.count = item.depth;
        }
    }

    fn chancesFn(ptr: *anyopaque, stream: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        const entry = d.entries.get(stream) orelse return false;
        if (!entry.has_probs or entry.count == 0 or out.len > entry.count) return false;
        var reach: f64 = 1;
        for (out, entry.probs[0..out.len]) |*o, p| {
            reach *= @as(f64, p);
            o.* = reach;
        }
        return true;
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, destinations: []const []u32) anyerror!void {
        const out = cast(ptr);
        if (streams.len != destinations.len) return error.DraftHeldCount;
        for (streams, destinations) |stream, dest| {
            const entry = out.entries.get(stream) orelse return error.DraftStreamUnknown;
            if (dest.len > entry.count) return error.DraftHeldFewer;
            @memcpy(dest, entry.held[0..dest.len]);
        }
    }
};
