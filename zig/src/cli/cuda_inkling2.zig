//! `tensorfold run` on an Inkling 2 Mini checkpoint (`model_type == "inkling2_loop"`), for direct TTFT/ITL/tok/s benchmarking.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const inkling2 = @import("inkling2");

const native = inkling2.native;

/// True when `dir/config.json` names `model_type` `"inkling2_loop"`.
pub fn wants(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
    defer gpa.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22)) catch return false;
    defer gpa.free(text);
    const Head = struct { model_type: []const u8 = "" };
    const head = std.json.parseFromSlice(Head, gpa, text, .{ .ignore_unknown_fields = true }) catch return false;
    defer head.deinit();
    return std.mem.eql(u8, head.value.model_type, native.model_type);
}

pub const Options = struct {
    tokens: []const u32,
    max_tokens: usize,
    context: ?usize,
    drafts: bool = true,
    stop_eos: bool = true,
    report: ?[]const u8 = null,
    sampling: ?lanes.Sampling = null,
};

fn seconds(io: std.Io, since: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
}

fn hasMtpFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, "mtp.safetensors" }) catch return false;
    defer gpa.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

const default_sm72_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 79.0 },
    .{ .width = 2, .ms = 105.0 },
    .{ .width = 3, .ms = 131.0 },
    .{ .width = 4, .ms = 148.0 },
    .{ .width = 5, .ms = 154.0 },
    .{ .width = 6, .ms = 166.0 },
    .{ .width = 7, .ms = 178.0 },
    .{ .width = 8, .ms = 190.0 },
};

pub fn run(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, o: Options) !u8 {
    if (o.tokens.len == 0) return error.NoPromptTokens;
    const context = o.context orelse @max(@as(usize, 32768), o.tokens.len + o.max_tokens + 64);
    const load_t0 = std.Io.Clock.awake.now(io);
    const loaded = try native.open(gpa, io, ctx, dir, null, .{
        .context = context,
        .drafts = false,
    });
    defer loaded.deinit(loaded.ctx);

    const own = loaded.target;
    const use_dspark = o.drafts and own.weights.c.mtp != null and hasMtpFile(gpa, io, dir);
    var opened_drafter: ?native.OpenedDrafter = null;
    defer if (opened_drafter) |d| d.close(d.ctx);
    var drafted_wrap: ?lanes.drafted.Drafted = null;
    defer if (drafted_wrap) |*dw| dw.deinit();

    var run_backend = loaded.backend;
    var run_facts = loaded.facts;
    if (use_dspark) {
        opened_drafter = try native.openDrafter(gpa, io, loaded.ctx, dir, 0);
        drafted_wrap = try lanes.drafted.Drafted.init(gpa, loaded.backend, opened_drafter.?.drafter);
        run_backend = drafted_wrap.?.backend();
        run_facts = drafted_wrap.?.facts(loaded.facts);
        if (run_facts.window_costs.len == 0) run_facts.window_costs = &default_sm72_costs;
    }
    const load_seconds = seconds(io, load_t0);

    const count = @max(1, @min(o.max_tokens, context -| o.tokens.len));
    std.debug.print("Inkling 2 Mini HI2/CUDA: loaded in {d:.2}s ({d:.2} GiB weights), context {d}, xavier_mode={s}, dense_hi2={}, drafts={s}\n", .{
        load_seconds,
        @as(f64, @floatFromInt(own.weights.bytes)) / (1024.0 * 1024.0 * 1024.0),
        context,
        @tagName(own.kernels.xavier_mode),
        own.kernels.useDenseHi2(),
        if (use_dspark) "dspark" else "none",
    });

    const eos = [_]u32{own.weights.c.eos};
    var stream = try lanes.Stream.init(gpa, .{
        .id = "cli",
        .prompt = o.tokens,
        .max_new = @intCast(count),
        .eos = if (o.stop_eos) &eos else &.{},
        .sampling = o.sampling,
        .drafts = use_dspark,
    });
    defer stream.deinit(gpa);

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);

    var prefill_seconds: f64 = 0;
    var decode_seconds: f64 = 0;
    var rounds: u64 = 0;
    var drafted: u64 = 0;
    var accepted: u64 = 0;

    if (use_dspark) {
        var cfg = try lanes.Config.init(gpa, run_facts, loaded.rows, run_facts.drafts);
        defer cfg.deinit(gpa);
        var clock = lanes.backend.WallClock{ .io = io };
        var eng = lanes.Engine.init(gpa, &cfg, run_backend, clock.clock());
        defer eng.deinit();

        const t0 = std.Io.Clock.awake.now(io);
        try eng.addStream(&stream);
        prefill_seconds = seconds(io, t0);

        const t1 = std.Io.Clock.awake.now(io);
        while (eng.live.items.len > 0) try eng.step();
        decode_seconds = seconds(io, t1);

        try out.appendSlice(gpa, stream.emitted());
        rounds = stream.rounds;
        drafted = stream.drafted;
        accepted = stream.accepted;
    } else {
        const t0 = std.Io.Clock.awake.now(io);
        try loaded.backend.prefill(&stream);
        defer loaded.backend.release(&stream);
        const h0 = try loaded.backend.first(&stream, o.tokens.len);
        const first_tok = try loaded.backend.read(h0);
        prefill_seconds = seconds(io, t0);
        try out.append(gpa, first_tok);

        const t1 = std.Io.Clock.awake.now(io);
        while (out.items.len < count) {
            const prev = out.items[out.items.len - 1];
            if (o.stop_eos and prev == eos[0]) break;
            const pos = o.tokens.len + out.items.len;
            const h = try loaded.backend.queue(&stream, .{ .value = prev }, pos);
            const tok = try loaded.backend.read(h);
            try out.append(gpa, tok);
        }
        decode_seconds = seconds(io, t1);
    }

    var digest: [32]u8 = undefined;
    const text = try core.ids_json.write(gpa, out.items);
    defer gpa.free(text);
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    const steps: f64 = @floatFromInt(@max(1, out.items.len -| 1));
    const itl_ms = if (out.items.len > 1) decode_seconds * 1e3 / steps else 0.0;
    const dec_tps = if (out.items.len > 1 and decode_seconds > 0) steps / decode_seconds else 0.0;
    const pp_tps = @as(f64, @floatFromInt(o.tokens.len)) / prefill_seconds;
    if (use_dspark) {
        const apr = if (rounds > 0) @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(rounds)) else 0.0;
        std.debug.print(
            "tokens {d} sha {s} prefill {d:.4}s ({d:.2} tok/s, ttft {d:.4}s) decode {d:.4}s ({d:.2} tok/s, itl {d:.3} ms/tok) dspark rounds {d} drafted {d} accepted {d} ({d:.2}/round)\n",
            .{ out.items.len, hex[0..12], prefill_seconds, pp_tps, prefill_seconds, decode_seconds, dec_tps, itl_ms, rounds, drafted, accepted, apr },
        );
    } else {
        std.debug.print(
            "tokens {d} sha {s} prefill {d:.4}s ({d:.2} tok/s, ttft {d:.4}s) decode {d:.4}s ({d:.2} tok/s, itl {d:.3} ms/tok)\n",
            .{ out.items.len, hex[0..12], prefill_seconds, pp_tps, prefill_seconds, decode_seconds, dec_tps, itl_ms },
        );
    }
    std.debug.print("ids", .{});
    for (out.items) |t| std.debug.print(" {d}", .{t});
    std.debug.print("\n", .{});

    if (o.report) |path| {
        const report = .{
            .engine = "zig-cuda",
            .model_type = native.model_type,
            .xavier_mode = @tagName(own.kernels.xavier_mode),
            .dense_hi2 = own.kernels.useDenseHi2(),
            .drafts = if (use_dspark) "dspark" else "none",
            .rounds = rounds,
            .drafted = drafted,
            .accepted = accepted,
            .prompt_tokens = o.tokens.len,
            .generated_tokens = out.items.len,
            .tokens = out.items,
            .token_sha256 = hex,
            .load_seconds = load_seconds,
            .prefill_seconds = prefill_seconds,
            .ttft_seconds = prefill_seconds,
            .decode_seconds = decode_seconds,
            .prompt_tokens_per_second = pp_tps,
            .decode_tokens_per_second = dec_tps,
            .itl_ms = itl_ms,
            .context = context,
        };
        const json = try std.json.Stringify.valueAlloc(gpa, report, .{});
        defer gpa.free(json);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json });
    }
    return 0;
}
