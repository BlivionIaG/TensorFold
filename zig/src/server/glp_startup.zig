//! The control vector a serve starts with: the file it reads, the checks that refuse one, and the line that reports it.

const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const glp = api.glp;
const json = @import("json");
const errors = @import("errors.zig");
const log = @import("log.zig");
const cfg = @import("checkpoint_config");
const cli_flag = @import("cli_flag.zig");

/// Whether this platform's engine steers: only the Metal engine is built with steering.
pub const steers = builtin.os.tag == .macos;

/// The flags the control vector adds to the server's own; a platform without steering refuses them by name.
pub const flags = [_]cli_flag.Flag{
    .{ .name = "--glp", .path = true, .native = true, .advertised = steers },
    .{ .name = "--glp-alpha", .native = true, .advertised = steers },
    .{ .name = "--glp-allow-request-alpha", .kind = .store_true, .native = true, .advertised = steers },
    .{ .name = "--glp-alpha-max", .native = true, .advertised = steers },
};

/// The model type of the family that takes a control vector: Qwen3.8-27B.
const steer_type = "qwen3_5";

/// The hidden size of that family: Qwen3.8-27B is 5120 wide.
const steer_hidden: usize = 5120;

/// The bytes a control vector file may hold; a 64-layer 5120-wide vector is about 1.3 MiB.
const file_limit: usize = 64 << 20;

/// Request-level control vector policy resolved from startup flags for HTTP admission and caching.
pub const RequestPolicy = struct {
    file_sha256: [32]u8,
    default_alpha: f32,
    max_alpha: f32,
    allow_request_alpha: bool = false,
};

/// What the --glp flags hold: the file the operator named, strength policy and the vector the file carries.
pub const Vec = struct {
    /// The file's path, as the operator wrote it (null: no file named).
    path: ?[]const u8 = null,
    /// The strength the operator gave (null: the file's own alpha_default is in force).
    alpha: ?f64 = null,
    /// Upper bound on per-request `glp_alpha` overrides (null: defaults to `alpha` when > 0).
    alpha_max: ?f64 = null,
    /// Opt-in flag permitting valid per-request `glp_alpha` values between 0 and `max_alpha`.
    allow_request_alpha: bool = false,
    /// The vector the file carries, read once at startup (null: the file was not read).
    vector: ?glp.Vector = null,
};

/// The --glp file with the path the operator gave; null when the operator named none.
pub fn withPath(g: ?Vec, path: []const u8) Vec {
    var out = g orelse Vec{};
    out.path = path;
    return out;
}

/// The --glp file with the strength the operator gave; null when the operator named none.
pub fn withAlpha(g: ?Vec, alpha: f64) Vec {
    var out = g orelse Vec{};
    out.alpha = alpha;
    return out;
}

/// Records `--glp-allow-request-alpha` while preserving any other startup steering fields.
pub fn withRequestAlpha(g: ?Vec) Vec {
    var out = g orelse Vec{};
    out.allow_request_alpha = true;
    return out;
}

/// Records `--glp-alpha-max` while preserving any other startup steering fields.
pub fn withAlphaMax(g: ?Vec, alpha_max: f64) Vec {
    var out = g orelse Vec{};
    out.alpha_max = alpha_max;
    return out;
}

/// Derives the server request policy from validated startup steering flags.
pub fn policy(g: ?Vec) ?RequestPolicy {
    const v = g orelse return null;
    const vec = v.vector orelse return null;
    const def = canonicalZero(alphaOf(v));
    const max_a: f32 = if (v.alpha_max) |m| @floatCast(m) else def;
    return .{ .file_sha256 = vec.file_sha256, .default_alpha = def, .max_alpha = max_a, .allow_request_alpha = v.allow_request_alpha };
}

/// Canonicalizes negative zero to positive zero.
fn canonicalZero(a: f32) f32 {
    return if (a == 0) 0 else a;
}

/// A finite strength above 0, as --glp-alpha gives it; null for anything else.
pub fn strength(v: []const u8) ?f64 {
    const x = @import("fields.zig").pyFloat(v) orelse return null;
    const applied: f32 = @floatCast(x);
    if (!std.math.isFinite(applied) or applied <= 0) return null;
    return x;
}

/// A finite non-negative strength (>= 0), accepted by --glp-alpha when per-request overrides are armed.
pub fn strengthNonNegative(v: []const u8) ?f64 {
    const x = @import("fields.zig").pyFloat(v) orelse return null;
    const applied: f32 = @floatCast(x);
    if (!std.math.isFinite(applied) or applied < 0) return null;
    return if (applied == 0) 0 else x;
}

/// Validates and parses optional per-request `glp_alpha` from an HTTP body, failing closed.
pub fn requestAlpha(pol_opt: ?RequestPolicy, cx: *errors.Cx, body: json.Value) errors.Refused!?f32 {
    const v = body.field("glp_alpha") orelse return null;
    const pol = pol_opt orelse return cx.refuse("glp_alpha is not enabled on this server: start with --glp and --glp-allow-request-alpha");
    if (!pol.allow_request_alpha) return cx.refuse("glp_alpha is not enabled on this server: start with --glp-allow-request-alpha");
    if (v != .int and v != .float) return cx.refuse("glp_alpha must be a finite number or null");
    const raw = v.float64() orelse return cx.refuse("glp_alpha must be a finite number or null");
    const alpha: f32 = @floatCast(raw);
    if (!std.math.isFinite(alpha) or alpha < 0 or alpha > pol.max_alpha) {
        return cx.fail(.request, "glp_alpha must be finite and between 0 and {d}", .{pol.max_alpha});
    }
    return canonicalZero(alpha);
}

/// Read the file the operator named and accept it; the message says why not, or null when it is read.
pub fn read(a: std.mem.Allocator, g: *?Vec) error{OutOfMemory}!?[]const u8 {
    const v = g.* orelse return null;
    const path = v.path orelse {
        if (v.allow_request_alpha) return "argument --glp-allow-request-alpha: needs --glp";
        if (v.alpha_max != null) return "argument --glp-alpha-max: needs --glp";
        return "argument --glp-alpha: needs --glp";
    };
    if (v.alpha_max != null and !v.allow_request_alpha) return "argument --glp-alpha-max: needs --glp-allow-request-alpha";
    if (v.alpha) |x| {
        const applied: f32 = @floatCast(x);
        if (!v.allow_request_alpha and applied <= 0) return "argument --glp-alpha: expected a finite strength above 0";
    }
    var why: glp.Why = .{};
    const loaded = load(a, path, v.alpha, &why) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return try std.fmt.allocPrint(a, "argument --glp: {s}", .{why.text()});
    };
    const default_alpha: f32 = canonicalZero(if (v.alpha) |x| @floatCast(x) else loaded.alpha);
    if (v.allow_request_alpha) {
        if (default_alpha == 0 and v.alpha_max == null) return "argument --glp-alpha 0: needs --glp-alpha-max when --glp-allow-request-alpha is set";
        const max_a: f32 = if (v.alpha_max) |m| @floatCast(m) else default_alpha;
        if (max_a < default_alpha) return "argument --glp-alpha-max: must be at least the default --glp-alpha";
    }
    g.* = .{ .path = path, .alpha = v.alpha, .alpha_max = v.alpha_max, .allow_request_alpha = v.allow_request_alpha, .vector = loaded };
    return null;
}

fn load(a: std.mem.Allocator, path: []const u8, alpha: ?f64, why: *glp.Why) error{ BadGlpFile, OutOfMemory }!glp.Vector {
    // The strings the reader hands back borrow the file's bytes, so those bytes stay as long as the vector.
    const bytes = std.Io.Dir.cwd().readFileAlloc(startupIo(), path, a, .limited(file_limit)) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        why.set("cannot read '{s}': {s}", .{ path, reason(e) });
        return error.BadGlpFile;
    };
    const vector = glp.read(a, bytes, why) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return error.BadGlpFile;
    };
    if (alpha == null and (!std.math.isFinite(vector.alpha) or vector.alpha <= 0)) {
        why.set("the file's own alpha_default is {d}; the strength must be above 0: pass --glp-alpha", .{vector.alpha});
        return error.BadGlpFile;
    }
    return vector;
}

/// Why a file could not be read, in words the operator reads.
fn reason(e: anyerror) []const u8 {
    return switch (e) {
        error.FileNotFound => "no such file",
        error.AccessDenied => "permission denied",
        error.IsDir => "the path is a directory",
        error.BadPathName => "the path is not a file name",
        error.NameTooLong => "the path is too long",
        error.StreamTooLong => "the file is over the size limit",
        else => "the file cannot be read",
    };
}

/// The io a startup file read uses: the process's own, since the flags are read before the server takes one.
fn startupIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

/// The control vector the engine applies, after the checks that refuse one.
pub fn engine(a: std.mem.Allocator, dir: []const u8, model_type: []const u8, backend: []const u8, g: ?Vec) error{ OutOfMemory, GlpRefused }!?api.glp.Glp {
    const v = g orelse return null;
    const vector = v.vector orelse return null;
    if (try refusal(a, dir, model_type, backend, v)) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return error.GlpRefused;
    }
    report(a, v);
    return api.glp.Glp{ .vector = vector, .alpha = alphaOf(v) };
}

/// Why this checkpoint cannot take the vector, as the operator reads it; null: it can.
pub fn refusal(a: std.mem.Allocator, dir: []const u8, model_type: []const u8, backend: []const u8, v: Vec) error{OutOfMemory}!?[]const u8 {
    const vector = v.vector orelse return null;
    // The family's own refusal comes first: a Gemma checkpoint is never steered, whatever the vector's shape.
    if (isGemma(model_type)) return "--glp: Gemma checkpoints are never steered: serve it without --glp";
    const model = modelOf(a, dir);
    var why: glp.Why = .{};
    if (model.hidden) |hidden| glp.checkModel(vector, hidden, model.repo, &why) catch {
        return try std.fmt.allocPrint(a, "--glp: {s}", .{why.text()});
    };
    glp.checkRevision(vector, model.repo, model.revision, &why) catch {
        return try std.fmt.allocPrint(a, "--glp: {s}", .{why.text()});
    };
    if (model.layers) |layers| {
        for (vector.layers) |l| {
            if (l.id >= layers) return try std.fmt.allocPrint(a, "--glp: the vector steers layer {d} of a model with {d} layers: its deepest layer is {d}", .{ l.id, layers, layers - 1 });
        }
    }
    if (!std.mem.eql(u8, model_type, steer_type)) return try std.fmt.allocPrint(a, "--glp: {s} checkpoints are not steered: only Qwen3.8-27B takes a control vector", .{model_type});
    if (model.hidden) |hidden| if (hidden != steer_hidden) return "--glp: this checkpoint is not Qwen3.8-27B: only the 5120-wide one takes a control vector";
    if (!metal(backend)) return try std.fmt.allocPrint(a, "--glp: only the Metal engine steers: this server runs the {s} engine", .{backendName(backend)});
    return null;
}

/// The checkpoint's hidden size, depth and provenance it came from, as the vector's own check needs them.
const Model = struct {
    /// The model's hidden size, when its config names one.
    hidden: ?usize = null,
    /// The model's number of blocks, when its config names one.
    layers: ?usize = null,
    /// The repo id the checkpoint came from ("Org/Name"), empty when it is not a cache snapshot.
    repo: []const u8 = "",
    /// The snapshot revision the checkpoint came from, empty when it is not a cache snapshot.
    revision: []const u8 = "",
};

fn modelOf(a: std.mem.Allocator, dir: []const u8) Model {
    const src = cachedSource(a, dir);
    var m: Model = .{ .repo = src.repo, .revision = src.revision };
    var problem: []const u8 = "";
    const bytes = (cfg.read(a, startupIo(), dir, &problem) catch null) orelse return m;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return m;
    if (doc != .object) return m;
    const text = if (doc.object.get("text_config")) |t| (if (t == .object) t else doc) else doc;
    if (text.object.get("hidden_size")) |v| {
        if (v == .integer and v.integer > 0) m.hidden = @intCast(v.integer);
    }
    if (text.object.get("num_hidden_layers") orelse doc.object.get("num_hidden_layers")) |v| {
        if (v == .integer and v.integer > 0) m.layers = @intCast(v.integer);
    }
    return m;
}

/// The repo id and revision a cached checkpoint came from; empty strings when not a cache snapshot.
fn cachedSource(a: std.mem.Allocator, dir: []const u8) struct { repo: []const u8, revision: []const u8 } {
    const at = std.mem.lastIndexOf(u8, dir, "models--") orelse return .{ .repo = "", .revision = "" };
    const rest = dir[at + "models--".len ..];
    const sep = std.mem.indexOf(u8, rest, "/snapshots/") orelse return .{ .repo = "", .revision = "" };
    const owner = rest[0..sep];
    const dash = std.mem.indexOf(u8, owner, "--") orelse return .{ .repo = "", .revision = "" };
    const tail = rest[sep + "/snapshots/".len ..];
    const rev = tail[0 .. std.mem.indexOfScalar(u8, tail, '/') orelse tail.len];
    const repo = std.fmt.allocPrint(a, "{s}/{s}", .{ owner[0..dash], owner[dash + 2 ..] }) catch "";
    return .{ .repo = repo, .revision = if (repo.len > 0) rev else "" };
}

/// Gemma checkpoints are never steered.
fn isGemma(model_type: []const u8) bool {
    return std.mem.startsWith(u8, model_type, "gemma");
}

/// The backend that steers: the Metal engine; the CUDA engines carry no control vector.
fn metal(backend: []const u8) bool {
    if (!steers) return false;
    return std.mem.eql(u8, backend, "auto") or std.mem.eql(u8, backend, "mlx");
}

/// The engine a backend names, as the operator reads it.
fn backendName(backend: []const u8) []const u8 {
    if (std.mem.eql(u8, backend, "auto")) return if (builtin.os.tag == .macos) "Metal" else "CUDA";
    if (std.mem.eql(u8, backend, "mlx")) return "Metal";
    if (std.mem.eql(u8, backend, "cuda")) return "CUDA";
    if (std.mem.eql(u8, backend, "rocm")) return "ROCm";
    return backend;
}

/// The strength in force: the operator's, or the file's own.
pub fn alphaOf(v: Vec) f32 {
    if (v.alpha) |x| return canonicalZero(@floatCast(x));
    return canonicalZero(v.vector.?.alpha);
}

/// The line that reports what is in force: the file (escaped), its SHA-256, that replies are steered, and the rest.
pub fn report(a: std.mem.Allocator, v: Vec) void {
    const vector = v.vector orelse return;
    const sha = std.fmt.bytesToHex(vector.sha256, .lower);
    const file_sha = std.fmt.bytesToHex(vector.file_sha256, .lower);
    const alpha = alphaOf(v);
    if (v.allow_request_alpha) {
        const max_a: f32 = if (v.alpha_max) |m| @floatCast(m) else alpha;
        log.line("glp {s}: control vector in \"{f}\" accepts request glp_alpha in [0, {d:.2}] (file sha256: {s}; alpha: {d:.2}; layers: {d} ({s}); base: {s}; tensor digest: {s})", .{
            if (alpha == 0) "armed" else "on",
            std.zig.fmtString(v.path orelse ""),
            max_a,
            file_sha[0..],
            alpha,
            vector.layers.len,
            layerIds(a, vector.layers),
            base(a, vector),
            fmt(a, "{s} ({s})", .{ sha[0..12], if (vector.claims_digest) "verified" else "the file claims none" }),
        });
    } else {
        log.line("glp on: replies are steered by the control vector in \"{f}\" (file sha256: {s}; alpha: {d:.2}; layers: {d} ({s}); base: {s}; tensor digest: {s})", .{
            std.zig.fmtString(v.path orelse ""),
            file_sha[0..],
            alpha,
            vector.layers.len,
            layerIds(a, vector.layers),
            base(a, vector),
            fmt(a, "{s} ({s})", .{ sha[0..12], if (vector.claims_digest) "verified" else "the file claims none" }),
        });
    }
    if (vector.transferred) log.line("warning: this vector was derived at {f}, not at {f}: it is applied at the residual stream", .{ std.zig.fmtString(vector.derived_at), std.zig.fmtString(vector.hook_point) });
}

/// The checkpoint the vector was derived from, with its revision when it names one; the file's own words, escaped.
fn base(a: std.mem.Allocator, v: glp.Vector) []const u8 {
    if (v.base_model.len == 0) return "an unnamed checkpoint";
    if (v.base_revision.len == 0) return fmt(a, "{f}", .{std.zig.fmtString(v.base_model)});
    return fmt(a, "{f} @ {f}", .{ std.zig.fmtString(v.base_model), std.zig.fmtString(v.base_revision) });
}

/// The layer ids a vector covers: "1-63" when they run and "1, 3, 5" when they do not.
fn layerIds(a: std.mem.Allocator, layers: []const glp.Layer) []const u8 {
    if (layers.len == 0) return "none";
    var run = true;
    for (layers, 0..) |l, i| if (i > 0 and l.id != layers[i - 1].id + 1) {
        run = false;
        break;
    };
    if (run) return fmt(a, "{d}-{d}", .{ layers[0].id, layers[layers.len - 1].id });
    var w: std.Io.Writer.Allocating = .init(a);
    for (layers, 0..) |l, i| {
        if (i > 0) w.writer.print(", ", .{}) catch {};
        w.writer.print("{d}", .{l.id}) catch {};
    }
    return w.toOwnedSlice() catch "?";
}

/// A formatted string, or a mark when the allocator says no.
fn fmt(a: std.mem.Allocator, comptime f: []const u8, args: anytype) []const u8 {
    return std.fmt.allocPrint(a, f, args) catch "?";
}
