//! The hand-off's named parts both ends derive from one `Shape`: neutral bf16/f32 values or main's Metal slot image.
const std = @import("std");
const g = @import("geometry.zig");

pub const chunk_bytes: u64 = 2 << 20;
pub const max_world = 8;

pub const Dtype = enum {
    bf16,
    f32,
    /// raw engine bytes (metal_native index keys: E2M1 codes and E8M0 scales as the slot holds them)
    u8,
    pub fn size(d: Dtype) u64 {
        return switch (d) {
            .f32 => 4,
            .bf16 => 2,
            .u8 => 1,
        };
    }
};

pub const Kind = enum { swa, carry, ring, comp, ixk, taps };

/// `neutral`: values any engine converts from (a CUDA producer's); `metal_native`: main's Metal slot image, raw bytes.
pub const Form = enum { neutral, metal_native };

/// The protocol 2 manifest's `layout` of a metal_native export: kv.Slot's regions and the target slot's taps ring.
pub const native_layout = "dsv41-metal-slot/1";

/// A metal_native slot's own sizes (metal/kv.zig, metal/target.zig; pinned by guard_test.zig).
pub const Native = struct {
    /// window + pipelines.max_rows; the part is one mirror half, slot order
    window_slots: u32 = 144,
    /// kv.index_key_bytes
    key_bytes: u32 = 68,
    /// the taps ring's rows (cfg.window): position p at row p % ring_rows
    ring_rows: u32 = 128,
    /// the ratio-2 carry: kv [2][head_dim] then score [2][head_dim], f32
    pub const carry_rows = 4;
};

pub const Spec = struct {
    layer: u32,
    kind: Kind,
    /// a comp / ixk part of a KV_SPLIT shard: its pages are the window's residue class
    split: bool = false,
    first_page: u32 = 0,
    rows: u32,
    cols: u32,
    dtype: Dtype,

    pub fn bytes(s: Spec) u64 {
        return @as(u64, s.rows) * s.cols * s.dtype.size();
    }

    pub fn name(s: Spec, buf: *[40]u8) []const u8 {
        const base = @tagName(s.kind);
        return switch (s.kind) {
            .comp, .ixk => std.fmt.bufPrint(buf, "{s}{s}@{d}", .{ base, if (s.split) ".split" else "", s.first_page }) catch unreachable,
            .swa, .ring, .taps => if (s.first_page == 0) std.fmt.bufPrint(buf, "{s}", .{base}) catch unreachable else std.fmt.bufPrint(buf, "{s}@{d}", .{ base, s.first_page }) catch unreachable,
            .carry => std.fmt.bufPrint(buf, "{s}", .{base}) catch unreachable,
        };
    }
};

pub const Parsed = struct { kind: Kind, split: bool, first_page: u32 };

pub fn parseName(name: []const u8) ?Parsed {
    var it = std.mem.splitScalar(u8, name, '@');
    const head = it.next().?;
    const page = it.next();
    if (it.next() != null) return null;
    var split = false;
    var kind_name = head;
    if (std.mem.endsWith(u8, head, ".split")) {
        split = true;
        kind_name = head[0 .. head.len - ".split".len];
    }
    const kind = std.meta.stringToEnum(Kind, kind_name) orelse return null;
    const paged = kind == .comp or kind == .ixk;
    if ((paged and page == null) or (kind == .carry and page != null) or (split and !paged)) return null;
    const first = if (page) |p| (std.fmt.parseInt(u32, p, 10) catch return null) else 0;
    if (page) |p| {
        if (p.len > 1 and p[0] == '0') return null; // one spelling a page
        if (!paged and first == 0) return null;
    }
    return .{ .kind = kind, .split = split, .first_page = first };
}

pub const Shape = struct {
    geo: g.Geometry = g.release,
    /// prompt tokens the state covers (the next position to decode)
    upto: u64,
    /// the producer this export is: shard `shard` of `shards` (1: whole)
    shard: u32 = 0,
    shards: u32 = 1,
    /// TF_DSV41_KV_SPLIT's residue sharding of the comp / index pages over the `shards` producers
    split: bool = false,
    /// the DSpark blocks' valid key rows (0: none ride)
    ds_rows: u32 = 0,
    /// the part size both ends agree on (the format's constant; tests shrink it to cut many windows from small states)
    chunk: u64 = chunk_bytes,
    form: Form = .neutral,
    native: Native = .{},

    pub fn check(s: Shape) error{ BadGeometry, BadShape }!void {
        try s.geo.check();
        if (s.upto == 0 or s.upto > 1 << 20 or s.chunk == 0 or s.chunk > chunk_bytes) return error.BadShape;
        if (s.shards == 0 or s.shards > max_world or s.shard >= s.shards) return error.BadShape;
        if (s.split != (s.shards > 1)) return error.BadShape;
        if (s.ds_rows > @min(s.upto, s.geo.window)) return error.BadShape;
        if (s.form == .metal_native) {
            // one producer's whole slot image; the drafter's rings are re-ingested from the taps, never sent
            const n = s.native;
            if (s.shards != 1 or s.ds_rows != 0 or n.window_slots < s.geo.window or n.key_bytes == 0 or n.ring_rows == 0) return error.BadShape;
            if (@as(u64, n.window_slots) * s.geo.head_dim * 2 > s.chunk) return error.BadShape;
        }
    }

    /// Compressed rows a part plan covers at a source: the completed groups, and in a slot image the row being filled.
    pub fn rows(s: Shape, source: u32) u64 {
        return s.geo.rowsOf(source, s.upto) + @intFromBool(s.form == .metal_native);
    }

    pub fn dtypeOf(s: Shape, kind: Kind) Dtype {
        return switch (kind) {
            .carry => .f32,
            .ixk => if (s.form == .metal_native) .u8 else .bf16,
            else => .bf16,
        };
    }

    pub fn windowRows(s: Shape) u32 {
        return @intCast(@min(s.upto, s.geo.window));
    }

    pub fn owns(s: Shape, page: u64) bool {
        return !s.split or page % s.shards == s.shard;
    }

    pub fn pages(s: Shape, source: u32) u64 {
        const pr = s.geo.pageRows(source);
        return (s.rows(source) + pr - 1) / pr;
    }

    pub fn cols(s: Shape, kind: Kind) u32 {
        return switch (kind) {
            .ixk => if (s.form == .metal_native) s.native.key_bytes else s.geo.index_dim,
            .taps => s.geo.tap_cols,
            else => s.geo.head_dim,
        };
    }

    /// Logical pages a comp / ixk part's window spans: `chunk_bytes` of this shard's pages.
    pub fn span(s: Shape, source: u32, kind: Kind) u32 {
        const page = @as(u64, s.geo.pageRows(source)) * s.cols(kind) * s.dtypeOf(kind).size();
        const per = @min(s.chunk, chunk_bytes) / page;
        return @as(u32, @intCast(@max(1, per))) * if (s.split) s.shards else 1;
    }

    pub fn ringRowsPerPart(s: Shape) u32 {
        const per = @min(s.chunk, chunk_bytes) / (@as(u64, s.geo.head_dim) * 2);
        return @intCast(@max(1, per));
    }

    /// Taps ring rows a part holds: a power of two of them within `chunk` (two of 64 rows for the release's ring).
    pub fn tapRowsPerPart(s: Shape) u32 {
        const per = @min(s.chunk, chunk_bytes) / (@as(u64, s.geo.tap_cols) * 2);
        return @intCast(std.math.floorPowerOfTwo(u64, @max(1, @min(per, s.native.ring_rows))));
    }
};

/// One owned logical page of a part: rows [row, row + n) of the source.
pub const Run = struct { page: u32, row: u64, n: u32 };

pub const Pages = struct {
    shape: Shape,
    source: u32,
    page: u64,
    end: u64,

    pub fn next(p: *Pages) ?Run {
        const pr: u64 = p.shape.geo.pageRows(p.source);
        const rows = p.shape.rows(p.source);
        while (p.page < p.end) {
            const pg = p.page;
            p.page += 1;
            if (!p.shape.owns(pg)) continue;
            return .{ .page = @intCast(pg), .row = pg * pr, .n = @intCast(@min(pr, rows - pg * pr)) };
        }
        return null;
    }
};

/// The pages of the part starting at `first_page`; null when that is not a part boundary of this shape.
pub fn partPages(shape: Shape, source: u32, kind: Kind, first_page: u32) ?Pages {
    const span = shape.span(source, kind);
    const total = shape.pages(source);
    if (first_page % span != 0 or first_page >= total) return null;
    return .{ .shape = shape, .source = source, .page = first_page, .end = @min(total, @as(u64, first_page) + span) };
}

pub fn partRows(shape: Shape, source: u32, kind: Kind, first_page: u32) u32 {
    var it = partPages(shape, source, kind, first_page) orelse return 0;
    var n: u32 = 0;
    while (it.next()) |r| n += r.n;
    return n;
}

/// The export's parts in model order (layer, then swa, carry, comp pages, ixk pages), owned by the caller's allocator.
pub fn specs(gpa: std.mem.Allocator, shape: Shape) ![]Spec {
    try shape.check();
    if (shape.form == .metal_native) return nativeSpecs(gpa, shape);
    var out: std.ArrayList(Spec) = .empty;
    errdefer out.deinit(gpa);
    const geo = shape.geo;
    const lead = shape.shard == 0;
    var layer: u32 = 0;
    const ring_step = shape.ringRowsPerPart();
    while (layer < geo.layers) : (layer += 1) {
        if (lead) {
            var first: u32 = 0;
            const win = shape.windowRows();
            while (first < win) : (first += ring_step) try out.append(gpa, .{ .layer = layer, .kind = .swa, .first_page = first, .rows = @min(ring_step, win - first), .cols = geo.head_dim, .dtype = .bf16 });
        }
        const src = geo.sourceIndex(layer) orelse continue;
        if (lead and geo.sources[src].ratio == 2) try out.append(gpa, .{ .layer = layer, .kind = .carry, .rows = 2, .cols = geo.head_dim, .dtype = .f32 });
        inline for (.{ Kind.comp, Kind.ixk }) |kind| {
            const span = shape.span(src, kind);
            var first: u32 = 0;
            while (first < shape.pages(src)) : (first += span) {
                const rows = partRows(shape, src, kind, first);
                if (rows > 0) try out.append(gpa, .{ .layer = layer, .kind = kind, .split = shape.split, .first_page = first, .rows = rows, .cols = shape.cols(kind), .dtype = .bf16 });
            }
        }
    }
    if (lead and shape.ds_rows > 0) {
        for (0..geo.mtp_layers) |i| {
            var first: u32 = 0;
            while (first < shape.ds_rows) : (first += ring_step) try out.append(gpa, .{ .layer = geo.layers + @as(u32, @intCast(i)), .kind = .ring, .first_page = first, .rows = @min(ring_step, shape.ds_rows - first), .cols = geo.head_dim, .dtype = .bf16 });
        }
    }
    return out.toOwnedSlice(gpa);
}

fn ringPartSpec(shape: Shape, layer: u32, kind: Kind, total: u32, first: u32) ?Spec {
    const step = shape.ringRowsPerPart();
    if (first >= total or first % step != 0) return null;
    return .{ .layer = layer, .kind = kind, .first_page = first, .rows = @min(step, total - first), .cols = shape.geo.head_dim, .dtype = .bf16 };
}

/// A metal_native slot image in snapshots.runs order: each layer's window, pool pages, key pages, carry; then the taps.
fn nativeSpecs(gpa: std.mem.Allocator, shape: Shape) ![]Spec {
    var out: std.ArrayList(Spec) = .empty;
    errdefer out.deinit(gpa);
    const geo = shape.geo;
    var layer: u32 = 0;
    while (layer < geo.layers) : (layer += 1) {
        try out.append(gpa, nativeFind(shape, layer, .{ .kind = .swa, .split = false, .first_page = 0 }).?);
        const src = geo.sourceIndex(layer) orelse continue;
        inline for (.{ Kind.comp, Kind.ixk }) |kind| {
            const span = shape.span(src, kind);
            var first: u32 = 0;
            while (first < shape.pages(src)) : (first += span) try out.append(gpa, nativeFind(shape, layer, .{ .kind = kind, .split = false, .first_page = first }).?);
        }
        if (geo.sources[src].ratio == 2) try out.append(gpa, nativeFind(shape, layer, .{ .kind = .carry, .split = false, .first_page = 0 }).?);
    }
    const step = shape.tapRowsPerPart();
    var first: u32 = 0;
    while (geo.tap_cols > 0 and first < shape.native.ring_rows) : (first += step) try out.append(gpa, nativeFind(shape, geo.layers, .{ .kind = .taps, .split = false, .first_page = first }).?);
    return out.toOwnedSlice(gpa);
}

/// A metal_native part's spec: rows and dtype are the slot's own (the taps ring rides as layer `geo.layers`).
fn nativeFind(shape: Shape, layer: u32, p: Parsed) ?Spec {
    const geo = shape.geo;
    const n = shape.native;
    const spec: Spec = .{ .layer = layer, .kind = p.kind, .first_page = p.first_page, .rows = 0, .cols = shape.cols(p.kind), .dtype = shape.dtypeOf(p.kind) };
    switch (p.kind) {
        .swa => if (layer < geo.layers and p.first_page == 0) return withRows(spec, n.window_slots),
        .carry => if (geo.sourceIndex(layer)) |s| if (geo.sources[s].ratio == 2) return withRows(spec, Native.carry_rows),
        .comp, .ixk => if (geo.sourceIndex(layer)) |s| if (!p.split) {
            const rows = partRows(shape, s, p.kind, p.first_page);
            if (rows > 0) return withRows(spec, rows);
        },
        .taps => if (layer == geo.layers and geo.tap_cols > 0 and p.first_page < n.ring_rows) {
            const step = shape.tapRowsPerPart();
            if (p.first_page % step == 0) return withRows(spec, @min(step, n.ring_rows - p.first_page));
        },
        .ring => {},
    }
    return null;
}

fn withRows(s: Spec, rows: u32) Spec {
    var out = s;
    out.rows = rows;
    return out;
}

/// The spec of one part a peer names, or null when this shape has no such part (wrong layer, page, shard, rows).
pub fn find(shape: Shape, layer: u32, name: []const u8) ?Spec {
    const p = parseName(name) orelse return null;
    if (shape.form == .metal_native) return nativeFind(shape, layer, p);
    const geo = shape.geo;
    const lead = shape.shard == 0;
    switch (p.kind) {
        .swa => if (lead and layer < geo.layers) return ringPartSpec(shape, layer, .swa, shape.windowRows(), p.first_page),
        .carry => if (lead) if (geo.sourceIndex(layer)) |s| if (geo.sources[s].ratio == 2) return .{ .layer = layer, .kind = .carry, .rows = 2, .cols = geo.head_dim, .dtype = .f32 },
        .ring => if (lead and shape.ds_rows > 0 and layer >= geo.layers and layer < geo.layers + geo.mtp_layers) return ringPartSpec(shape, layer, .ring, shape.ds_rows, p.first_page),
        .comp, .ixk => {
            const s = geo.sourceIndex(layer) orelse return null;
            if (p.split != shape.split) return null;
            const rows = partRows(shape, s, p.kind, p.first_page);
            if (rows == 0) return null;
            return .{ .layer = layer, .kind = p.kind, .split = p.split, .first_page = p.first_page, .rows = rows, .cols = shape.cols(p.kind), .dtype = .bf16 };
        },
        .taps => {},
    }
    return null;
}
