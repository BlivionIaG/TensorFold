//! DeepSeek-V4.1's hand-off library (families/deepseek_v41/handoff) and its host checks: no GPU, no checkpoint.
const std = @import("std");

fn root(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = target, .optimize = optimize, .link_libc = true });
    fabric.addImport("verbs", @import("tp.zig").verbsModule(b, target, optimize));
    // guard_test.zig reads kv/layout.zig, which names the sessions module
    const sessions = @import("sessions.zig").module(b, target, optimize);
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/handoff_host.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "fabric", .module = fabric },
        .{ .name = "sessions", .module = sessions },
    } });
}

pub fn steps(b: *std.Build) void {
    const host = b.addTest(.{ .root_module = root(b, b.graph.host, .Debug) });
    b.step("test-dsv41-handoff", "DeepSeek-V4.1 hand-off: neutral CUDA parts and main's Metal slot image over protocol 2 (host only)").dependOn(&b.addRunArtifact(host).step);
}
