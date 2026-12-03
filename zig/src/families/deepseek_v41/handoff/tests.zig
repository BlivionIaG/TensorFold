//! The hand-off library's host tests: every module's declarations, then each test file.
const std = @import("std");

test {
    std.testing.refAllDecls(@import("geometry.zig"));
    std.testing.refAllDecls(@import("codec.zig"));
    std.testing.refAllDecls(@import("fp4.zig"));
    std.testing.refAllDecls(@import("plan.zig"));
    std.testing.refAllDecls(@import("export.zig"));
    std.testing.refAllDecls(@import("export_release.zig"));
    std.testing.refAllDecls(@import("metal.zig"));
    std.testing.refAllDecls(@import("import.zig"));
    std.testing.refAllDecls(@import("p2.zig"));
    std.testing.refAllDecls(@import("blob.zig"));
    std.testing.refAllDecls(@import("landing.zig"));
    std.testing.refAllDecls(@import("wire_peer.zig"));
    std.testing.refAllDecls(@import("synth.zig"));
    _ = @import("codec_test.zig");
    _ = @import("fp4_test.zig");
    _ = @import("plan_test.zig");
    _ = @import("roundtrip_test.zig");
    _ = @import("p2_test.zig");
    _ = @import("p2_accept_test.zig");
    _ = @import("guard_test.zig");
    _ = @import("native_roundtrip_test.zig");
    _ = @import("landing_test.zig");
    _ = @import("ring_test.zig");
}
