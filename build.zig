const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const cpu_only = b.option(bool, "cpu_only", "Build CPU-only tests without CUDA") orelse false;
    const cuda_path = b.option([]const u8, "cuda_path", "CUDA toolkit path") orelse "/usr/local/cuda";

    const exe = b.addExecutable(.{
        .name = "orlm",
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });

    const opts = b.addOptions();
    opts.addOption(bool, "cpu_only", cpu_only);
    exe.root_module.addOptions("build_options", opts);

    exe.addIncludePath(b.path("cuda"));
    exe.linkLibC();

    if (!cpu_only) {
        exe.addObjectFile(b.path("cuda/build/liborlm_cuda.a"));
        exe.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib64", .{cuda_path}) });
        exe.linkSystemLibrary("cudart");
        exe.linkSystemLibrary("cublas");
        exe.linkSystemLibrary("stdc++");
        exe.linkSystemLibrary("m");
        exe.linkSystemLibrary("pthread");
    }

    b.installArtifact(exe);

    // Unit tests (can run locally in cpu_only mode or on node03 with CUDA)
    const unit_tests = b.addTest(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
    });
    unit_tests.root_module.addOptions("build_options", opts);
    unit_tests.addIncludePath(b.path("cuda"));
    unit_tests.linkLibC();
    if (!cpu_only) {
        unit_tests.addObjectFile(b.path("cuda/build/liborlm_cuda.a"));
        unit_tests.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib64", .{cuda_path}) });
        unit_tests.linkSystemLibrary("cudart");
        unit_tests.linkSystemLibrary("cublas");
        unit_tests.linkSystemLibrary("stdc++");
        unit_tests.linkSystemLibrary("m");
        unit_tests.linkSystemLibrary("pthread");
    }

    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_unit_tests.step);
}
