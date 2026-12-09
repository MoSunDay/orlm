const std = @import("std");
const gguf = @import("gguf.zig");
const tokenizer = @import("tokenizer.zig");
const chat_template = @import("chat_template.zig");

test "chat_template basic formatting" {
    const allocator = std.testing.allocator;
    const msgs = [_]chat_template.ChatMessage{
        .{ .role = "system", .content = "You are a helpful assistant." },
        .{ .role = "user", .content = "Write a quicksort in Zig." },
    };
    const rendered = try chat_template.applyChatTemplate(allocator, &msgs, .{
        .enable_thinking = true,
        .reasoning_effort = "medium",
    });
    defer allocator.free(rendered);

    const expected = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a quicksort in Zig.<|im_end|>\n<|im_start|>assistant\n<think>\n";
    try std.testing.expectEqualStrings(expected, rendered);
}

test "gguf and tokenizer golden vectors if model present" {
    const allocator = std.testing.allocator;
    const model_path = "/opt/models/Qwen3.8-27B-UD-Q4_K_M.gguf";
    var gf = gguf.GgufFile.open(allocator, model_path) catch |err| {
        if (err == error.FileNotFound) return; // local dev box without model
        return err;
    };
    defer gf.close();

    try std.testing.expectEqual(@as(u32, 64), gf.config.block_count);
    try std.testing.expectEqual(@as(u32, 1), gf.config.nextn_predict_layers);
    try std.testing.expectEqual(@as(u32, 5120), gf.config.embedding_length);
    try std.testing.expectEqual(@as(u32, 16), gf.config.numAttnLayers());
    try std.testing.expectEqual(@as(u32, 48), gf.config.numRecrLayers());

    var tok = try tokenizer.Tokenizer.init(allocator, &gf);
    defer tok.deinit();

    const Case = struct { text: []const u8, expected: []const i32 };
    const cases = [_]Case{
        .{
            .text = "The capital of France is",
            .expected = &.{ 760, 6511, 314, 9338, 369 },
        },
        .{
            .text = "Hello, world! 1234567890",
            .expected = &.{ 9419, 11, 1814, 0, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 15 },
        },
        .{
            .text = "你好世界！这是一个测试。Zig + CUDA 推理引擎。",
            .expected = &.{ 109266, 96748, 6115, 109455, 99449, 1710, 57, 339, 478, 52965, 220, 111892, 104170, 1710 },
        },
        .{
            .text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a quicksort in Zig.<|im_end|>\n<|im_start|>assistant\n<think>\n",
            .expected = &.{ 248045, 8678, 198, 2523, 513, 264, 10631, 17313, 13, 248046, 198, 248045, 846, 198, 7734, 264, 3841, 6646, 303, 71253, 13, 248046, 198, 248045, 74455, 198, 248068, 198 },
        },
        .{
            .text = "def fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n",
            .expected = &.{ 727, 15336, 1393, 1590, 198, 262, 460, 307, 413, 307, 2564, 220, 16, 745, 15336, 1393, 12, 16, 8, 478, 15336, 1393, 12, 17, 8, 198 },
        },
    };

    for (cases) |tc| {
        const ids = try tok.encode(allocator, tc.text, true);
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(i32, tc.expected, ids);

        const decoded = try tok.decode(allocator, ids);
        defer allocator.free(decoded);
        try std.testing.expectEqualStrings(tc.text, decoded);
    }
}
