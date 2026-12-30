#pragma once
#include "math.hpp"
#include <aclnn_flash_attention_score.h>
#include <aclnn_gelu_v2.h>

struct Picture {
    int patches;
    Mem pixels, positions, angles, features;
};

struct Visual : Math {
    const Weights &visual;
    explicit Visual(State &st) : Math(st), visual(st.visual) {}

    void linear(Mem x, Mem out, int m, int k, int n, const string &name) {
        auto q = quant(x, m, k);
        OP(s, QuantMatmulWeightNz, i8(q.values, {m, k}), nz(visual[name], n, k, true), fp(q.scale, {m}),
           bf(visual[name + ".s"], {n}), nullptr, nullptr, nullptr, nullptr,
           bf(visual[name + ".b"], {n}), false, true, 0, bf(out, {m, n}));
    }

    void normalize(Mem x, Mem y, int n, const string &name) {
        s.run("vnorm", {n}, {x, visual[name], visual[name + ".b"], y});
    }

    void feed_forward(Mem x, Mem y, int n, const string &name, bool merge) {
        int d = merge ? 4608 : 1152, f = merge ? 4608 : 4320;
        Mem lin = rows(n, f), act = rows(n, f);
        linear(x, lin, n, d, f, name + "linear_fc1");
        OP(s, GeluV2, bf(lin, {n, f}), merge ? 0 : 1, bf(act, {n, f}));
        linear(act, y, n, f, merge ? 5120 : d, name + "linear_fc2");
    }

    void encode(const Picture &pic) {
        int n = pic.patches;
        if (n < 4 || n % 4 || n > 65536)
            throw std::runtime_error("invalid image size");
        a.used = 0;
        Mem x = rows(n, 1152), q = rows(n, 1152), k = rows(n, 1152), v = rows(n, 1152);
        Mem attended = rows(n, 1152), rot = a.get(n * 72 * 4);
        TRY(aclrtMemcpy(rot, n * 72 * 4, pic.angles, n * 72 * 4, ACL_MEMCPY_HOST_TO_DEVICE));
        size_t mark = a.used;
        constexpr int block = 4096;
        // Keep attention over the entire image. Bound scratch memory for all row-wise ops.
        for (int j = 0; j < n; j += block) {
            int m = std::min(block, n - j);
            a.used = mark;
            Mem input = rows(m, 1536), pos = rows(m, 1152), patch = rows(m, 1152);
            TRY(aclrtMemcpy(input, m * 3072, pic.pixels + j * 3072, m * 3072,
                            ACL_MEMCPY_HOST_TO_DEVICE));
            TRY(aclrtMemcpy(pos, m * 2304, pic.positions + j * 2304, m * 2304,
                            ACL_MEMCPY_HOST_TO_DEVICE));
            Tensor weight(visual["patch"], ACL_BF16, {1536, 1152}, {1, 1536}, {96, 72, 16, 16});
            OP(s, MatmulWeightNz, bf(input, {m, 1536}), weight, bf(patch, {m, 1152}), 0);
            s.run("vpatch", {m}, {patch, pos, visual["patch.b"], x + j * 2304});
            TRY(aclrtSynchronizeStream(s.stream));
        }
        for (int i = 0; i < 27; i++) {
            string p = "blocks." + to_string(i) + ".";
            for (int j = 0; j < n; j += block) {
                int m = std::min(block, n - j), offset = j * 2304;
                a.used = mark;
                Mem y = rows(m, 1152), proj = rows(m, 3456);
                normalize(x + offset, y, m, p + "norm1");
                linear(y, proj, m, 1152, 3456, p + "attn.qkv");
                s.run("vrotate", {m}, {proj, rot + j * 288, q + offset, k + offset, v + offset});
            }
            a.used = mark;
            Shape dims{1, n, 16, 72}, aux{1, 16, n, 8};
            char layout[] = "BSND";
            OP(s, FlashAttentionScore, bf(q, dims), bf(k, dims), bf(v, dims), nullptr, nullptr, nullptr,
               nullptr, nullptr, 0.11785113019775793, 1., 2147483647, 2147483647, 16, layout, 0, 0,
               fp(a.get(n * 16 * 8 * 4), aux), fp(a.get(n * 16 * 8 * 4), aux), nullptr,
               bf(attended, dims));
            for (int j = 0; j < n; j += block) {
                int m = std::min(block, n - j), off = j * 2304;
                a.used = mark;
                Mem y = rows(m, 1152), z = rows(m, 1152);
                linear(attended + off, y, m, 1152, 1152, p + "attn.proj");
                s.run("vadd", {m}, {y, x + off, nullptr, x + off});
                normalize(x + off, z, m, p + "norm2");
                feed_forward(z, y, m, p + "mlp.", false);
                s.run("vadd", {m}, {y, x + off, nullptr, x + off});
            }
        }
        for (int j = 0; j < n; j += block) {
            int m = std::min(block, n - j);
            a.used = mark;
            Mem y = rows(m, 1152), out = rows(m / 4, Hidden);
            normalize(x + j * 2304, y, m, "merger.norm");
            feed_forward(y, out, m / 4, "merger.", true);
            TRY(aclrtSynchronizeStream(s.stream));
            TRY(aclrtMemcpy(pic.features + j * 2560, m * 2560, out, m * 2560,
                            ACL_MEMCPY_DEVICE_TO_HOST));
        }
    }
};
