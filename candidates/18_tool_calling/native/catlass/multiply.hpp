#ifdef __DAV_CUBE__
using Column = Catlass::layout::ColumnMajor;
using Col = Gemm::GemmType<B, Column>;
using Update = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<D, D, Rows>,
                                      GemmShape<D, D, Rows>, Col, Mat, Out>;
using Scores = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<Rows, Rows, D>,
                                      GemmShape<Rows, Rows, D>, Mat, Col, Out>;
using Local = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<Rows, D, Rows>,
                                     GemmShape<Rows, D, Rows>, Mat, Mat, Out>;
struct Joint {
    using BF = LocalTensor<B>;
    using F = LocalTensor<float>;
    BF xa, xb, la, lb;
    F out;
    CATLASS_DEVICE explicit Joint(Arch::Resource<A2> &pool) {
        xa = pool.l1Buf.template GetBufferByByte<B>(0);
        xb = pool.l1Buf.template GetBufferByByte<B>(131072);
        la = pool.l0ABuf.template GetBufferByByte<B>(0);
        lb = pool.l0BBuf.template GetBufferByByte<B>(0);
        out = pool.l0CBuf.template GetBufferByByte<float>(0);
    }
    template <class Product, int M, int N, int K, bool Left, class L>
    CATLASS_DEVICE void load(int at, GlobalTensor<B> src, L layout) {
        using P = Product;
        // QK and PV reuse a region in L0B but must not share their L1 source.
        // The load to L1 may be issued before the preceding L0B move is complete.
        constexpr int extra = (!Left && K == 64 && M == 64) ? 16384 : 0;
        BF tmp = Left ? xa[at] : xb[at + extra];
        if constexpr (Left) {
            typename P::CopyGmToL1A pull;
            typename P::CopyL1ToL0A pack;
            auto l = P::LayoutAInL1::template MakeLayout<B>(M, K);
            pull(tmp, src, l, layout);
            fence<HardEvent::MTE2_MTE1>();
            pack(la[at], tmp, P::LayoutAInL0::template MakeLayout<B>(M, K), l);
        } else {
            typename P::CopyGmToL1B pull;
            typename P::CopyL1ToL0B pack;
            auto l = P::LayoutBInL1::template MakeLayout<B>(K, N);
            pull(tmp, src, l, layout);
            fence<HardEvent::MTE2_MTE1>();
            pack(lb[at], tmp, P::LayoutBInL0::template MakeLayout<B>(K, N), l);
        }
    }
    template <class Product, int M, int N, int K>
    CATLASS_DEVICE void product(int a, int b, int c, GlobalTensor<float> y) {
        typename Product::TileMmad mul;
        typename Product::CopyL0CToGm save;
        auto layout = Product::LayoutCInL0::MakeLayoutInL0C(MakeCoord(uint32_t(M), uint32_t(N)));
        fence<HardEvent::MTE1_M>();
        mul(out[c], la[a], lb[b], M, N, K, true, 3);
        save(y, out[c], R(M, N), layout, 3);
    }
    CATLASS_DEVICE void score(GlobalTensor<B> q, GlobalTensor<B> k, GlobalTensor<float> y) {
        load<Scores, 64, 64, 128, true>(16384, q, R(64, 128));
        load<Scores, 64, 64, 128, false>(16384, k, Column(128, 64));
        product<Scores, 64, 64, 128>(16384, 16384, 8192, y);
    }
    CATLASS_DEVICE void base(GlobalTensor<B> w, GlobalTensor<B> k) {
        load<DotTile, 64, 128, 128, true>(0, w, R(64, 128));
        load<Update, 128, 128, 64, true>(8192, k, Column(128, 64));
    }
    CATLASS_DEVICE void before(GlobalTensor<B> h, GlobalTensor<float> y) {
        load<DotTile, 64, 128, 128, false>(0, h, R(128, 128));
        product<DotTile, 64, 128, 128>(0, 0, 0, y);
    }
    CATLASS_DEVICE void history(GlobalTensor<float> y) {
        product<DotTile, 64, 128, 128>(16384, 0, 24576, y);
    }
    CATLASS_DEVICE void advance(GlobalTensor<B> dv, GlobalTensor<float> y) {
        load<Update, 128, 128, 64, false>(24576, dv, R(64, 128));
        product<Update, 128, 128, 64>(8192, 24576, 8192, y);
    }
    CATLASS_DEVICE void attend(GlobalTensor<B> p, GlobalTensor<B> v, GlobalTensor<float> y) {
        load<Local, 64, 128, 64, true>(24576, p, R(64, 64));
        load<Local, 64, 128, 64, false>(16384, v, R(64, 128));
        product<Local, 64, 128, 64>(24576, 16384, 24576, y);
    }
};
#endif
