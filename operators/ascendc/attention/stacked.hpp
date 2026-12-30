#ifdef __DAV_CUBE__
struct TwinCube {
    using BF = LocalTensor<B>;
    BF q[2], tile[4], p[2], a[2], b[2];
    F result;
    CATLASS_DEVICE explicit TwinCube(Arch::Resource<A2> &pool) {
        constexpr int bytes = M * D * 2, panel = N * D * 2;
        static_assert(2 * bytes + 4 * panel + 4 * SS <= A2::L1_SIZE);
        for (int i = 0; i < 4; i++) {
            tile[i] = pool.l1Buf.template GetBufferByByte<B>(2 * bytes + i * panel);
            SetFlag<HardEvent::MTE1_MTE2>(i);
        }
        for (int i = 0; i < 2; i++) {
            q[i] = pool.l1Buf.template GetBufferByByte<B>(i * bytes);
            p[i] = pool.l1Buf.template GetBufferByByte<B>(2 * bytes + 4 * panel + i * SS * 2);
            a[i] = pool.l0ABuf.template GetBufferByByte<B>(i * 32768);
            b[i] = pool.l0BBuf.template GetBufferByByte<B>(i * 32768);
            SetFlag<HardEvent::M_MTE1>(i);
            SetFlag<HardEvent::MTE1_MTE2>(4 + i);
        }
        result = pool.l0CBuf.template GetBufferByByte<float>(0);
    }
    CATLASS_DEVICE void drain() {
        for (int i = 0; i < 2; i++)
            WaitFlag<HardEvent::M_MTE1>(i);
        for (int i = 0; i < 6; i++)
            WaitFlag<HardEvent::MTE1_MTE2>(i);
    }
    CATLASS_DEVICE void queries(GlobalTensor<B> x) {
        QKDot::CopyGmToL1A load;
        for (int i = 0; i < 2; i++)
            load(q[i], x[i * M * D], QKDot::LayoutAInL1::MakeLayout<B>(M, D), R(M, D));
    }
    CATLASS_DEVICE void key(GlobalTensor<B> k, int id) {
        WaitFlag<HardEvent::MTE1_MTE2>(id);
        QKDot::CopyGmToL1B load;
        load(tile[id], k, QKDot::LayoutBInL1::MakeLayout<B>(D, N), NZ::MakeLayout<B>(D, N));
        SetFlag<HardEvent::MTE2_MTE1>(id);
    }
    CATLASS_DEVICE void value(GlobalTensor<B> v, GlobalTensor<B> prob, int id, bool pull) {
        if (pull) {
            WaitFlag<HardEvent::MTE1_MTE2>(id);
            PVDot::CopyGmToL1B loadV;
            loadV(tile[id], v, PVDot::LayoutBInL1::MakeLayout<B>(N, D), ZN::MakeLayout<B>(N, D));
        }
        WaitFlag<HardEvent::MTE1_MTE2>(4 + id % 2);
        PVDot::CopyGmToL1A loadP;
        loadP(p[id % 2], prob, PVDot::LayoutAInL1::MakeLayout<B>(M, N), R(M, N));
        SetFlag<HardEvent::MTE2_MTE1>(4 + id % 2);
    }
    template <class Product, int K, int Width>
    CATLASS_DEVICE void mm(BF x, BF w, GlobalTensor<float> output, bool first, bool last) {
        typename Product::CopyL1ToL0A readA;
        typename Product::CopyL1ToL0B readB;
        typename Product::TileMmad multiply;
        typename Product::CopyL0CToGm store;
        auto la = Product::LayoutAInL1::template MakeLayout<B>(M, K);
        auto lb = Product::LayoutBInL1::template MakeLayout<B>(K, Width);
        auto aa = Product::LayoutAInL0::template MakeLayout<B>(M, K / 2);
        auto bb = Product::LayoutBInL0::template MakeLayout<B>(K / 2, Width);
        auto cc = Product::LayoutCInL0::MakeLayoutInL0C(MakeCoord(uint32_t(M), uint32_t(Width)));
        for (int t = 0; t < 2; t++) {
            WaitFlag<HardEvent::M_MTE1>(t);
            readA(a[t], x[la.GetOffset(MakeCoord(0u, uint32_t(t * K / 2)))], aa, la);
            readB(b[t], w[lb.GetOffset(MakeCoord(uint32_t(t * K / 2), 0u))], bb, lb);
            SetFlag<HardEvent::MTE1_M>(t);
            WaitFlag<HardEvent::MTE1_M>(t);
            multiply(result, a[t], b[t], M, Width, K / 2, first && t == 0, last && t == 1 ? 3 : 2);
            SetFlag<HardEvent::M_MTE1>(t);
        }
        if (last)
            store(output, result, R(M, Width), cc, 3);
    }
    CATLASS_DEVICE void scores(GlobalTensor<B> k, GlobalTensor<int32_t> pages, int count,
                               GlobalTensor<float> dest) {
        key(k[pages.GetValue(0) * N * D], 0);
        for (int j = 0; j < count; j++) {
            if (j + 1 < count)
                key(k[pages.GetValue(j + 1) * N * D], j + 1);
            WaitFlag<HardEvent::MTE2_MTE1>(j);
            mm<QKDot, D, N>(q[0], tile[j], dest[j * SS], true, true);
            mm<QKDot, D, N>(q[1], tile[j], dest[(PACK + j) * SS], true, true);
            SetFlag<HardEvent::MTE1_MTE2>(j);
        }
    }
    CATLASS_DEVICE void weighted(GlobalTensor<B> v, GlobalTensor<int32_t> pages, GlobalTensor<B> prob,
                                 int count, GlobalTensor<float> dest) {
        for (int h = 0; h < 2; h++) {
            int first = h * PACK * SS;
            value(v[pages.GetValue(0) * N * D], prob[first], 0, !h);
            for (int j = 0; j < count; j++) {
                if (j + 1 < count)
                    value(v[pages.GetValue(j + 1) * N * D], prob[first + (j + 1) * SS], j + 1, !h);
                WaitFlag<HardEvent::MTE2_MTE1>(4 + j % 2);
                mm<PVDot, N, D>(p[j % 2], tile[j], dest[h * OO], j == 0, j == count - 1);
                if (h)
                    SetFlag<HardEvent::MTE1_MTE2>(j);
                SetFlag<HardEvent::MTE1_MTE2>(4 + j % 2);
            }
        }
    }
};
#endif
