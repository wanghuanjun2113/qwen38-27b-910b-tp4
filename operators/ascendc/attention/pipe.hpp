// All offsets in L1 are byte offsets. Two query tiles can stay resident. Two or
// three page pairs are in flight, each consumed only after both loads finish.
#ifdef __DAV_CUBE__
struct Cube {
    using MatB = LocalTensor<B>;
    MatB q, p, keys[Stages], values[Stages], a[2], b[2];
    F result;
    int m, rounded;
    CATLASS_DEVICE Cube(Arch::Resource<A2> &pool, int rows, int pad) : m(rows), rounded(pad) {
        q = pool.l1Buf.template GetBufferByByte<B>(0);
        p = pool.l1Buf.template GetBufferByByte<B>(M * D * 4);
        for (int j = 0; j < Stages; j++) {
            keys[j] = pool.l1Buf.template GetBufferByByte<B>(M * (N + 2 * D) * 2 + j * D * N * 4);
            values[j] = pool.l1Buf.template GetBufferByByte<B>(M * (N + 2 * D) * 2 + j * D * N * 4 +
                                                               D * N * 2);
            SetFlag<HardEvent::MTE1_MTE2>(j);
        }
        static_assert((M * (D * 2 + N) * 2 + Stages * D * N * 4) <= A2::L1_SIZE);
        for (int i = 0; i < 2; i++) {
            a[i] = pool.l0ABuf.template GetBufferByByte<B>(i * 32768);
            b[i] = pool.l0BBuf.template GetBufferByByte<B>(i * 32768);
            SetFlag<HardEvent::M_MTE1>(i);
        }
        result = pool.l0CBuf.template GetBufferByByte<float>(0);
        SetFlag<HardEvent::MTE1_MTE2>(4);
    }
    CATLASS_DEVICE void drain() {
        for (int j = 0; j < Stages; j++)
            WaitFlag<HardEvent::MTE1_MTE2>(j);
        for (int i = 0; i < 2; i++)
            WaitFlag<HardEvent::M_MTE1>(i);
        WaitFlag<HardEvent::MTE1_MTE2>(4);
    }
    CATLASS_DEVICE void queries(GlobalTensor<B> src, int i) {
        QKDot::CopyGmToL1A load;
        load(q[i * M * D], src, QKDot::LayoutAInL1::MakeLayout<B>(rounded, D), R(m, D));
    }
    CATLASS_DEVICE void prefetch(int j, GlobalTensor<B> k, GlobalTensor<B> v) {
        WaitFlag<HardEvent::MTE1_MTE2>(j);
        QKDot::CopyGmToL1B loadK;
        PVDot::CopyGmToL1B loadV;
        loadK(keys[j], k, QKDot::LayoutBInL1::MakeLayout<B>(D, N), NZ::MakeLayout<B>(D, N));
        loadV(values[j], v, PVDot::LayoutBInL1::MakeLayout<B>(N, D), ZN::MakeLayout<B>(N, D));
        SetFlag<HardEvent::MTE2_MTE1>(j);
    }
    template <class Product, int K, int Width>
    CATLASS_DEVICE void multiply(MatB x, MatB w, GlobalTensor<float> output) {
        typename Product::CopyL1ToL0A readA;
        typename Product::CopyL1ToL0B readB;
        typename Product::TileMmad multiply;
        typename Product::CopyL0CToGm store;
        auto la = Product::LayoutAInL1::template MakeLayout<B>(rounded, K);
        auto lb = Product::LayoutBInL1::template MakeLayout<B>(K, Width);
        auto aa = Product::LayoutAInL0::template MakeLayout<B>(rounded, K / 2);
        auto bb = Product::LayoutBInL0::template MakeLayout<B>(K / 2, Width);
        auto cc =
            Product::LayoutCInL0::MakeLayoutInL0C(MakeCoord(uint32_t(rounded), uint32_t(Width)));
        for (int t = 0; t < 2; t++) {
            WaitFlag<HardEvent::M_MTE1>(t);
            readA(a[t], x[la.GetOffset(MakeCoord(0u, uint32_t(t * K / 2)))], aa, la);
            readB(b[t], w[lb.GetOffset(MakeCoord(uint32_t(t * K / 2), 0u))], bb, lb);
            SetFlag<HardEvent::MTE1_M>(t);
            WaitFlag<HardEvent::MTE1_M>(t);
            multiply(result, a[t], b[t], rounded, Width, K / 2, t == 0, t == 1 ? 3 : 2);
            SetFlag<HardEvent::M_MTE1>(t);
        }
        store(output, result, R(m, Width), cc, 3);
    }
    CATLASS_DEVICE void key(int j, GlobalTensor<float> out, int i) {
        if (i == 0)
            WaitFlag<HardEvent::MTE2_MTE1>(j);
        multiply<QKDot, D, N>(q[i * M * D], keys[j], out);
    }
    CATLASS_DEVICE void value(int j, GlobalTensor<B> input, GlobalTensor<float> out, bool last) {
        WaitFlag<HardEvent::MTE1_MTE2>(4);
        PVDot::CopyGmToL1A load;
        load(p, input, PVDot::LayoutAInL1::MakeLayout<B>(rounded, N), R(m, N));
        SetFlag<HardEvent::MTE2_MTE1>(4);
        WaitFlag<HardEvent::MTE2_MTE1>(4);
        multiply<PVDot, N, D>(p, values[j], out);
        SetFlag<HardEvent::MTE1_MTE2>(4);
        if (last)
            SetFlag<HardEvent::MTE1_MTE2>(j);
    }
};
#endif
