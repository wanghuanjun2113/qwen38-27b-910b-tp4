// Retain the most recent contiguous run of the left operand. The two
// ping-pong events protect every tile even when its slot is reused later.
using namespace AscendC;
struct Across : Gemm::Block::GemmIdentityBlockSwizzle<1, 0> {
    CATLASS_DEVICE GemmCoord GetBlockCoord(uint32_t task) {
        uint32_t n = this->loopsMN.column(), m = this->loopsMN.row();
        uint32_t core = task % 20, step = task / 20, total = n * m, extra = total % 20;
        uint32_t seq = core * (total / 20) + (core < extra ? core : extra) + step;
        uint32_t row = seq / n, col = seq % n;
        return GemmCoord{row, col, 0};
    }
};
template <class Storage> struct KeepInput {
    using ArchTag = A2;
    using L1TileShape = GemmShape<128, 256, 512>;
    using ElementA = int8_t;
    using ElementB = int8_t;
    using ElementC = int32_t;
    using ElementAccumulator = int32_t;
    using LayoutA = layout::RowMajor;
    using LayoutB = Storage;
    using LayoutC = layout::RowMajor;
    using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsyncWithCallback<1, 2, 2, 2, 1, true, false>;
    using Typed =
        Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, GemmShape<128, 256, 128>,
                               Rows<ElementA>, Gemm::GemmType<int8_t, Storage>, Rows<ElementC>>;
    using L1A = typename Typed::LayoutAInL1;
    using L1B = typename Typed::LayoutBInL1;
    using L0A = typename Typed::LayoutAInL0;
    using L0B = typename Typed::LayoutBInL0;
    using L0C = typename Typed::LayoutCInL0;
    using Input = GlobalTensor<int8_t>;
    using Output = GlobalTensor<int32_t>;
    using Tile = LocalTensor<int8_t>;
    static constexpr uint32_t M = 128, N = 256, K = 512, Inner = 128;
    static constexpr uint32_t Space = (A2::L1_SIZE - 2 * N * K) / (M * K);
    static_assert(Space >= 3);
    Tile left, right[2], a[2], b[2];
    LocalTensor<int32_t> acc;
    typename Typed::CopyGmToL1A pullA;
    typename Typed::CopyGmToL1B pullB;
    typename Typed::CopyL1ToL0A intoA;
    typename Typed::CopyL1ToL0B intoB;
    typename Typed::CopyL0CToGm write;
    typename Typed::TileMmad mul;
    uint32_t nextA = 0, nextB = 0, head = 0, read = 0, tail = 0;
    uint64_t previous = 0;
    uint32_t sx = 0, sw = 0, span = 0, columns = 0;
    bool valid = false, first = false, last = false;
    Output destination;
    LayoutC output_layout;
    Callback acquire, ready;
    CATLASS_DEVICE explicit KeepInput(Arch::Resource<A2> &res) {
        for (int j = 0; j < 2; j++) {
            right[j] = res.l1Buf.template GetBufferByByte<int8_t>(Space * M * K + j * N * K);
            a[j] = res.l0ABuf.template GetBufferByByte<int8_t>(j * 32768);
            b[j] = res.l0BBuf.template GetBufferByByte<int8_t>(j * 32768);
            SetFlag<HardEvent::MTE1_MTE2>(j);
            SetFlag<HardEvent::M_MTE1>(j);
        }
        left = res.l1Buf.template GetBufferByByte<int8_t>(0);
        for (int j = 0; j < 2; j++)
            SetFlag<HardEvent::MTE1_MTE2>(j + 2);
        acc = res.l0CBuf.template GetBufferByByte<int32_t>(0);
    }
    CATLASS_DEVICE ~KeepInput() {
        SynchronizeBlock();
        for (int j = 0; j < 4; j++)
            WaitFlag<HardEvent::MTE1_MTE2>(j);
        for (int j = 0; j < 2; j++)
            WaitFlag<HardEvent::M_MTE1>(j);
    }
    CATLASS_DEVICE void consume() {
        const auto ax = L1A::template MakeLayout<int8_t>(M, K);
        const auto wx = L1B::template MakeLayout<int8_t>(K, N);
        const auto al = L0A::template MakeLayout<int8_t>(M, Inner);
        const auto wl = L0B::template MakeLayout<int8_t>(Inner, columns);
        for (uint32_t j = 0; j < span; j += Inner) {
            int slot = (j / Inner) % 2;
            WaitFlag<HardEvent::M_MTE1>(slot);
            if (!j)
                WaitFlag<HardEvent::MTE2_MTE1>(sx);
            intoA(a[slot], left[read * M * K + ax.GetOffset(MakeCoord(0u, j))], al, ax);
            if (j + Inner == span)
                SetFlag<HardEvent::MTE1_MTE2>(sx);
            if (!j)
                WaitFlag<HardEvent::MTE2_MTE1>(sw + 2);
            intoB(b[slot], right[sw][wx.GetOffset(MakeCoord(j, 0u))], wl, wx);
            if (j + Inner == span)
                SetFlag<HardEvent::MTE1_MTE2>(sw + 2);
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            mul(acc, a[slot], b[slot], M, columns, Inner, first && !j,
                (last && j + Inner == span) ? 3 : 2);
            SetFlag<HardEvent::M_MTE1>(slot);
        }
        if (last) {
            acquire();
            write(destination, acc, output_layout, L0C::MakeLayoutInL0C(MakeCoord(M, columns)), 3);
            ready();
        }
    }
    CATLASS_DEVICE void SynchronizeBlock() {
        if (valid) {
            consume();
            valid = false;
        }
    }
    CATLASS_DEVICE void operator()(const Input &x, const LayoutA &lx, const Input &w,
                                   const LayoutB &lw, const Output &y, const LayoutC &ly,
                                   const GemmCoord &shape, const Callback &before,
                                   const Callback &after) {
        uint32_t tiles = (shape.k() + K - 1) / K;
        uint64_t addr = reinterpret_cast<uint64_t>(x.GetPhyAddr());
        uint32_t capacity = tiles < Space ? tiles : Space;
        bool reuse = previous == addr && previous;
        previous = addr;
        // Stagger the physical reads when different cores reach the same
        // column simultaneously. This is still a complete INT32 dot product.
        uint32_t phase = (GetBlockIdx() * 3) % tiles;
        head = reuse ? (head >= capacity ? head - capacity : head + tiles - capacity) : phase;
        for (uint32_t j = 0; j < tiles; j++) {
            uint32_t p = head + j;
            if (p >= tiles)
                p -= tiles;
            uint32_t length = (p + 1 < tiles) ? K : shape.k() - p * K;
            WaitFlag<HardEvent::MTE1_MTE2>(nextA);
            if (!reuse || j >= capacity)
                pullA(left[tail * M * K], x[lx.GetOffset(MakeCoord(0u, p * K))],
                      L1A::template MakeLayout<int8_t>(M, K),
                      lx.GetTileLayout(MakeCoord(M, length)));
            SetFlag<HardEvent::MTE2_MTE1>(nextA);
            WaitFlag<HardEvent::MTE1_MTE2>(nextB + 2);
            pullB(right[nextB], w[lw.GetOffset(MakeCoord(p * K, 0u))],
                  L1B::template MakeLayout<int8_t>(K, N),
                  lw.GetTileLayout(MakeCoord(length, shape.n())));
            SetFlag<HardEvent::MTE2_MTE1>(nextB + 2);
            if (valid)
                consume();
            sx = nextA;
            sw = nextB;
            read = tail;
            tail = tail + 1 == capacity ? 0 : tail + 1;
            columns = shape.n();
            span = length;
            first = j == 0;
            last = j + 1 == tiles;
            valid = true;
            if (last) {
                destination = y;
                output_layout = ly.GetTileLayout(shape.GetCoordMN());
                acquire = before;
                ready = after;
            }
            nextA = 1 - nextA;
            nextB = 1 - nextB;
        }
    }
};
