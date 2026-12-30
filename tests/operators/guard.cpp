// CPU-only verification of the same Output contract used after TP synchronization.
#include "../../csrc/runtime/state.hpp"
#include <cassert>
#include <cstdio>
int main() {
    Input in{};
    Output out{};
    in.b = 2;
    in.count[0] = 1;
    in.draft = 4;
    in.width = 7;
    std::memset(&out, 0x80, sizeof(out));
    assert(out.check(in) != 0); // no DMA
    out.last[0] = 1;
    out.last[1] = 10;
    assert(out.check(in) != 0); // endpoints without IDs
    int words[] = {0, 2, -1, -1, 3, 6, 9, 5, 4, 2, 8};
    std::copy_n(words, 11, out.ids);
    assert(out.check(in) == 0);
    out.ids[2] = 5;
    assert(out.check(in) != 0); // token beyond replay boundary
    out.ids[2] = -1;
    out.ids[5] = -1;
    assert(out.check(in) != 0); // interior hole
    out.ids[5] = -2;
    assert(out.check(in) != 0);
    out.ids[5] = sampling::Tokens;
    assert(out.check(in) != 0);
    out.ids[5] = 6;
    out.last[1] = 9;
    assert(out.check(in) != 0);
    out.last[1] = 11;
    assert(out.check(in) != 0);
    out.last[1] = 3;
    assert(out.check(in) != 0); // the other sequence's offset
    out.last[1] = 10;
    assert(out.check(in) == 0);
    std::puts("native output guard: 11 checks passed");
}
