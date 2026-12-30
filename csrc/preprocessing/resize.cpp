// The checkpoint processor resizes uint8 image tensors with antialiased bicubic interpolation.
// Load only ATen CPU, on demand, so image inputs follow the same rounding without a Python model.
#include <ATen/ops/_upsample_bicubic2d_aa.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/permute.h>
#include <cstring>

extern "C" int resize_rgb(unsigned char *src, int h, int w, unsigned char *out, int rows,
                          int cols) try {
    auto x = at::from_blob(src, {1, h, w, 3}, at::kByte);
    auto y =
        at::_upsample_bicubic2d_aa(at::permute(x, {0, 3, 1, 2}), at::IntArrayRef({rows, cols}), false);
    auto rgb = at::permute(y, {0, 2, 3, 1}).contiguous();
    std::memcpy(out, rgb.const_data_ptr(), rgb.nbytes());
    return 0;
} catch (const std::exception &error) {
    fprintf(stderr, "image resize: %s\n", error.what());
    return -1;
}
