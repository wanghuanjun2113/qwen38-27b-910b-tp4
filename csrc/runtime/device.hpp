#pragma once

#include <acl/acl.h>
#include "../../operators/ascendc/attention/ranges.hpp"
#include <aclnn/aclnn_base.h>
#include <hccl/hccl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Mem = unsigned char *;
using std::string;
using std::to_string;
using std::vector;
constexpr size_t MiB = 1ul << 20;
constexpr int TP = 4, Slots = 32, Page = 128, Table = 1040, Chunk = 18432, Width = 32, Hidden = 5120;
constexpr int Vocab = 248320, Shard = Vocab / TP;
constexpr size_t StateBytes = 12 * 128 * 128 * 4;
constexpr size_t DeltaBytes = (16 + 16 * 128) * 4;
constexpr size_t RowBytes = 2560 * 2, ConvBytes = 3 * RowBytes;
constexpr int LinearLayers = 48;
constexpr size_t FrameBytes = LinearLayers * (StateBytes + ConvBytes) + Hidden * 2 + 128;
constexpr int ABI = 57, MetaOffset = Slots * (1 + Width);

inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void check(int rc, const char *call, int line) {
    if (!rc)
        return;
    const char *err = aclGetRecentErrMsg();
    throw std::runtime_error(string(call) + " @" + to_string(line) + " rc=" + to_string(rc) +
                             (err ? string(" ") + err : ""));
}
#define TRY(call) check((call), #call, __LINE__)

using W8 = int (*)(int, uint32_t, uint32_t, uint32_t, Mem, Mem, Mem, Mem, Mem, Mem, size_t, uint64_t,
                   aclrtStream);

struct Buffer {
    Mem data = nullptr;
    size_t size = 0;
    void alloc(size_t n) {
        void *p = nullptr;
        TRY(aclrtMalloc(&p, n, ACL_MEM_MALLOC_HUGE_FIRST));
        data = (Mem)p;
        size = n;
    }
    void clear(aclrtStream stream) { TRY(aclrtMemsetAsync(data, size, 0, size, stream)); }
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    ~Buffer() {
        if (data)
            aclrtFree(data);
    }
};

struct Arena : Buffer {
    size_t used = 0;
    Mem get(size_t n) {
        auto p = data + used;
        used += (n + 511) & ~511ul;
        if (used > size)
            throw std::runtime_error("scratch exhausted, required " + to_string(used));
        return p;
    }
};

// Temporary ACL descriptors are released as soon as the op has been enqueued.
using Shape = vector<int64_t>;
struct Tensor {
    aclTensor *t;
    Tensor(Mem p, aclDataType type, Shape dims, Shape strides = {}, Shape storage = {}) : t(nullptr) {
        if (!p)
            return;
        if (strides.empty()) {
            strides.resize(dims.size(), 1);
            for (int i = int(dims.size()) - 2; i >= 0; --i)
                strides[i] = strides[i + 1] * dims[i + 1];
        }
        auto format = storage.empty() ? ACL_FORMAT_ND : ACL_FORMAT_FRACTAL_NZ;
        if (storage.empty())
            storage = dims;
        t = aclCreateTensor(dims.data(), dims.size(), type, strides.data(), 0, format, storage.data(),
                            storage.size(), p);
        if (!t)
            throw std::runtime_error("invalid tensor");
    }
    operator aclTensor *() const { return t; }
    Tensor(const Tensor &) = delete;
    ~Tensor() {
        if (t)
            aclDestroyTensor(t);
    }
};

inline Tensor bf(Mem m, Shape d) { return Tensor(m, ACL_BF16, d); }
inline Tensor fp(Mem m, Shape d) { return Tensor(m, ACL_FLOAT, d); }
inline Tensor i8(Mem m, Shape d) { return Tensor(m, ACL_INT8, d); }
inline Tensor i32(Mem m, Shape d) { return Tensor(m, ACL_INT32, d); }
struct List {
    aclTensorList *list;
    explicit List(Tensor &&x) {
        const aclTensor *ptr = x.t;
        list = aclCreateTensorList(&ptr, 1);
        if (!list)
            throw std::runtime_error("invalid tensor list");
        x.t = nullptr; // aclDestroyTensorList also frees the tensors it owns.
    }
    operator aclTensorList *() const { return list; }
    ~List() { aclDestroyTensorList(list); }
};

struct Ints {
    aclIntArray *a;
    explicit Ints(const Shape &v) : a(aclCreateIntArray(v.data(), v.size())) {}
    operator aclIntArray *() const { return a; }
    ~Ints() { aclDestroyIntArray(a); }
};

// The selected Triton Ascend AIV ABI starts with FFTS, lock and workspace pointers.
// The compiler pass rejects kernels that need locks or grid transformations.
struct Grid {
    int x, y = 1, z = 1;
};
struct Kernel {
    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle fn = nullptr;
    string args;
    int automap;
    void load(const string &path, const string &symbol) {
        std::ifstream file(path, std::ios::binary);
        vector<char> bytes(std::istreambuf_iterator<char>(file), {});
        if (!file || bytes.empty())
            throw std::runtime_error("bad kernel " + path);
        aclrtBinaryLoadOption opts[2]{};
        opts[0].type = ACL_RT_BINARY_LOAD_OPT_LAZY_LOAD;
        opts[0].value.isLazyLoad = 0;
        opts[1].type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        opts[1].value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{opts, 2};
        TRY(aclrtBinaryLoadFromData(bytes.data(), bytes.size(), &options, &bin));
        TRY(aclrtBinaryGetFunction(bin, symbol.c_str(), &fn));
    }
    ~Kernel() {
        if (bin)
            aclrtBinaryUnLoad(bin);
    }
};

struct Arg {
    uintptr_t bits;
    bool scalar;
    Arg(int n) : bits(uint32_t(n)), scalar(true) {}
    Arg(Mem m) : bits((uintptr_t)m), scalar(false) {}
};

struct Ops {
    aclrtStream stream = nullptr;
    std::map<string, Kernel> kernels;
    void *sync = nullptr;
    Buffer workspace;
    void load(const string &dir) {
        TRY(aclrtGetHardwareSyncAddr(&sync));
        std::ifstream in(dir + "/index");
        string name, symbol, args;
        int automap;
        while (in >> name >> symbol >> args >> automap) {
            auto &k = kernels[name];
            k.args = args;
            k.automap = automap;
            k.load(dir + "/" + name + ".o", symbol);
        }
        if (kernels.empty())
            throw std::runtime_error("missing vector kernels");
    }
    void run(const string &name, Grid grid, std::initializer_list<Arg> args) {
        const auto &k = kernels.at(name);
        alignas(8) unsigned char params[256]{};
        memcpy(params, &sync, 8);
        int off = 24, i = 0;
        if (k.args.size() != args.size())
            throw std::runtime_error(name + " arg count");
        for (Arg a : args) {
            if (a.scalar != (k.args[i++] == 'n'))
                throw std::runtime_error(name + " bad argument");
            int n = a.scalar ? 4 : 8;
            off = (off + n - 1) & -n;
            memcpy(params + off, &a.bits, n);
            off += n;
        }
        memcpy(params + off, &grid, 12);
        int n = grid.x * grid.y * grid.z;
        TRY(aclrtLaunchKernelWithHostArgs(k.fn, k.automap ? std::min(40, n) : n, stream, nullptr,
                                          params, off + 12, nullptr, 0));
    }
    template <class F> void submit(F fn, uint64_t bytes, aclOpExecutor *exec) {
        if (bytes > workspace.size)
            throw std::runtime_error("workspace required " + to_string(bytes));
        TRY(fn(workspace.data, bytes, exec, stream));
    }
};

#define OP(dev, op, ...)                                                                              \
    do {                                                                                              \
        uint64_t bytes_ = 0;                                                                          \
        aclOpExecutor *exec_ = nullptr;                                                               \
        TRY(aclnn##op##GetWorkspaceSize(__VA_ARGS__, &bytes_, &exec_));                               \
        (dev).submit(aclnn##op, bytes_, exec_);                                                       \
    } while (0)
