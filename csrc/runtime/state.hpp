#pragma once
#include "device.hpp"
#include "direct.hpp"
#include "../sampling/sampling.hpp"
#include <functional>
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct Weights {
    Buffer image;
    std::map<string, Mem> addr;
    Mem operator[](const string &key) const { return addr.at(key); }
    void load(const string &dir, int rank, const string &last = "rope") {
        string stem = dir + "/" + to_string(rank);
        int fd = open((stem + ".bin").c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0)
            throw std::runtime_error("cannot open " + stem + ".bin for direct I/O");
        struct stat st;
        if (fstat(fd, &st) || st.st_size % 4096)
            throw std::runtime_error("bad image size");
        image.alloc(st.st_size);
        std::ifstream idx(stem + ".idx");
        string name;
        size_t offset, bytes, end = 0;
        while (idx >> name >> offset >> bytes) {
            if (offset < end || offset % 512 || !bytes || offset + bytes > image.size ||
                addr.count(name))
                throw std::runtime_error("bad image offset for " + name);
            addr[name] = image.data + offset;
            end = offset + bytes;
        }
        if (!addr.count(last) || image.size - end >= 4096)
            throw std::runtime_error("incomplete index");
        // The 910B driver mapping returned by aclrtMallocHost rejects O_DIRECT reads.
        // Use aligned anonymous pages and a synchronous H2D copy before reusing them.
        constexpr size_t Window = 32 * MiB;
        void *buf = std::aligned_alloc(4096, Window);
        if (!buf)
            throw std::bad_alloc();
        for (size_t pos = 0; pos < image.size; pos += Window) {
            size_t len = std::min(Window, image.size - pos);
            if (pread(fd, buf, len, pos) != ssize_t(len))
                throw std::runtime_error("incomplete image read at " + to_string(pos) + " " +
                                         strerror(errno));
            TRY(aclrtMemcpy(image.data + pos, len, buf, len, ACL_MEMCPY_HOST_TO_DEVICE));
        }
        close(fd);
        std::free(buf);
    }
};

struct Input {
    int b, width, prefill, draft;
    int slots[Slots], start[Slots], delta[Slots], lengths[Slots], past[Slots];
    int next[Slots], count[Slots];
    int prompt_len, restore, preserve, cut, fork_page, fork_loc;
    int ids[Chunk];
    Draw draws[Slots]; // host only, after the variable-length device copy
};
static_assert(sizeof(Draw) == 32 && offsetof(Input, draws) == offsetof(Input, ids) + Chunk * 4);
struct SampleHook {
    int mode = 0;
    std::function<void(Mem, Mem, int)> draw;
};
inline bool split_history(const Input &in) {
    return *std::max_element(in.start, in.start + in.b) >= SplitAt;
}

struct Output {
    int ids[Slots * Width];
    int preview[Slots];
    int last[Slots]; // actual absolute indices used to replay each accepted span
    int check(const Input &in) const {
        if (in.prefill)
            return 0;
        // The IDs sent to the caller must describe the exact replayed prefix.
        int at = 0;
        for (int i = 0; i < in.b; ++i) {
            int width = i < in.count[0] ? in.draft : in.width;
            int end = last[i];
            if (end < at || end >= at + width)
                return -1;
            for (int j = at; j < at + width; ++j)
                if (j <= end ? unsigned(ids[j]) >= sampling::Tokens : ids[j] != -1)
                    return -1;
            at += width;
        }
        return 0;
    }
};
constexpr size_t InputOffset = (sizeof(Output) + 511) & ~size_t(511);
struct Span {
    int offset, count;
    Mem values;
};
struct Media {
    int count;
    Mem thw;
    Span *spans;
};
struct Lookahead {
    bool active = false;
    aclrtStream stream = nullptr;
    aclrtEvent signal = nullptr, drained = nullptr;
    void fetch(aclrtStream main, Mem ptr, size_t bytes) {
        if (!stream) {
            TRY(aclrtCreateStream(&stream));
            TRY(aclrtCreateEventExWithFlag(&signal, ACL_EVENT_SYNC));
            TRY(aclrtCreateEventExWithFlag(&drained, ACL_EVENT_SYNC));
        }
        active = true;
        TRY(aclrtRecordEvent(signal, main));
        TRY(aclrtStreamWaitEvent(stream, signal));
        TRY(aclrtCmoAsync(ptr, bytes, ACL_RT_CMO_TYPE_PREFETCH, stream));
    }
    void finish(aclrtStream main) {
        if (active) {
            active = false;
            TRY(aclrtRecordEvent(drained, stream));
            TRY(aclrtStreamWaitEvent(main, drained));
        }
    }
    ~Lookahead() {
        if (drained)
            aclrtDestroyEvent(drained);
        if (signal)
            aclrtDestroyEvent(signal);
        if (stream)
            aclrtDestroyStream(stream);
    }
};
struct Exchange {
    static constexpr int Tile = Width * Slots * Hidden * 2 / TP;
    static constexpr int Payload = Tile * TP;
    Mem base = nullptr, embedding = nullptr;
    Mem incoming(int sender) const { return base + sender * Tile; }
    Mem data() const { return base + Payload; }
    Mem scales() const { return data() + Payload; }
    Mem arrival(int phase) const { return scales() + Width * Slots * 4 + phase * 512; }
    static constexpr int Bytes = 2 * Payload + Width * Slots * 4 + 1024;
};

struct State : Ops {
    Direct link;
    Buffer exchange, local_fc;
    Exchange *mesh = nullptr;
    void connect(int id, Exchange *shared) {
        mesh = shared;
        exchange.alloc(Exchange::Bytes);
        exchange.clear(stream);
        TRY(aclrtSynchronizeStream(stream));
        mesh[id].base = exchange.data;
        mesh[id].embedding = w["embed"];
        // The existing NZ image is [K/32, N/16, 16, 32]. Pack disjoint output
        // channels for the draft input projection without a second host copy.
        constexpr size_t cols = Hidden / TP, stripe = cols * 32;
        local_fc.alloc(2 * Hidden * cols);
        for (int j = 0; j < 2 * Hidden / 32; j++)
            TRY(aclrtMemcpyAsync(local_fc.data + j * stripe, stripe,
                                 w["mtp.fc"] + (j * TP + id) * stripe, stripe,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        TRY(aclrtSynchronizeStream(stream));
        w.addr["fc_column"] = local_fc.data;
        w.addr["fc_column.s"] = w["mtp.fc.s"] + id * cols * 2;
        w.addr["fc_column.f"] = w["mtp.fc.f"] + id * cols * 4;
    }
    Lookahead l2;
    int rank, pages;
    HcclComm comm = nullptr, host = nullptr;
    using Small = int (*)(int, uint32_t, uint32_t, uint32_t, Mem, Mem, Mem, aclrtStream);
    Small small = nullptr;
    W8 catlass = nullptr;
    Weights w, visual, proposals, raw;
    Media *media = nullptr;
    Buffer cache[17], ssm, checkpoints, conv, mask, draft, hidden, table, output, zero;
    Buffer logits;
    bool want_logits = false;
    SampleHook sampling;
    Arena tmp;
    Mem k(int i) { return cache[i].data; }
    Mem v(int i) { return k(i) + cache[i].size / 2; }
    Mem recurrent_slice(Buffer &buf, int i, size_t stride) {
        if ((i + 1) * Slots * stride > buf.size)
            throw std::out_of_range("GDN layer buffer");
        return buf.data + i * Slots * stride;
    }
    Mem rec(int i) { return recurrent_slice(ssm, i, StateBytes); }
    Mem history(int i) { return recurrent_slice(conv, i, ConvBytes); }
    void copy(Mem dst, Mem src, size_t n) {
        TRY(aclrtMemcpyAsync(dst, n, src, n, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
    }
    // One immutable frame per retained prefix. The active slot is the only mutable state.
    Mem frame(int id) {
        if (id < 1 || id * FrameBytes > checkpoints.size)
            throw std::out_of_range("invalid prefix checkpoint");
        return checkpoints.data + (id - 1) * FrameBytes;
    }
    Mem frame_tail(int id) { return frame(id) + LinearLayers * (StateBytes + ConvBytes); }
    void transfer_layer(int id, int slot, int i, bool save) {
        auto ptr = frame(id) + i * (StateBytes + ConvBytes);
        auto move = [&](Mem live, size_t bytes) {
            if (save)
                copy(ptr, live, bytes);
            else
                copy(live, ptr, bytes);
            ptr += bytes;
        };
        move(rec(i) + slot * StateBytes, StateBytes);
        move(history(i) + slot * ConvBytes, ConvBytes);
    }
    Mem restore(int id, int slot) {
        for (int i = 0; i < LinearLayers; i++)
            transfer_layer(id, slot, i, false);
        return frame_tail(id);
    }
    void fork_tail(int from, int to) {
        if (from < 0 || from >= pages || to < 0 || to >= pages || from == to)
            throw std::out_of_range("invalid prefix fork");
        constexpr size_t bytes = Page * 256 * 2;
        for (int i = 0; i < 17; ++i)
            for (Mem plane : {k(i), v(i)})
                copy(plane + to * bytes, plane + from * bytes, bytes);
    }
    Input *dev() { return reinterpret_cast<Input *>(output.data + InputOffset); }
    void setup(const string &images, const string &objects, int id, int n, int frames) {
        rank = id;
        pages = n;
        double opened = now();
        TRY(aclrtSetDevice(rank));
        fprintf(stderr, "rank %d device %.3fs\n", rank, now() - opened);
        TRY(aclrtCreateStream(&stream));
        auto t = now();
        w.load(images, rank);
        proposals.load(objects + "/../draft", rank, "short16384.ids");
        w.addr.insert(proposals.addr.begin(), proposals.addr.end());
        raw.load(objects + "/../coefficients", rank, "l64.in.raw");
        w.addr.insert(raw.addr.begin(), raw.addr.end());
        fprintf(stderr, "rank %d loaded in %.3fs\n", rank, now() - t);
        if (!rank)
            visual.load(images + "/../vision", 0, "merger.linear_fc2.b");
        load(objects);
        fprintf(stderr, "rank %d kernels %.3fs\n", rank, now() - t);
        workspace.alloc(768 * MiB);
        tmp.alloc(2560 * MiB);
        for (Buffer &buf : cache)
            buf.alloc(size_t(pages) * Page * 256 * 4);
        ssm.alloc(LinearLayers * Slots * StateBytes);
        conv.alloc(LinearLayers * Slots * ConvBytes);
        if (frames)
            checkpoints.alloc(frames * FrameBytes);
        if (!rank)
            fprintf(stderr,
                    "persistent bytes per rank: linear=%zu conv=%zu checkpoints=%zu arena=%zu\n",
                    ssm.size, conv.size, checkpoints.size, tmp.size);
        zero.alloc(Slots * StateBytes);
        // The last physical page can include unused positions. Initialize them
        // to finite numbers so that a masked weight times V always stays finite.
        for (auto &kv : cache)
            kv.clear(stream);
        vector<float> bias(129 * 128);
        for (int i = 0; i <= 128; i++)
            for (int j = i; j < 128; j++)
                bias[i * 128 + j] = -1.e30f;
        mask.alloc(4 * MiB + bias.size() * 4);
        TRY(aclrtMemcpy(mask.data + 4 * MiB, bias.size() * 4, bias.data(), bias.size() * 4,
                        ACL_MEMCPY_HOST_TO_DEVICE));
        table.alloc(Table * Slots * 4);
        logits.alloc(Shard * 2);
        output.alloc(InputOffset + sizeof(Input));
        draft.alloc(Slots * 4);
        hidden.alloc(Slots * Hidden * 2);
        vector<unsigned char> causal(2048 * 2048, 0);
        for (int i = 0; i < 2048; i++)
            memset(causal.data() + 2048 * i + i + 1, 1, 2047 - i);
        TRY(aclrtMemcpy(mask.data, mask.size, causal.data(), causal.size(),
                        ACL_MEMCPY_HOST_TO_DEVICE));
        for (Buffer *b : {&zero, &conv, &ssm, &table, &draft, &hidden})
            b->clear(stream);
        TRY(aclrtSynchronizeStream(stream));
    }
    void reduce(Mem p, size_t elems) {
        TRY(HcclAllReduce(p, p, elems, HCCL_DATA_TYPE_BFP16, HCCL_REDUCE_SUM, comm, stream));
    }
    void gather(Mem src, Mem dst, size_t elems, HcclDataType type) {
        TRY(HcclAllGather(src, dst, elems, type, comm, stream));
    }
};
