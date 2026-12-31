#include "../model/vision.hpp"
#include "../sampling/controls.hpp"
#include <atomic>
#include <unistd.h>
#include <condition_variable>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <thread>
#include <pthread.h>
#include <arm_acle.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>

// Four rank threads consume the same immutable plan. A single submitter owns
// admission and drains requests before changing code. No Python objects cross this ABI.
namespace {
std::atomic<int> failure_fd{-1};

[[noreturn]] void fatal(unsigned char code) {
    // Other ranks may be blocked inside a collective. No second job is safe.
    // Let the HTTP loop fail in-flight calls before the process exits.
    int fd = failure_fd.load();
    if (fd >= 0) {
        auto written = ::write(fd, &code, 1);
        if (written == 1)
            std::this_thread::sleep_for(std::chrono::seconds(2));
    }
    std::_Exit(code);
}
using Forward = void (*)(State &, const Input &, Graph *);
struct Module {
    void *handle = nullptr;
    Forward call = nullptr;
    explicit Module(const char *path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle)
            throw std::runtime_error(dlerror());
        auto version = (int (*)())dlsym(handle, "plan_abi");
        call = (Forward)dlsym(handle, "forward");
        if (!version || version() != ABI || !call) {
            dlclose(handle);
            throw std::runtime_error("bad plan ABI");
        }
    }
    ~Module() { dlclose(handle); }
};
// Independent CRC32C lanes over the actual bytes of one TP rank. They detect
// short or damaged cache data; the full scope and token key stay in the host index.
__attribute__((target("+crc")))
void check_prefix(const Mem data, size_t bytes, uint32_t *out) {
    uint32_t a = 0, b = 0, c = 0, d = 0;
    for (size_t i = 0; i < bytes; i += 32) {
        uint64_t x[4];
        memcpy(x, data + i, sizeof(x));
        a = __crc32cd(a, x[0]);
        b = __crc32cd(b, x[1]);
        c = __crc32cd(c, x[2]);
        d = __crc32cd(d, x[3]);
    }
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = d;
}

// Only immutable cache and checkpoint addresses may be accessed here. The
// scheduler fences all four ranks before reusing a page or its host buffer.
struct PrefixTransfer {
    int frame, count;
    const int *pages;
    Mem host;
    size_t stride;
    bool restore;
    uint32_t *checks;

    void run(State &s) const {
        Mem address = host + s.rank * stride;
        auto move = [&](Mem device, size_t n) {
            if (restore)
                TRY(aclrtMemcpy(device, n, address, n, ACL_MEMCPY_HOST_TO_DEVICE));
            else
                TRY(aclrtMemcpy(address, n, device, n, ACL_MEMCPY_DEVICE_TO_HOST));
            address += n;
        };
        if (frame)
            move(s.frame(frame), FrameBytes);
        // Keep logical order even after eviction has fragmented the HBM page list.
        constexpr size_t plane = Page * 256 * 2;
        for (int layer = 0; layer < 17; ++layer)
            for (Mem kv : {s.k(layer), s.v(layer)})
                for (int i = 0; i < count;) {
                    int j = i + 1;
                    while (j < count && pages[j] == pages[j - 1] + 1)
                        ++j;
                    move(kv + pages[i] * plane, (j - i) * plane);
                    i = j;
                }
        if (checks)
            check_prefix(host + s.rank * stride, stride, checks + s.rank * 4);
    }
};

struct Task {
    Input *input = nullptr; // borrowed only until all four ranks finish submit()
    int *admitted = nullptr;
    Output *output = nullptr;
    uint16_t *logits = nullptr;
    int action = 0;
    Picture *pic = nullptr;
    Media *media = nullptr;
    int sampling = 0;
    sampling::Control *controls = nullptr;
};
struct Worker {
    State state;
    Mem pin = nullptr;
    Mem scores = nullptr;
    size_t capacity = 0;
    static constexpr size_t graph_limit = 92;
    void host_init() {
        TRY(aclrtMallocHost(reinterpret_cast<void **>(&pin), sizeof(Input) + InputOffset + 8192));
    }
    ~Worker() {
        if (pin)
            aclrtFreeHost(pin);
        if (scores)
            aclrtFreeHost(scores);
    }
    std::map<int, std::unique_ptr<Graph>> graphs;
    vector<int> order;
    void step(Task &job, Forward compute, bool use_graphs, pthread_barrier_t *all) {
        auto &s = state;
        auto &in = *job.input;
        // One stream orders admission, extensions, input upload and computation.
        // Pack the unwritten-output pattern adjacent to the input so the reset
        // needs no separate device launch. Never sample into the receive area.
        static_assert(Table * 4 <= 8192 && MetaOffset + Slots <= Chunk);
        static_assert(1024 + sizeof(Output) <= 8192 && InputOffset >= Width * Slots * 4);
        Mem staging = pin + 8192, header = staging + InputOffset;
        int ids = in.prefill ? in.width : MetaOffset + in.b;
        size_t bytes = offsetof(Input, ids) + ids * 4;
        memcpy(header, &in, bytes);
        if (job.admitted) {
            memcpy(pin, job.admitted, Table * 4);
            TRY(aclrtMemcpyAsync(s.table.data + in.slots[0] * Table * 4, Table * 4, pin,
                                 Table * 4, ACL_MEMCPY_HOST_TO_DEVICE, s.stream));
        }
        if (!in.prefill) {
            for (int i = 0; i < in.b; ++i)
                if (in.lengths[i]) {
                    int index = in.slots[i] * Table + in.lengths[i] - 1;
                    Mem page = header + offsetof(Input, next) + i * 4;
                    TRY(aclrtMemcpyAsync(s.table.data + index * 4, 4, page, 4,
                                         ACL_MEMCPY_HOST_TO_DEVICE, s.stream));
                }
            if (!s.rank)
                memset(pin + 1024, 0x80, sizeof(Output));
        }
        const bool reply = !s.rank && (!in.prefill || in.next[0] < 0);
        if (reply)
            memset(staging, 0x80, InputOffset);
        size_t offset = reply ? 0 : InputOffset;
        TRY(aclrtMemcpyAsync(s.output.data + offset, s.output.size - offset, staging + offset,
                             InputOffset + bytes - offset, ACL_MEMCPY_HOST_TO_DEVICE, s.stream));
        s.want_logits = job.logits != nullptr;
        s.media = job.media;
        s.sampling.mode = job.sampling;
        if (!in.prefill && use_graphs) {
            int key = ((in.draft * 64 + in.width) * 64 + in.b) * 64 + in.count[0];
            key = (key * 2 + int(split_history(in))) * 3 + job.sampling;
            auto mark = std::find(order.begin(), order.end(), key);
            if (mark != order.end())
                order.erase(mark);
            order.push_back(key);
            if (order.size() > graph_limit) {
                graphs.erase(order.front());
                order.erase(order.begin());
            }
            auto [it, fresh] = graphs.try_emplace(key, nullptr);
            if (fresh && graphs.size() == 1) {
                // Eager first touch resolves operator loading and communication before capture.
                compute(s, in, nullptr);
            } else {
                auto &g = it->second;
                if (!g) {
                    g = std::make_unique<Graph>();
                    int props = in.draft == 1 ? in.width : in.draft;
                    int count = 16 + int(in.draft > 0) + std::max(0, props - 2);
                    g->init(count);
                    TRY(aclmdlRICaptureBegin(s.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL));
                    compute(s, in, g.get());
                    TRY(aclmdlRICaptureEnd(s.stream, &g->handle));
                    // No rank issues a new graph while peers are still recording kernels.
                    pthread_barrier_wait(all);
                }
                g->play(s, in);
            }
        } else
            compute(s, in, nullptr);
        if (!in.prefill) {
            TRY(aclrtMemcpyAsync(pin, 1024, s.mesh[s.rank].arrival(0), 1024,
                                 ACL_MEMCPY_DEVICE_TO_HOST, s.stream));
            if (!s.rank)
                TRY(aclrtMemcpyAsync(pin + 1024, sizeof(Output), s.output.data, sizeof(Output),
                                     ACL_MEMCPY_DEVICE_TO_HOST, s.stream));
        }
        TRY(aclrtSynchronizeStream(s.stream));
        if (!in.prefill && (pin[128] || pin[640]))
            throw std::runtime_error("incomplete TP reduction, batch=" + to_string(in.b) +
                                     ", width=" + to_string(in.width));
        if (in.prefill && in.next[0] >= 0)
            return;
        if (!s.rank) {
            size_t n = sizeof(Output);
            if (!in.prefill)
                memcpy(job.output, pin + 1024, n);
            else
                TRY(aclrtMemcpy(job.output, n, s.output.data, n, ACL_MEMCPY_DEVICE_TO_HOST));
        }
        if (job.logits)
            TRY(aclrtMemcpy(job.logits + s.rank * Shard, Shard * 2, s.logits.data, Shard * 2,
                            ACL_MEMCPY_DEVICE_TO_HOST));
    }
};

struct Group {
    Exchange mesh[TP];
    Notice notices[TP]{};
    pthread_barrier_t stage;
    Group() {
        if (pthread_barrier_init(&stage, nullptr, TP))
            throw std::runtime_error("rank barrier init");
    }
    ~Group() { pthread_barrier_destroy(&stage); }
    void rendezvous() { pthread_barrier_wait(&stage); }
    std::mutex mutex;
    std::condition_variable start, done;
    Task job;
    int epoch = 0, completed = 0;
    std::thread workers[TP];
    std::unique_ptr<Module> plan, previous;
    HcclRootInfo root{}, other{};
    std::once_flag bootstrap;
    string gemm_path;
    void *kernels = nullptr, *second = nullptr;
    State::Small small = nullptr;
    W8 catlass = nullptr;
    size_t memory[4]{};
    int page_count = 0, frame_count = 0;
    State *states[TP]{};
    aclrtContext contexts[TP]{};
    bool use_graphs;
    const uint16_t *shards[TP]{};
    int sampled[Slots * Width]{};
    // The four streams meet here only for sampled target tokens. Each row has one
    // writer. All ranks consume the very same predictions before replaying state.
    void sample(Worker &wk, Mem logits, Mem target, int n) {
        auto &s = wk.state;
        auto &in = *job.input;
        bool compact = job.sampling == 2;
        size_t bytes = size_t(n) * (compact ? sampling::Shortlist * 4 : Shard * 2);
        if (bytes > wk.capacity) {
            if (wk.scores)
                TRY(aclrtFreeHost(wk.scores));
            wk.capacity = std::max(bytes, compact ? size_t(256 * sampling::Shortlist * 4)
                                                  : size_t(64 * Shard * 2));
            TRY(aclrtMallocHost(reinterpret_cast<void **>(&wk.scores), wk.capacity));
            shards[s.rank] = reinterpret_cast<uint16_t *>(wk.scores);
        }
        TRY(aclrtMemcpyAsync(wk.scores, wk.capacity, logits, bytes, ACL_MEMCPY_DEVICE_TO_HOST, s.stream));
        TRY(aclrtSynchronizeStream(s.stream));
        rendezvous();
        int regular = in.count[0], boundary = regular * in.draft;
        int threads = compact ? 1 : std::min(8, (n + 3) / 4);
        #pragma omp parallel for num_threads(threads) if(threads > 1)
        for (int row = s.rank; row < n; row += TP) {
            int i = row < boundary ? row / in.draft : regular + (row - boundary) / in.width;
            int offset = row < boundary ? row % in.draft : (row - boundary) % in.width;
            if (compact) {
                const int32_t *tickets[TP];
                for (int j = 0; j < TP; ++j)
                    tickets[j] = reinterpret_cast<const int32_t *>(shards[j]) + row * sampling::Shortlist;
                sampled[row] = sampling::merge(tickets, Shard, in.draws[i], offset);
                continue;
            }
            const uint16_t *data[TP];
            for (int j = 0; j < TP; ++j)
                data[j] = shards[j] + row * Shard;
            if (job.controls && job.controls[row].enabled()) {
                auto &control = job.controls[row];
                static thread_local sampling::Controlled sampler;
                int token = sampler.sample(data, Shard, sampling::Tokens, in.draws[i], offset, control);
                // Finish the collective with a safe embedding. The controller
                // drops this row if this position is in the verified prefix.
                control.failed = token < 0;
                sampled[row] = token < 0 ? 0 : token;
                continue;
            }
            static thread_local sampling::Histogram hist;
            sampled[row] = hist.sample(data, Shard, sampling::Tokens, in.draws[i], offset);
        }
        rendezvous();
        // The input transfer has completed at the sampling barrier. Reuse the
        // outbound staging region, leaving D2H sentinels intact.
        if (!s.rank)
            for (int i = 0; i < n; ++i)
                if (sampled[i] < 0 || sampled[i] >= sampling::Tokens)
                    throw std::runtime_error("invalid target distribution");
        memcpy(wk.pin + 8192, sampled, n * 4);
        TRY(aclrtMemcpyAsync(target, n * 4, wk.pin + 8192, n * 4, ACL_MEMCPY_HOST_TO_DEVICE, s.stream));
    }
    void run(int rank, const string &images, const string &objects, int pages, int frames) {
        try {
            Worker wk;
            auto &s = wk.state;
            auto start_time = now();
            s.setup(images, objects, rank, pages, frames);
            states[rank] = &s;
            TRY(aclrtGetCurrentContext(&contexts[rank]));
            if (!rank) {
                memory[0] = s.ssm.size;
                memory[1] = s.conv.size;
                memory[2] = s.checkpoints.size;
                memory[3] = s.tmp.size;
            }
            wk.host_init();
            s.sampling.draw = [&](Mem logits, Mem target, int n) { sample(wk, logits, target, n); };
            s.connect(rank, mesh);
            s.link.init(rank, notices, s.tmp.data);
            rendezvous();
            for (int r = 0; r < TP; r++)
                if (r != rank) {
                    int can = 0;
                    TRY(aclrtDeviceCanAccessPeer(&can, rank, r));
                    if (!can)
                        throw std::runtime_error("TP4 interconnect missing");
                    TRY(aclrtDeviceEnablePeerAccess(r, 0));
                }
            rendezvous();
            // Device setup and direct I/O are independent across ranks. Only root creation is
            // shared.
            s.link.connect();
            rendezvous();
            std::call_once(bootstrap, [&] {
                kernels = dlopen(gemm_path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (!kernels)
                    throw std::runtime_error(dlerror());
                catlass = (W8)dlsym(kernels, "netinfer_w8_v2");
                if (!catlass)
                    throw std::runtime_error(dlerror());
                auto lib = gemm_path.substr(0, gemm_path.rfind('/') + 1) + "small.so";
                second = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (!second)
                    throw std::runtime_error(dlerror());
                small = (State::Small)dlsym(second, "small_mm");
                if (!small)
                    throw std::runtime_error(dlerror());
                TRY(HcclGetRootInfo(&root));
                TRY(HcclGetRootInfo(&other));
            });
            s.catlass = catlass;
            s.small = small;
            HcclCommConfig cfg;
            HcclCommConfigInit(&cfg);
            cfg.hcclBufferSize = 256;
            cfg.hcclDeterministic = 1;
            cfg.hcclOpExpansionMode = 3;
            TRY(HcclCommInitRootInfoConfig(TP, &root, rank, &cfg, &s.comm));
            cfg.hcclOpExpansionMode = 1;
            TRY(HcclCommInitRootInfoConfig(TP, &other, rank, &cfg, &s.host));
            s.reduce(s.zero.data, Hidden);
            TRY(aclrtSynchronizeStream(s.stream));
            fprintf(stderr, "rank %d ready %.3fs\n", rank, now() - start_time);
            int seen = 0;
            for (;;) {
                std::unique_lock lk(mutex);
                if (++completed == TP)
                    done.notify_one();
                start.wait(lk, [&] { return seen != epoch; });
                seen = epoch;
                lk.unlock();
                if (job.action == 2)
                    break;
                if (job.action == 1) {
                    wk.graphs.clear();
                    wk.order.clear();
                } else if (job.action == 3) {
                    if (!rank)
                        Visual(s).encode(*job.pic);
                } else
                    wk.step(job, plan->call, use_graphs, &stage);
            }
            wk.graphs.clear();
            s.link.disconnect();
            rendezvous();
            s.link.close();
            HcclCommDestroy(s.host);
            HcclCommDestroy(s.comm);
            rendezvous();
            for (int r = 0; r < TP; r++)
                if (r != rank)
                    TRY(aclrtDeviceDisablePeerAccess(r));
            rendezvous();
            aclrtDestroyStream(s.stream);
        } catch (const std::exception &err) {
            // An outstanding collective on another rank cannot be recovered locally.
            fprintf(stderr, "fatal rank %d: %s\n", rank, err.what());
            fflush(nullptr);
            fatal(71);
        }
    }
    void submit(Task t) {
        std::unique_lock lk(mutex);
        if (!t.action && !t.input->prefill) {
            auto &in = *t.input;
            // Per sequence: slot (5 bits), width minus one (5), packed row offset (10)
            int at = 0;
            for (int i = 0; i < in.b; i++) {
                int w = i < in.count[0] ? in.draft : in.width;
                in.ids[MetaOffset + i] = in.slots[i] | ((w - 1) << 5) | (at << 10);
                at += w;
            }
        }
        if (!t.action) {
            int k = 0;
            for (int i = 0; i < t.input->b; ++i)
                k = std::max(k, t.input->draws[i].k);
            if (t.controls)
                t.sampling = 1;
            else if (k)
                t.sampling = k <= sampling::Shortlist && !std::getenv("C12_FULL_SAMPLING") ? 2 : 1;
        }
        job = t;
        completed = 0;
        ++epoch;
        start.notify_all();
        if (job.action != 2 &&
            !done.wait_for(lk, std::chrono::seconds(180), [&] { return completed == TP; })) {
            fprintf(stderr, "TP step timeout\n");
            fatal(72);
        }
    }
};
std::unique_ptr<Group> group;
} // namespace

extern "C" int initialize(const char *images, const char *objects, const char *plan,
                          const char *gemm, int pages, int graph, int frames) {
    try {
        group = std::make_unique<Group>();
        group->plan = std::make_unique<Module>(plan);
        group->use_graphs = graph;
        group->page_count = pages;
        group->frame_count = frames;
        TRY(aclInit(nullptr));
        TRY(aclnnInit(nullptr));
        uint32_t count = 0;
        TRY(aclrtGetDeviceCount(&count));
        if (count != TP || !aclrtGetSocName() || string(aclrtGetSocName()) != "Ascend910B4")
            throw std::runtime_error("requires exactly four visible Ascend910B4 devices");
        group->gemm_path = gemm;
        for (int i = 0; i < TP; ++i)
            group->workers[i] = std::thread(&Group::run, group.get(), i, string(images),
                                            string(objects), pages, frames);
        std::unique_lock lk(group->mutex);
        if (!group->done.wait_for(lk, std::chrono::seconds(180),
                                  [] { return group->completed == TP; }))
            std::_Exit(72);
        return 0;
    } catch (const std::exception &err) {
        fprintf(stderr, "setup: %s\n", err.what());
        return -1;
    }
}

extern "C" void state_sizes(size_t *out) { memcpy(out, group->memory, sizeof(group->memory)); }

constexpr size_t PrefixPageBytes = 17ul * Page * 256 * 4;

extern "C" void prefix_layout(size_t *sizes) {
    static_assert(FrameBytes % 32 == 0 && PrefixPageBytes % 32 == 0);
    sizes[0] = (getauxval(AT_HWCAP) & HWCAP_CRC32) ? TP * PrefixPageBytes : 0;
    sizes[1] = TP * FrameBytes;
}

extern "C" int transfer_prefix(int restore, int frame, const int *pages, int count,
                               Mem host, size_t bytes, uint32_t *checks) {
    if (!host || !checks || !group || count < 0 || count > Table || (count && !pages) ||
        frame < 0 || frame > group->frame_count || (frame > 0) == (count > 0))
        return -1;
    size_t stride = frame ? FrameBytes : count * PrefixPageBytes;
    if (bytes != stride * TP)
        return -1;
    for (int i = 0; i < count; ++i)
        if (pages[i] < 0 || pages[i] >= group->page_count)
            return -1;
    PrefixTransfer op{frame, count, pages, host, stride, bool(restore), checks};
    // A prefill may proceed on disjoint pages while we copy a retired record.
    // Do not borrow the model's task slot, stream, arenas or collective barrier.
    #pragma omp parallel for num_threads(TP)
    for (int i = 0; i < TP; ++i) {
        try {
            TRY(aclrtSetCurrentContext(group->contexts[i]));
            op.run(*group->states[i]);
        } catch (const std::exception &err) {
            fprintf(stderr, "fatal prefix transfer on rank %d: %s\n", i, err.what());
            fflush(nullptr);
            fatal(71);
        }
    }
    return 0;
}

// One private HBM destination and a read-only DRAM record. The caller owns
// every mapping and page ID through the parallel barrier below.
struct DramSpan {
    Mem data;
    size_t bytes;
    uint32_t expected[TP * 4];
};

extern "C" int restore_dram(int frame, const int *pages, int count, const DramSpan *spans,
                            int n, uint64_t *copy_us) {
    if (!group || !pages || !spans || !copy_us || frame < 1 || frame > group->frame_count ||
        count < 1 || count > Table || n < 2 || n > count + 1 ||
        !spans[0].data || spans[0].bytes != ((TP * FrameBytes + 4095) & ~size_t(4095)))
        return -1;
    for (int i = 0; i < count; ++i)
        if (pages[i] < 0 || pages[i] >= group->page_count)
            return -1;
    PrefixTransfer plan[Table + 1];
    plan[0] = {frame, 0, nullptr, spans[0].data, FrameBytes, true, nullptr};
    int at = 0;
    for (int i = 1; i < n; ++i) {
        const auto &span = spans[i];
        constexpr size_t page = TP * PrefixPageBytes;
        if (!span.data || !span.bytes || span.bytes % page || span.bytes / page > size_t(count - at))
            return -1;
        int length = int(span.bytes / page);
        plan[i] = {0, length, pages + at, span.data, span.bytes / TP, true, nullptr};
        at += length;
    }
    if (at != count)
        return -1;

    // Submit each rank once for the entire record. Independent workers check
    // the original four CRC32C lanes for every rank of every span in parallel
    // with the transfers. No partially checked data can be published.
    int damaged = 0;
    double start[TP], end[TP];
    int threads = TP + std::min(16, n * TP);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(|:damaged)
    for (int task = 0; task < (n + 1) * TP; ++task) {
        int rank = task % TP;
        if (task < TP) {
            try {
                TRY(aclrtSetCurrentContext(group->contexts[rank]));
                start[rank] = now();
                for (int i = 0; i < n; ++i)
                    plan[i].run(*group->states[rank]);
                end[rank] = now();
            } catch (const std::exception &err) {
                fprintf(stderr, "fatal DRAM restore on rank %d: %s\n", rank, err.what());
                fflush(nullptr);
                fatal(71);
            }
        } else {
            int i = task / TP - 1;
            const auto &p = plan[i];
            uint32_t actual[4];
            check_prefix(p.host + rank * p.stride, p.stride, actual);
            damaged |= memcmp(actual, spans[i].expected + 4 * rank, sizeof(actual)) != 0;
        }
    }
    *copy_us = uint64_t(1e6 * (*std::max_element(end, end + TP) -
                              *std::min_element(start, start + TP)));
    return damaged;
}

extern "C" void watch_failures(int fd) { failure_fd.store(fd); }

extern "C" int execute(Input *input, int *admitted, Output *out, uint16_t *logits,
                       Media *media) {
    group->submit({input, admitted, out, logits, 0, nullptr, media});
    return out->check(*input);
}

// Keep execute() and the plan ABI unchanged for unmodified requests.
extern "C" int execute_controlled(Input *input, int *admitted, Output *out,
                                  uint16_t *logits, Media *media, sampling::Control *controls) {
    Task t{input, admitted, out, logits, 0, nullptr, media};
    t.controls = controls;
    group->submit(t);
    return out->check(*input);
}

extern "C" void encode_image(Picture *pic) {
    Task t;
    t.action = 3;
    t.pic = pic;
    group->submit(t);
}

extern "C" int replace_plan(const char *path) {
    try {
        auto other = path ? std::make_unique<Module>(path) : std::move(group->previous);
        if (!other)
            return -1;
        Task t;
        t.action = 1;
        group->submit(t);
        group->previous = std::move(group->plan);
        group->plan = std::move(other);
        return 0;
    } catch (const std::exception &err) {
        fprintf(stderr, "replacement rejected: %s\n", err.what());
        return -1;
    }
}

extern "C" void shutdown_engine() {
    Task t;
    t.action = 2;
    group->submit(t);
    for (auto &worker : group->workers)
        worker.join();
    dlclose(group->second);
    dlclose(group->kernels);
    group.reset();
    aclnnFinalize();
    aclFinalize();
}
