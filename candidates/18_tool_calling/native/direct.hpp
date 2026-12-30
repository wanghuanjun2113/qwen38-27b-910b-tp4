#pragma once
#include "device.hpp"
#include <unistd.h>

// Explicit stream notifications and SDMA. All reductions are on the
// destination card. Each sender writes a separate peer-visible region.
struct Notice {
    Mem memory{};
    char key[TP][4][256]{};
    aclrtNotify arrived[TP][4]{};
};

struct Direct {
    int rank = -1;
    // Two projection buffers, one slice per peer, two quantized send regions.
    // Every rank uses the same offsets. The two halves serialize their transfers.
    static constexpr size_t Budget = 24 * MiB, Pair = TP * Budget;
    static constexpr size_t Codes = 2 * Pair + (TP - 1) * Budget;
    static constexpr size_t Region = Codes + Budget;
    static_assert(Chunk % 256 == 0 && (Chunk / 2 / TP) * Hidden * 2 <= Budget);
    static_assert((Chunk / 2 / TP) * (Hidden + 4) <= Budget / 2);
    Mem local = nullptr;
    Notice *map = nullptr;
    aclrtStream lane[4]{}, transfer{};
    aclrtEvent produced[2]{}, ready[2]{};
    aclrtEvent begin{}, finished[4]{};
    aclrtNotify outgoing[4][4]{};
    void init(int id, Notice *slots, Mem tmp) {
        rank = id;
        map = slots;
        map[id].memory = local = tmp;
        TRY(aclrtCreateEvent(&begin));
        TRY(aclrtCreateStream(&transfer));
        for (int i = 0; i < 2; ++i) {
            TRY(aclrtCreateEvent(&produced[i]));
            TRY(aclrtCreateEvent(&ready[i]));
        }
        for (int j = 1; j < TP; j++) {
            TRY(aclrtCreateStream(lane + j));
            TRY(aclrtCreateEvent(finished + j));
            for (int stage = 0; stage < 4; stage++) {
                auto &me = map[id];
                auto &point = me.arrived[j][stage];
                TRY(aclrtCreateNotify(&point, ACL_NOTIFY_DEFAULT));
                TRY(aclrtNotifyGetExportKey(point, me.key[j][stage], 256, 0));
                int pid = getpid();
                TRY(aclrtNotifySetImportPid(point, &pid, 1));
            }
        }
    }
    void connect() {
        for (int j = 1; j < TP; j++) {
            for (int stage = 0; stage < 4; stage++)
                TRY(aclrtNotifyImportByKey(&outgoing[j][stage], map[rank ^ j].key[j][stage], 0));
        }
    }
    void disconnect() {
        for (int j = 1; j < TP; j++)
            for (int stage = 0; stage < 4; stage++)
                TRY(aclrtDestroyNotify(outgoing[j][stage]));
    }
    void close() {
        for (int j = 1; j < TP; j++) {
            for (int stage = 0; stage < 4; stage++)
                TRY(aclrtDestroyNotify(map[rank].arrived[j][stage]));
            TRY(aclrtDestroyEvent(finished[j]));
            TRY(aclrtDestroyStream(lane[j]));
        }
        TRY(aclrtDestroyEvent(begin));
        for (int i = 0; i < 2; ++i) {
            TRY(aclrtDestroyEvent(produced[i]));
            TRY(aclrtDestroyEvent(ready[i]));
        }
        TRY(aclrtDestroyStream(transfer));
    }
    void signal(int j, int stage) {
        TRY(aclrtRecordNotify(outgoing[j][stage], lane[j]));
        TRY(aclrtWaitAndResetNotify(map[rank].arrived[j][stage], lane[j], 10000));
    }
    void begin_all(aclrtStream main, int phase) {
        TRY(aclrtRecordEvent(begin, main));
        for (int j = 1; j < TP; j++) {
            TRY(aclrtStreamWaitEvent(lane[j], begin));
            signal(j, phase);
        }
    }
    void end_all(aclrtStream main, int phase) {
        for (int j = 1; j < TP; j++) {
            signal(j, phase);
            TRY(aclrtRecordEvent(finished[j], lane[j]));
            TRY(aclrtStreamWaitEvent(main, finished[j]));
        }
    }
    void collect(size_t offset, size_t bytes, aclrtStream main, Mem (&part)[TP]) {
        part[rank] = local + offset + rank * bytes;
        begin_all(main, 0);
        for (int j = 1; j < TP; j++) {
            int peer = rank ^ j;
            size_t slot = 2 * Pair + (j - 1) * Budget;
            part[peer] = local + slot;
            TRY(aclrtMemcpyAsync(map[peer].memory + slot, bytes, local + offset + peer * bytes,
                                 bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, lane[j]));
        }
        end_all(main, 1);
    }
    void gather(size_t offset, Mem out, Mem scales, int rows, aclrtStream main) {
        begin_all(main, 2);
        size_t bytes = size_t(rows) * Hidden, scale = size_t(rows) * 4;
        for (int j = 0; j < TP; j++) {
            int r = rank ^ j;
            auto stream = j ? lane[j] : main;
            TRY(aclrtMemcpyAsync(out + r * bytes, bytes, map[r].memory + offset, bytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
            TRY(aclrtMemcpyAsync(scales + r * scale, scale, map[r].memory + offset + bytes, scale,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        }
        end_all(main, 3);
    }
};
