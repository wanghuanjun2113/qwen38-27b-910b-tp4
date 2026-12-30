#include <acl/acl.h>
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void phase4(GM_ADDR recv,GM_ADDR send0,GM_ADDR send1,GM_ADDR send2,GM_ADDR send3){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<int32_t> data(TPosition::VECCALC,0,32);
    LocalTensor<int32_t> flag(TPosition::VECCALC,128,32);
    LocalTensor<int32_t> zero(TPosition::VECCALC,256,32);
    GlobalTensor<int32_t> src,a,b,c,d;
    src.SetGlobalBuffer((__gm__ int32_t*)recv);
    a.SetGlobalBuffer((__gm__ int32_t*)send0);
    b.SetGlobalBuffer((__gm__ int32_t*)send1);
    c.SetGlobalBuffer((__gm__ int32_t*)send2);
    d.SetGlobalBuffer((__gm__ int32_t*)send3);
    Duplicate(flag,1,32);
    Duplicate(zero,0,32);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(a,flag,8);DataCopy(b,flag,8);DataCopy(c,flag,8);DataCopy(d,flag,8);
    int retry=0;
    while(true) {
        DataCopy(data,src,32);
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        int check=data.GetValue(0)&data.GetValue(8)&data.GetValue(16)&data.GetValue(24);
        if(check)break;
        if(++retry==600000){
            DataCopy(src[32],flag,8);
            break;
        }
        SetFlag<HardEvent::S_MTE2>(0);
        WaitFlag<HardEvent::S_MTE2>(0);
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(src,zero,32);
    PipeBarrier<PIPE_ALL>();
}
extern "C" void launch_phase(uint8_t*recv,uint8_t*a,uint8_t*b,uint8_t*c,uint8_t*d,aclrtStream stream){
    phase4<<<1,0,stream>>>(recv,a,b,c,d);
}
