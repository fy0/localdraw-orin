// SM87. Non-overlapping continuous buffers, one block per row, 32..512 threads.

#define DEVICE __device__ __forceinline__
typedef unsigned short H;
typedef unsigned int U32;
constexpr U32 FULL = 0xffffffffu;
DEVICE float loadh(H x) {
    float y;
    asm("cvt.f32.f16 %0,%1;" : "=f"(y) : "h"(x));
    return y;
}
DEVICE H halfbits(float x) {
    H y;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(y) : "f"(x));
    return y;
}
DEVICE float rh(float x) { return loadh(halfbits(x)); }

DEVICE void butterfly(float4 &p) {
    float b=(((p.x+p.y)+p.z)+p.w)*0.5f;
    p=make_float4(b-p.w,b-p.z,b-p.y,b-p.x);
}

// Swap a bit of the register index with a bit of the lane index.
template<int D> DEVICE void swapbit(float &p,float &q,int lane) {
    bool hi=(lane&D)!=0;
    float other=__shfl_xor_sync(FULL,hi?p:q,D);
    p=hi?other:p;
    q=hi?q:other;
}
template<int D> DEVICE void transpose(float4 &v,int lane) {
    swapbit<D>(v.x,v.y,lane);   swapbit<D>(v.z,v.w,lane);
    swapbit<2*D>(v.x,v.z,lane); swapbit<2*D>(v.y,v.w,lane);
}

// Two independent groups per warp. After the second transpose the register
// digit is the original step-16 digit, and lanes hold steps 1 and 4.
DEVICE float4 rot64(ushort4 h,int lane) {
    float4 p=make_float4(loadh(h.x),loadh(h.y),loadh(h.z),loadh(h.w));
    butterfly(p);
    transpose<1>(p,lane); butterfly(p);
    transpose<4>(p,lane); butterfly(p);
    return p;
}
DEVICE void step64(float &a,float &b,int lane) {
    float aa=__shfl_xor_sync(FULL,a,16), bb=__shfl_xor_sync(FULL,b,16);
    bool hi=lane&16;
    float h=(((a+aa)+(hi?bb:b))+(hi?b:bb))*0.5f;
    a=h-bb; b=h-aa;
}
DEVICE float round_and_max(float4 &v) {
    v=make_float4(rh(v.x),rh(v.y),rh(v.z),rh(v.w));
    return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
}
DEVICE float warp_max(float x) {
#if __CUDA_ARCH__ >= 800
    // All values are nonnegative, so integer bit order agrees with float.
    return __uint_as_float(__reduce_max_sync(FULL,__float_as_uint(x)));
#else
    for (int d=16; d; d>>=1) x=fmaxf(x,__shfl_xor_sync(FULL,x,d));
    return x;
#endif
}
DEVICE int quant(float x,float inv) {
    return __float2int_rn(rh(__fmul_rn(x,inv)));
}
DEVICE U32 pack(float4 v,float inv,int lane) {
    int x=quant(v.x,inv), y=quant(v.y,inv), z=quant(v.z,inv), w=quant(v.w,inv);
    U32 p;
    asm("{ .reg .b32 t; cvt.pack.sat.s8.s32.b32 t,%4,%3,0;"
        " cvt.pack.sat.s8.s32.b32 %0,%2,%1,t; }"
        : "=r"(p) : "r"(x),"r"(y),"r"(z),"r"(w));
    // Transpose four bytes instead of four floats to restore consecutive K.
    p=__byte_perm(p,__shfl_xor_sync(FULL,p,1),(lane&1)?0x3715:0x6240);
    p=__byte_perm(p,__shfl_xor_sync(FULL,p,2),(lane&2)?0x3276:0x5410);
    return p;
}

// Launch exactly K / (4 * P * UNROLL) threads. P = 1 or 2 words per lane.
template<int P,int UNROLL>
DEVICE void rotate_body(const ushort4 *__restrict__ x,U32 *__restrict__ y,float *sc) {
    __shared__ float maxima[16];
    const int t=threadIdx.x, lane=t&31, warp=t>>5, row=blockIdx.x;
    const int stride=P*blockDim.x;
    const int first=row*stride*UNROLL+warp*(32*P);
    const int dst=(lane&16)|((lane&3)<<2)|((lane>>2)&3);
    float4 reg[UNROLL][P];
    float m=0.f;
    #pragma unroll
    for (int i=0;i<UNROLL;++i) {
        const int base=first+i*stride+lane;
        reg[i][0]=rot64(x[base],lane);
        if (P==2) {
            reg[i][1]=rot64(x[base+32],lane);
            float4 &a=reg[i][0], &b=reg[i][1];
            step64(a.x,b.x,lane); step64(a.y,b.y,lane);
            step64(a.z,b.z,lane); step64(a.w,b.w,lane);
        }
        #pragma unroll
        for (int j=0;j<P;++j) m=fmaxf(m,round_and_max(reg[i][j]));
    }
    m=warp_max(m);
    if (lane==0) maxima[warp]=m;
    __syncthreads();
    m=warp_max(lane<(blockDim.x>>5)?maxima[lane]:0.f);
    float scale=fmaxf(m/127.f,1.e-30f);
    if (t==0) sc[row]=scale;
    float h=rh(scale);
    // Both operands have already been rounded to binary16. Keep the
    // reciprocal in FP32 and round the quotient to half before integer RN.
    float inv=__frcp_rn(h==0.f?0.00006103515625f:h);
    #pragma unroll
    for (int i=0;i<UNROLL;++i) {
        #pragma unroll
        for (int j=0;j<P;++j)
            y[first+i*stride+j*32+dst]=pack(reg[i][j],inv,lane);
    }
}
#define ROT(G,P,R) extern "C" __global__ void rot##G##_##R( \
    const ushort4 *x,U32 *y,float *sc) { rotate_body<P,R>(x,y,sc); }
ROT(64,1,1) ROT(64,1,2) ROT(64,1,4) ROT(64,1,8)
ROT(256,2,1) ROT(256,2,2) ROT(256,2,4)

#undef ROT

// Half-pair variant. Round immediately after the last FP32 butterfly, keep
// two samples per register until the row scale is known. No FTZ or fast math.
// Fold the fixed divisor into the high and low FP32 parts of 1/127.
// One multiply and one FMA agree with division for every nonnegative
// binary16 maximum. Verify both FP32 bit patterns with verify_pair.py.
DEVICE float pair_scale(float m) {
    float high=__uint_as_float(0x3c010204u);
    float low=__uint_as_float(0x2e010204u);
    return fmaxf(__fmaf_rn(m,high,__fmul_rn(m,low)),1.e-30f);
}
DEVICE U32 as_half2(float x,float y) {
    U32 u;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(u) : "f"(y),"f"(x));
    return u;
}
DEVICE U32 max_half2(U32 x,U32 y) {
    U32 m;
    asm("max.f16x2 %0,%1,%2;" : "=r"(m) : "r"(x),"r"(y));
    return m;
}
DEVICE uint2 pair_round(float4 p,U32 &absmax2) {
    uint2 h=make_uint2(as_half2(p.x,p.y),as_half2(p.z,p.w));
    U32 m=max_half2(h.x&0x7fff7fffu,h.y&0x7fff7fffu);
    absmax2=max_half2(absmax2,m);
    return h;
}
DEVICE float pair_peak(U32 absmax2) {
    U32 m=max(absmax2&0xffffu,absmax2>>16);
    return loadh((H)__reduce_max_sync(FULL,m));
}
DEVICE U32 quant_pair(U32 v,float inv) {
    float lo=__fmul_rn(loadh((H)v),inv);
    float hi=__fmul_rn(loadh((H)(v>>16)),inv);
    U32 p=as_half2(lo,hi);
    // Clamp before RN to integer to cover the entire tiny-scale range.
    // Values [1536-128,1536+127] have binary16 spacing 1. Addition with
    // round-to-nearest-even yields signed bytes in bits [7:0] and [23:16].
    U32 out;
    asm("{ .reg .b32 t; "
        "max.f16x2 t,%1,%2; "              // -128
        "min.f16x2 t,t,%3; "             // +127
        "add.rn.f16x2 %0,t,%4; }"        // +1536
        : "=r"(out) : "r"(p),"r"(0xd800d800u),"r"(0x57f057f0u),"r"(0x66006600u));
    return out;
}
template<bool PERM> DEVICE U32 pair_pack(uint2 v,float inv,int lane) {
    U32 p=__byte_perm(quant_pair(v.x,inv),quant_pair(v.y,inv),0x6420);
    if (!PERM) {
        p=__byte_perm(p,__shfl_xor_sync(FULL,p,1),(lane&1)?0x3715:0x6240);
        p=__byte_perm(p,__shfl_xor_sync(FULL,p,2),(lane&2)?0x3276:0x5410);
    }
    return p;
}

// For PERM=true the activation stays in register order. In each 64-wide
// slab, K digits [d2,d1,d0] become [d1,d0,d2] (base 4). Apply the same
// permutation to W once, before optionally packing its [32,64] tiles.
template<int P,int UNROLL,bool PERM>
DEVICE void pair_body(const ushort4 *__restrict__ x,U32 *__restrict__ y,float *sc) {
    __shared__ float maxima[16];
    const int t=threadIdx.x, lane=t&31, warp=t>>5, row=blockIdx.x;
    const int stride=P*blockDim.x;
    const int first=row*stride*UNROLL+warp*(32*P);
    const int dst=PERM?lane:((lane&16)|((lane&3)<<2)|((lane>>2)&3));
    uint2 reg[UNROLL][P];
    U32 absmax2=0;
    #pragma unroll
    for (int i=0;i<UNROLL;++i) {
        const int base=first+i*stride+lane;
        float4 a=rot64(x[base],lane);
        if (P==2) {
            float4 b=rot64(x[base+32],lane);
            step64(a.x,b.x,lane); step64(a.y,b.y,lane);
            step64(a.z,b.z,lane); step64(a.w,b.w,lane);
            reg[i][1]=pair_round(b,absmax2);
        }
        reg[i][0]=pair_round(a,absmax2);
    }
    float m=pair_peak(absmax2);
    if (lane==0) maxima[warp]=m;
    __syncthreads();
    m=warp_max(lane<(blockDim.x>>5)?maxima[lane]:0.f);
    float scale=pair_scale(m);
    if (t==0) sc[row]=scale;
    float h=rh(scale);
    float inv=__frcp_rn(h==0.f?0.00006103515625f:h);
    #pragma unroll
    for (int i=0;i<UNROLL;++i) {
        #pragma unroll
        for (int j=0;j<P;++j)
            y[first+i*stride+j*32+dst]=pair_pack<PERM>(reg[i][j],inv,lane);
    }
}
#define PAIR(G,P,R) extern "C" __global__ void pair##G##_##R( \
    const ushort4 *x,U32 *y,float *sc) { pair_body<P,R,false>(x,y,sc); } \
    extern "C" __global__ void perm##G##_##R( \
    const ushort4 *x,U32 *y,float *sc) { pair_body<P,R,true>(x,y,sc); }
PAIR(64,1,1) PAIR(64,1,2) PAIR(64,1,4) PAIR(64,1,8)
PAIR(256,2,1) PAIR(256,2,2) PAIR(256,2,4)
#undef PAIR
