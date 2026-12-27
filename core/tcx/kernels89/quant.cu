// Standalone SM89 NVRTC ConvRot. Inputs are contiguous [M,K] in their
// native 16-bit format, outputs are signed INT8 [M,K] and FP32 [M].
// Each block handles one complete row with 32..512 full-warp threads.
// p_* leaves the low K digit in register order, requiring the matching
// weight permutation. q_* preserves the original contiguous K order.
//
// For g=256 the reference is CK 0.2.44 CUDA (ops/int8_linear.cu,
// convrot64_quantize_row). Ordered signed H4 sums, unrounded FP32 peak.
// For g=64 use the original SM87 butterfly and dtype-rounded peak.
// No half arithmetic or half conversions in the BF16 path.
namespace tc89_q {
#define QD __device__ __forceinline__
using U32=unsigned int;
using H=unsigned short;
constexpr U32 MASK=0xffffffffu;

template<bool BF> QD float decode(H bits) {
    if constexpr (BF) return __uint_as_float(U32(bits)<<16);
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(bits));
    return f;
}
template<bool BF> QD U32 two(float lo,float hi) {
    U32 x;
    if constexpr (BF)
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(x) : "f"(hi),"f"(lo));
    else
        asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(x) : "f"(hi),"f"(lo));
    return x;
}
template<bool BF> QD float round_one(float value) {
    H h;
    if constexpr (BF)
        asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(h) : "f"(value));
    else
        asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(value));
    return decode<BF>(h);
}

// Preserve the reduction order, including the flush-to-zero behavior
// of the CK CUDA fast ConvRot path, without compiling with fast math.
QD float add(float x,float y) {
    float f;
    asm("add.rn.ftz.f32 %0,%1,%2;" : "=f"(f) : "f"(x),"f"(y));
    return f;
}
QD float half_sum(float x,float y,float z) {
    float t=add(add(x,y),z),f;
    asm("mul.rn.ftz.f32 %0,%1,0f3f000000;" : "=f"(f) : "f"(t));
    return f;
}
template<bool FUSED256> QD void h4(float4 &v) {
    const float a=v.x,b=v.y,c=v.z,d=v.w;
    if constexpr (FUSED256) {
        float sum=add(a,b),diff=add(a,-b);
        v=make_float4(half_sum(sum,c,-d),half_sum(sum,-c,d),
                      half_sum(diff,c,d),half_sum(-diff,c,d));
    } else {
        const float s=(((a+b)+c)+d)*.5f;
        v=make_float4(s-d,s-c,s-b,s-a);
    }
}
template<int D> QD void swapbit(float &p,float &q,int lane) {
    bool hi=(lane&D)!=0;
    float peer=__shfl_xor_sync(MASK,hi?p:q,D);
    p=hi?peer:p;
    q=hi?q:peer;
}
template<int D> QD void transpose(float4 &v,int lane) {
    swapbit<D>(v.x,v.y,lane); swapbit<D>(v.z,v.w,lane);
    swapbit<2*D>(v.x,v.z,lane); swapbit<2*D>(v.y,v.w,lane);
}
template<bool BF,bool FUSED256> QD float4 first64(ushort4 x,int lane) {
    float4 v=make_float4(decode<BF>(x.x),decode<BF>(x.y),decode<BF>(x.z),decode<BF>(x.w));
    h4<FUSED256>(v);
    transpose<1>(v,lane); h4<FUSED256>(v);
    transpose<4>(v,lane); h4<FUSED256>(v);
    return v;
}
// Low lanes own result 0 and 2. High lanes own result 1 and 3.
// Select c,d in original order before the two independent signed sums.
QD void final256(float &a,float &b,int lane) {
    float aa=__shfl_xor_sync(MASK,a,16);
    float bb=__shfl_xor_sync(MASK,b,16);
    bool hi=(lane&16)!=0;
    float c=hi?bb:b,d=hi?b:bb;
    float sum=add(a,aa),diff=add(a,-aa);
    a=half_sum(sum,hi?-c:c,hi?d:-d);
    b=half_sum(diff,c,d);
}

template<bool BF,bool FUSED256>
QD uint2 hold(float4 v,U32 &maxbits) {
    uint2 p=make_uint2(two<BF>(v.x,v.y),two<BF>(v.z,v.w));
    if constexpr (FUSED256) {
        float f=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
        maxbits=max(maxbits,__float_as_uint(f));
    } else {
        // Positive 16-bit floating values sort by unsigned bit pattern.
        U32 a=p.x & 0x7fff7fffu,b=p.y & 0x7fff7fffu;
        U32 m=max(max(a&65535u,a>>16),max(b&65535u,b>>16));
        maxbits=max(maxbits,m);
    }
    return p;
}
template<bool BF> QD U32 quotient(U32 v,float inv) {
    float x=__fmul_rn(decode<BF>((H)v),inv);
    float y=__fmul_rn(decode<BF>((H)(v>>16)),inv);
    U32 p=two<BF>(x,y);
    if constexpr (BF) {
        // Round to BF16 before RN-to-integer. Half precision would not
        // behave identically around the quantizer's tie points.
        const float lo=decode<true>((H)p), hi=decode<true>((H)(p>>16));
        int a=__float2int_rn(fminf(127.f,fmaxf(-128.f,lo)));
        int b=__float2int_rn(fminf(127.f,fmaxf(-128.f,hi)));
        return (U32(a)&255u)|((U32(b)&255u)<<16);
    } else {
        // Same 1536 bias trick as SM87. This is only valid for FP16.
        U32 result;
        asm("{ .reg .b32 u; max.f16x2 u,%1,%2; min.f16x2 u,u,%3;"
            "add.rn.f16x2 %0,u,%4; }" : "=r"(result)
            : "r"(p),"r"(0xd800d800u),"r"(0x57f057f0u),"r"(0x66006600u));
        return result;
    }
}
template<bool BF,bool PERM> QD U32 bytes4(uint2 v,float inv,int lane) {
    U32 q=__byte_perm(quotient<BF>(v.x,inv),quotient<BF>(v.y,inv),0x6420);
    if constexpr (!PERM) {
        q=__byte_perm(q,__shfl_xor_sync(MASK,q,1),(lane&1)?0x3715:0x6240);
        q=__byte_perm(q,__shfl_xor_sync(MASK,q,2),(lane&2)?0x3276:0x5410);
    }
    return q;
}

template<bool BF,int GROUP,int U,bool PERM>
QD void row(const ushort4 *__restrict__ x,U32 *__restrict__ y,float *__restrict__ xs) {
    constexpr bool FUSED256=GROUP==256;
    constexpr int P=FUSED256?2:1;
    __shared__ U32 maxima[16];
    int t=threadIdx.x, lane=t&31, warp=t>>5;
    int stride=P*blockDim.x;
    int first=blockIdx.x*stride*U+warp*(P*32);
    int dst=PERM?lane:((lane&16)|((lane&3)<<2)|((lane>>2)&3));
    U32 mb=0;
    uint2 reg[U][P];
    #pragma unroll
    for (int i=0;i<U;++i) {
        int offset=first+i*stride+lane;
        float4 a=first64<BF,FUSED256>(x[offset],lane);
        if constexpr (FUSED256) {
            float4 b=first64<BF,true>(x[offset+32],lane);
            final256(a.x,b.x,lane); final256(a.y,b.y,lane);
            final256(a.z,b.z,lane); final256(a.w,b.w,lane);
            reg[i][1]=hold<BF,true>(b,mb);
        }
        reg[i][0]=hold<BF,FUSED256>(a,mb);
    }
    mb=__reduce_max_sync(MASK,mb);
    if (!lane) maxima[warp]=mb;
    __syncthreads();
    mb=__reduce_max_sync(MASK,lane<(blockDim.x>>5)?maxima[lane]:0u);
    float maximum=FUSED256?__uint_as_float(mb):decode<BF>((H)mb);
    maximum=fminf(maximum,BF?__uint_as_float(0x7f7f0000u):65504.f);
    float raw=FUSED256?__fmul_rn(maximum,1.f/127.f):__fdiv_rn(maximum,127.f);
    float scale=fmaxf(raw,1.e-30f);
    if (!t) xs[blockIdx.x]=scale;
    float den=round_one<BF>(scale);
    // Use a nonzero scale for very small half rows. BF16 can represent
    // the positive scale floor, so this branch only affects FP16.
    if constexpr (!BF) den=den==0.f?0.00006103515625f:den;
    float inv=__frcp_rn(den);
    #pragma unroll
    for (int i=0;i<U;++i) {
        #pragma unroll
        for (int j=0;j<P;++j)
            y[first+i*stride+j*32+dst]=bytes4<BF,PERM>(reg[i][j],inv,lane);
    }
}
#undef QD
}
#define ENTRY(TAG,BF,G,U) \
extern "C" __global__ void q_##TAG##G##_##U(const ushort4*x,unsigned*y,float*s){ \
    tc89_q::row<BF,G,U,false>(x,y,s); } \
extern "C" __global__ void p_##TAG##G##_##U(const ushort4*x,unsigned*y,float*s){ \
    tc89_q::row<BF,G,U,true>(x,y,s); }
#define SETS(TAG,BF) \
ENTRY(TAG,BF,64,1) ENTRY(TAG,BF,64,2) ENTRY(TAG,BF,64,4) ENTRY(TAG,BF,64,8) \
ENTRY(TAG,BF,256,1) ENTRY(TAG,BF,256,2) ENTRY(TAG,BF,256,4)
SETS(bf,true)
SETS(fp,false)
#undef SETS
#undef ENTRY
