// Orin SM87, signed INT8 X[M,K] @ W[N,K]^T. Fold FP32 scales into FP16 output.
// Block, grid, arguments and macro dimensions match original/tc87/fused.cu.
// PACK_B changes only the physical weight layout. No additional quantization.
#ifndef PACK_B
#define PACK_B 0
#endif
#ifndef WB
#define WB 0
#endif
#ifndef FIX_K
#define FIX_K 0
#endif
#define INLINE __device__ __forceinline__
using I8 = signed char;
using U32 = unsigned;
using F16 = unsigned short;
constexpr int BM=TM*RM, BN=TN*RN, NT=RM*RN*32, BS=(BM+BN)*64;
constexpr int A_COPIES=BM*4/NT, B_COPIES=BN*4/NT, STEP=NT/4;
constexpr int MA=TM/16, NB=TN/16;
static_assert((TM==32 || TM==64) && (TN==32 || TN==64), "bad warp tile");
static_assert(STAGES>=2 && STAGES<=4 && BS*STAGES<=49152, "bad shared memory usage");
static_assert(NT<=1024 && BM*4%NT==0 && BN*4%NT==0, "bad transfer layout");
static_assert(GROUP_M>0 && (GROUP_M&(GROUP_M-1))==0, "bad CTA order");
static_assert(FIX_K>=0 && FIX_K<=8192 && FIX_K%64==0, "bad fixed K");
static_assert((PACK_B==0 || PACK_B==1) && (WB==0 || WB==1), "bad mode");

INLINE U32 sw(int r, int byte) { return r*64 + (byte ^ ((r & 6)<<3)); }

INLINE void cp16(U32 sm, const I8* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                 "r"(sm), "l"(global) : "memory");
}

// Precompute row pointers and the per-thread shared-memory phase outside K.
// STEP is always a multiple of 8, so all copies use the very same XOR phase.
struct Src {
    const I8* a[A_COPIES];
    const I8* b[B_COPIES];
    U32 dst;

    INLINE void init(U32 sm, const I8* x, const I8* w, int row, int col, int m, int k) {
        const int r=threadIdx.x/4, byte=(threadIdx.x&3)*16;
        dst=sm+sw(r,byte);
        #pragma unroll
        for (int i=0; i<A_COPIES; ++i)
            a[i]=x+min(row+r+i*STEP,m-1)*k+byte; // Invalid outputs never stored.
        #pragma unroll
        for (int i=0; i<B_COPIES; ++i) {
            int c=col+r+i*STEP;
#if PACK_B
            // W.view(N/32,32,K/64,64).transpose(1,2).contiguous()
            b[i]=w+(c&~31)*k+(c&31)*64+byte;
#else
            b[i]=w+c*k+byte;
#endif
        }
    }
    INLINE void issue(int slot, int t, int tiles) const {
        if (t<tiles) {
            #pragma unroll
            for (int i=0; i<A_COPIES; ++i)
                cp16(dst+slot+i*STEP*64, a[i]+t*64);
            #pragma unroll
            for (int i=0; i<B_COPIES; ++i)
                cp16(dst+slot+(BM+i*STEP)*64, b[i]+t*(PACK_B ? 2048 : 64));
        }
        // An empty commit maintains the wait_group distance during drain.
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

INLINE void ld4(U32 src, U32 *v) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]) : "r"(src) : "memory");
}
INLINE void mma(const U32 *a, U32 b0, U32 b1, int *c) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
using Acc = int[MA][NB*2][4];
INLINE void product(const U32 *a, const U32 *b, int *c0, int *c1) {
    // Both ld4 operands use the same lane pattern. B groups 0 and 2 share
    // the lower eight columns, groups 1 and 3 the upper eight columns.
    mma(a,b[0],b[2],c0);
    mma(a,b[1],b[3],c1);
}
INLINE void compute(U32 pa, U32 pb, Acc &acc) {
    // Keep the shorter strip of fragments; stream the other in 16-row chunks.
#if TM <= TN
    U32 a[MA][4];
    #pragma unroll
    for (int i=0; i<MA; ++i) ld4(pa+i*1024,a[i]);
    #pragma unroll
    for (int j=0; j<NB; ++j) {
        U32 b[4];
        ld4(pb+j*1024,b);
        #pragma unroll
        for (int i=0; i<MA; ++i)
            product(a[i],b,acc[i][j*2],acc[i][j*2+1]);
    }
#else
    U32 b[NB][4];
    #pragma unroll
    for (int j=0; j<NB; ++j) ld4(pb+j*1024,b[j]);
    #pragma unroll
    for (int i=0; i<MA; ++i) {
        U32 a[4];
        ld4(pa+i*1024,a);
        #pragma unroll
        for (int j=0; j<NB; ++j)
            product(a,b[j],acc[i][j*2],acc[i][j*2+1]);
    }
#endif
}

INLINE U32 scaled_pair(const int *v, float x, float2 w) {
    // Preserve the two FP32 products, including the original association.
    float lo=float(v[0])*(x*w.x), hi=float(v[1])*(x*w.y);
    U32 p;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(hi),"f"(lo));
    return p;
}
constexpr int C=TN/8; // 16-byte groups per output row within a warp
INLINE int group16(int row, int j) {
    // Each of eight rows maps a fixed j to different four-bank groups.
    return row*C + (j^(row/(8/C)));
}
INLINE void writeback(Acc &acc, I8 *scratch, const float *xs, const float *ws,
                      F16 *out, int row, int col, int m, int n, int lane) {
    int sub=lane&3, r=lane>>2;
    float2 scales[C];
    #pragma unroll
    for (int j=0; j<C; ++j)
        scales[j]=*reinterpret_cast<const float2*>(ws+col+8*j+2*sub);
#if WB
    // Reclaim the ring after every warp's final ld4. No extra CTA storage.
    static_assert(RM*RN*8*TN*2<=BS*STAGES,"insufficient scratch");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    U32 *buf=reinterpret_cast<U32*>(scratch)+(threadIdx.x/32)*(8*TN/2);
#endif
    #pragma unroll
    for (int i=0; i<TM/8; ++i) {
        int y=row+i*8+r;
#if WB
        float x=(y<m) ? xs[y] : 0.f;
        #pragma unroll
        for (int j=0; j<C; ++j)
            buf[4*group16(r,j)+sub]=scaled_pair(acc[i/2][j]+2*(i&1),x,scales[j]);
        __syncwarp();
        #pragma unroll
        for (int h=0; h<C/4; ++h) {
            int rr=lane/C+h*(32/C), j=lane%C;
            int dst=row+i*8+rr;
            if (dst<m)
                *reinterpret_cast<uint4*>(out+dst*n+col+8*j)=
                    reinterpret_cast<const uint4*>(buf)[group16(rr,j)];
        }
        if (i+1<TM/8) __syncwarp();
#else
        if (y<m) {
            float x=xs[y];
            #pragma unroll
            for (int j=0; j<C; ++j)
                *reinterpret_cast<U32*>(out+y*n+col+8*j+2*sub)=
                    scaled_pair(acc[i/2][j]+2*(i&1),x,scales[j]);
        }
#endif
    }
}

extern "C" __global__ __launch_bounds__(NT) void fused(
    const I8* __restrict__ a, const I8* __restrict__ b,
    const float* __restrict__ xs, const float* __restrict__ ws,
    F16* __restrict__ out, int m, int n, int k) {
    __shared__ __align__(16) I8 buffer[BS*STAGES];
    const U32 base=__cvta_generic_to_shared(buffer);
    int bx=blockIdx.x, by=blockIdx.y;
    // Exact baseline strip order. Full strips use only power-of-two math.
    if (GROUP_M>1) {
        int first=by&-GROUP_M;
        int idx=(by-first)*int(gridDim.x)+bx;
        int height=int(gridDim.y)-first;
        if (height>=GROUP_M) {
            by=first+(idx%GROUP_M);
            bx=idx/GROUP_M;
        } else {
            bx=idx/height;
            by=first+(idx-bx*height);
        }
    }
    int row=by*BM, col=bx*BN;
    int warp=threadIdx.x/32, lane=threadIdx.x&31;
    int wr=(warp/RN)*TM, wc=(warp%RN)*TN;
    int width=FIX_K ? FIX_K : k;
    int tiles=width/64;
    Src src;
    src.init(base,a,b,row,col,m,width);
    #pragma unroll
    for (int i=0; i<STAGES-1; ++i) src.issue(i*BS,i,tiles);

    Acc acc={};
    int read=0, write=(STAGES-1)*BS;
    int phase=sw(lane&15,(lane>>4)*16);
    #pragma unroll 1
    for (int t=0; t<tiles; ++t) {
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES-2) : "memory");
        __syncthreads(); // Both the current stage and the recycled slot are safe.
        src.issue(write,t+STAGES-1,tiles);
        U32 ptr=base+read;
        compute(ptr+wr*64+phase,ptr+(BM+wc)*64+phase,acc);
        compute(ptr+wr*64+(phase^32),ptr+(BM+wc)*64+(phase^32),acc);
        write=read;
        read=(read+BS==BS*STAGES ? 0 : read+BS);
    }
    writeback(acc,buffer,xs,ws,out,row+wr,col+wc,m,n,lane);
}
