// SM89 or SM87 independently compiled, ordinary row-major signed bytes.
// X[M,K], W[N,K], FP32 xs[M], ws[N], output Y[M,N], optional bias[N].
// The caller validates positive dimensions, K%64==0, K<=8192, N%BN==0,
// 32-bit tensor offsets, and alignment X/W/Y 16 B, xs/bias 4 B and ws 8 B.
#ifndef FIX_K
#define FIX_K 0
#endif
#ifndef BF16
#define BF16 0
#endif
#ifndef WB
#define WB 2
#endif
#ifndef CK_ORDER
#define CK_ORDER BF16
#endif
#define D __device__ __forceinline__
using Byte = signed char;
using U = unsigned;
using H = unsigned short;
constexpr int BM=TM*RM, BN=TN*RN, NT=RM*RN*32, BS=(BM+BN)*64;
constexpr int R=TM/8, C=TN/8, STEP=NT/4;
static_assert((TM==32||TM==64) && (TN==32||TN==64),"bad warp dimensions");
static_assert(STAGES>=2 && STAGES<=4 && BS*STAGES<=49152,"bad stage count");
static_assert(NT<=1024 && BM%STEP==0 && BN%STEP==0,"bad CTA layout");
static_assert(FIX_K>=0 && FIX_K<=8192 && FIX_K%64==0,"bad fixed K");
static_assert(GROUP_M>=1 && GROUP_M<=32 && WB>=0 && WB<=2,"bad grouping or writeback");
static_assert((BF16==0||BF16==1) && (CK_ORDER==0||CK_ORDER==1),"bad dtype or epilogue");

D U sw(int r,int byte) {return (r*64+byte)^((r&6)<<3);}
D void cp(U dst,const Byte* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                 "r"(dst), "l"(src) : "memory");
}
D void submit(U dst, const Byte* x, const Byte* w, int row, int col,
              int m, int k, int tile, int tiles) {
    if(tile<tiles) {
        int r=threadIdx.x>>2, b=(threadIdx.x&3)*16;
        U start=dst+sw(r,b);
        int q=tile*64+b;
        // All copied row offsets are multiples of 8, preserving the XOR.
        // Tail rows read a valid source row and are masked in the epilogue.
        #pragma unroll
        for(int i=0;i<BM;i+=STEP)
            cp(start+i*64, x+min(row+r+i,m-1)*k+q);
        #pragma unroll
        for(int j=0;j<BN;j+=STEP)
            cp(start+(BM+j)*64, w+(col+r+j)*k+q);
    }
    // Empty commits maintain the wait_group distance during drain.
    asm volatile("cp.async.commit_group;" ::: "memory");
}
D void load4(U p,int *v) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]) : "r"(p) : "memory");
}
D void dot(const int *a,const int *b,int *v) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(v[0]),"+r"(v[1]),"+r"(v[2]),"+r"(v[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}

D U pack(float x,float y) {
    U result;
#if BF16
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(result):"f"(y),"f"(x));
#else
    asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(result):"f"(y),"f"(x));
#endif
    return result;
}
D float unpack(H x) {
#if BF16
    return __uint_as_float(U(x)<<16);
#else
    float y;
    asm("cvt.f32.f16 %0,%1;":"=f"(y):"h"(x));
    return y;
#endif
}
D U output_pair(const int *v, float xs, float2 ws, U b, bool biased) {
#if CK_ORDER
    // Match the CK CUTLASS visitor order. Bias is stored in the output
    // dtype, expanded before FP32 addition and rounded with the final cast.
    float x=__fmul_rn(__fmul_rn(float(v[0]),xs),ws.x);
    float y=__fmul_rn(__fmul_rn(float(v[1]),xs),ws.y);
    if (biased) {
        x=__fadd_rn(x,unpack(H(b)));
        y=__fadd_rn(y,unpack(H(b>>16)));
    }
    return pack(x,y);
#else
    // Preserve output-type rounding before bias addition.
    float x=float(v[0])*(xs*ws.x);
    float y=float(v[1])*(xs*ws.y);
    U p=pack(x,y);
    if (biased) {
#if BF16
        return pack(__fadd_rn(unpack(H(p)),unpack(H(b))),
                    __fadd_rn(unpack(H(p>>16)),unpack(H(b>>16))));
#else
        U result;
        asm("add.rn.f16x2 %0,%1,%2;":"=r"(result):"r"(p),"r"(b));
        return result;
#endif
    }
    return p;
#endif
}
D int slot(int r,int j) {return r*C+(j^(r/(8/C)));}

using Acc = int[TM/16][TN/8][4];
D void emit(Acc& acc, Byte* scratch, const float *xs, const float *ws,
            H *y, const H *bias, int m, int n, int row, int col, int lane) {
    const int sub=lane&3, r=lane>>2;
    float x[R];
    #pragma unroll
    for (int i=0;i<R;++i)
        x[i]=(row+r+i*8<m)?xs[row+r+i*8]:0.f;
#if WB==1
    static_assert((NT/32)*8*TN*2<=BS*STAGES,"writeback tile too large");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    U *buf=reinterpret_cast<U*>(scratch)+(threadIdx.x/32)*8*TN/2;
#endif
#if WB!=2
    float2 scale[C];
    U bias2[C];
    #pragma unroll
    for (int j=0;j<C;++j) {
        int c=col+8*j+2*sub;
        scale[j]=*reinterpret_cast<const float2*>(ws+c);
        bias2[j]=bias?*reinterpret_cast<const U*>(bias+c):0u;
    }
    #pragma unroll
    for (int i=0;i<R;++i) {
#if WB==1
        #pragma unroll
        for (int j=0;j<C;++j)
            buf[4*slot(r,j)+sub]=output_pair(&acc[i/2][j][2*(i&1)],x[i],
                                          scale[j],bias2[j],bias!=nullptr);
        __syncwarp();
        #pragma unroll
        for (int h=0;h<C/4;++h) {
            int rr=lane/C+h*(32/C), j=lane%C, dst=row+i*8+rr;
            if (dst<m)
                *reinterpret_cast<uint4*>(y+dst*n+col+8*j)=
                    reinterpret_cast<uint4*>(buf)[slot(rr,j)];
        }
        if (i+1<R) __syncwarp();
#else
        int dst=row+i*8+r;
        if (dst<m) {
            #pragma unroll
            for(int j=0;j<C;++j)
                *reinterpret_cast<U*>(y+dst*n+col+8*j+2*sub)=
                    output_pair(&acc[i/2][j][2*(i&1)],x[i],scale[j],bias2[j],bias!=nullptr);
        }
#endif
    }
#else
    // WB=2 handles two
    // fragments and exchanges one paired word with the neighboring lane.
    constexpr int F=2;
    #pragma unroll
    for (int j=0;j<C;j+=F) {
        float2 scale[F];
        U bias2[F];
        #pragma unroll
        for (int t=0;t<F;++t) {
            int c=col+8*(j+t)+2*sub;
            scale[t]=*reinterpret_cast<const float2*>(ws+c);
            bias2[t]=bias?*reinterpret_cast<const U*>(bias+c):0u;
        }
        #pragma unroll
        for (int i=0;i<R;++i) {
            int dst=row+i*8+r;
            U lo=output_pair(&acc[i/2][j][2*(i&1)],x[i],scale[0],bias2[0],bias!=nullptr);
            U hi=output_pair(&acc[i/2][j+1][2*(i&1)],x[i],scale[1],bias2[1],bias!=nullptr);
            // Four lanes own two groups of eight 16-bit columns of the
            // same row. Transpose sublane bit 0 with fragment bit 0.
            // The resulting lane starts are 0,8,4,12 within the 32B sector.
            // No divergent predicate is allowed before the full warp shuffle.
            bool odd=sub&1;
            U other=__shfl_xor_sync(0xffffffffu,odd?lo:hi,1);
            uint2 words=make_uint2(odd?other:lo,odd?hi:other);
            if (dst<m)
                *reinterpret_cast<uint2*>(y+dst*n+col+8*j+2*(sub&2)+8*(sub&1))=words;
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(NT) void fused(
    const Byte *__restrict__ X, const Byte *__restrict__ W,
    const float *__restrict__ xs, const float *__restrict__ ws,
    H *__restrict__ Y, int M, int N, int K, const H *__restrict__ bias) {
    __shared__ __align__(16) Byte buffer[BS*STAGES];
    U base=__cvta_generic_to_shared(buffer);
    // Scan short M strips to reuse W. Non-power-of-two strip lengths (e.g.
    // 7 for 21 M tiles on MOSS) use the same bijection, including the tail.
    int first=(int(blockIdx.y)/GROUP_M)*GROUP_M;
    int index=(int(blockIdx.y)-first)*int(gridDim.x)+int(blockIdx.x);
    int remaining=int(gridDim.y)-first;
    int local_col=remaining>=GROUP_M?index/GROUP_M:index/remaining;
    int local_row=index-local_col*min(remaining,GROUP_M);
    int row=(first+local_row)*BM, col=local_col*BN;
    int warp=threadIdx.x/32,lane=threadIdx.x&31;
    int wr=(warp/RN)*TM,wc=(warp%RN)*TN;
    int k=FIX_K?FIX_K:K;
    int tiles=k/64;
    Acc acc={};
    #pragma unroll
    for(int t=0;t<STAGES-1;++t)
        submit(base+t*BS,X,W,row,col,M,k,t,tiles);
    int head=0, tail=(STAGES-1)*BS;
    int ao=sw(wr+(lane&15),(lane>>4)*16);
    int bo=sw(wc+(lane&7)+((lane>>4)*8),(lane&8)*2);
    #pragma unroll 1
    for (int t=0;t<tiles;++t) {
        asm volatile("cp.async.wait_group %0;"::"n"(STAGES-2):"memory");
        __syncthreads();
        submit(base+tail,X,W,row,col,M,k,t+STAGES-1,tiles);
        U read=base+head;
        #pragma unroll
        for (int u=0;u<2;++u) {
            // Prefetch both whole fragment arrays as in the measured
            // reference. Alternate B row/K lane fields encode both halves.
            int av[TM/16][4],bv[TN/16][4];
            #pragma unroll
            for(int i=0;i<TM/16;++i)
                load4(read+(ao^(u*32))+i*1024,av[i]);
            #pragma unroll
            for(int j=0;j<TN/16;++j)
                load4(read+BM*64+(bo^(u*32))+j*1024,bv[j]);
            #pragma unroll
            for(int i=0;i<TM/16;++i) {
                #pragma unroll
                for(int j=0;j<TN/8;++j)
                    dot(av[i],bv[j/2]+2*(j&1),acc[i][j]);
            }
        }
        tail=head;
        head=(head+BS==BS*STAGES)?0:head+BS;
    }
    emit(acc,buffer,xs,ws,Y,bias,M,N,row+wr,col+wc,lane);
}
