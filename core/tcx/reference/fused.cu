// Orin SM87: A[M,K] @ B[N,K]^T, both signed bytes, no prepacking.
// K tile 64, 16-byte transfers. Swizzle low shared address bits per row pair.
constexpr int BM=TM*RM, BN=TN*RN, NT=RM*RN*32, BS=(BM+BN)*64;
static_assert(BS*STAGES<=49152 && BM*4%NT==0 && BN*4%NT==0,"bad CTA");
__device__ __forceinline__ unsigned sw(int row,int byte) {
    return (row*64+byte)^((row&6)<<3);
}
__device__ __forceinline__ void cp(unsigned dst,const signed char* src,int valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
        "r"(dst),"l"(src),"r"(valid):"memory");
}
__device__ __forceinline__ void stage(unsigned base,const signed char* a,const signed char* b,
        int row,int col,int m,int k,int tile) {
    int off=(threadIdx.x&3)*16;
    int kk=tile*64+off;
    #pragma unroll
    for(int i=0;i<BM*4;i+=NT) {
        int r=(i+threadIdx.x)/4;
        bool valid=row+r<m;
        cp(base+sw(r,off),a+(valid?(row+r)*k:0)+kk,valid?16:0);
    }
    #pragma unroll
    for(int i=0;i<BN*4;i+=NT) {
        int r=(i+threadIdx.x)/4;
        cp(base+BM*64+sw(r,off),b+(col+r)*k+kk,16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void load4(unsigned p,int* v) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":
      "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(p):"memory");
}
__device__ __forceinline__ void dot(const int* a,const int* b,int* c) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":
        "+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):
        "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ unsigned pack(float x,float y) {
    unsigned out;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(out):"f"(y),"f"(x));
    return out;
}
extern "C" __global__ __launch_bounds__(NT) void fused(
 const signed char* __restrict__ a,const signed char* __restrict__ b,
 const float* __restrict__ xs,const float* __restrict__ ws,
 unsigned short* __restrict__ out,int m,int n,int k) {
    __shared__ __align__(16) signed char buffer[BS*STAGES];
    unsigned base=__cvta_generic_to_shared(buffer);
    // Scan a short vertical strip first for L2 reuse of B.
    int flat=blockIdx.y*gridDim.x+blockIdx.x;
    int first=(flat/(GROUP_M*gridDim.x))*GROUP_M;
    int height=min(GROUP_M,int(gridDim.y)-first);
    int idx=flat-first*gridDim.x;
    int row=(first+idx%height)*BM,col=(idx/height)*BN;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int wr=(warp/RN)*TM,wc=(warp%RN)*TN;
    int acc[TM/16][TN/8][4]={};
    int tiles=k/64;
    #pragma unroll
    for(int t=0;t<STAGES-1;t++)
        stage(base+BS*t,a,b,row,col,m,k,t<tiles?t:0);
    #pragma unroll 1
    for(int t=0;t<tiles;t++){
        // Wait for tile t; barrier also retires all consumers of t-1.
        asm volatile("cp.async.wait_group %0;"::"n"(STAGES-2):"memory");
        __syncthreads();
        int future=t+STAGES-1;
        if(future<tiles) stage(base+BS*(future%STAGES),a,b,row,col,m,k,future);
        else asm volatile("cp.async.commit_group;" ::: "memory");
        unsigned tile=base+BS*(t%STAGES);
        #pragma unroll
        for(int u=0;u<2;u++){
            int av[TM/16][4],bv[TN/16][4];
            #pragma unroll
            for(int i=0;i<TM/16;i++)
                load4(tile+sw(wr+i*16+(lane&15),u*32+(lane>>4)*16),av[i]);
            #pragma unroll
            for(int j=0;j<TN/16;j++)
                load4(tile+BM*64+sw(wc+j*16+(lane&7)+((lane>>4)*8),u*32+((lane&8)*2)),bv[j]);
            #pragma unroll
            for(int i=0;i<TM/16;i++){
                #pragma unroll
                for(int j=0;j<TN/8;j++) dot(av[i],bv[j/2]+2*(j%2),acc[i][j]);
            }
        }
    }
    int r0=row+wr+(lane>>2),c0=col+wc+2*(lane&3);
    float x[TM/8];
    #pragma unroll
    for(int i=0;i<TM/8;i++)x[i]=r0+i*8<m?xs[r0+i*8]:0;
    #pragma unroll
    for(int j=0;j<TN/8;j++){
        int c=c0+j*8;
        float s0=ws[c],s1=ws[c+1];
        #pragma unroll
        for(int i=0;i<TM/8;i++){
            int r=r0+i*8;
            int* v=acc[i/2][j]+2*(i%2);
            if(r<m)*reinterpret_cast<unsigned*>(out+r*n+c)=pack(v[0]*(x[i]*s0),v[1]*(x[i]*s1));
        }
    }
}
