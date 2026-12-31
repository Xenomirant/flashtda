// Complete 32-point clouds. Each block compiles its forest substitutions
// into rank order, then propagates triangle labels in parallel.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
using Word = unsigned long long;
using Sort = cub::BlockRadixSort<float,128,4,int>;
constexpr int T=4960; // C(32,3). Even counting every triangle gives a safe bound.
constexpr int W=(T+63)/64;
constexpr int MaxWorkers=16, RetryWords=20;
// Each worker holds T labels and at most 64 pivots per word of width.
// A full serial solve can reuse the same allocation after all workers finish.
constexpr int WorkerWords=(T+64*RetryWords)*RetryWords;
constexpr int SpillWords=2*T*W;

template<bool Wide>
struct Work {
    Word local[Wide ? 1 : T], pivots[Wide ? 1 : 64], events[8];
    unsigned short rank[1024], edge[496], offset[496], base[496], birth[Wide ? T : 64];
    unsigned common[496];
    bool cyclic[496];
    int cut, last;
};

__device__ int tri(int a,int b,int c) {
    int i=min(a,min(b,c)), k=max(a,max(b,c)), j=a+b+c-i-k;
    return i+j*(j-1)/2+k*(k-1)*(k-2)/6;
}

// A forest edge i->j substitutes three earlier triangles for uvj.
// A root has its high bit set and carries its local coordinate plus one,
// or zero for the first component (matched with uv).
__device__ Word assign(int u,int v,int i,int j) {
    return Word(tri(u,v,j)) | Word(tri(u,v,i))<<16
           | Word(tri(u,i,j))<<32 | Word(tri(v,i,j))<<48;
}

// Consecutive lanes hold consecutive words. A warp covers up to 78
// words in three stripes. Each pivot word is written and later read
// by the same lane. The used bit is broadcast by the pivot's owner.
template<int Stripes>
__device__ int reduce_wide(Word* used, Word* rho, Word* piv, int words, int a,int b,int c,int d) {
    constexpr unsigned all=0xffffffffu;
    int t=threadIdx.x;
    Word g[Stripes];
    #pragma unroll
    for (int s=0;s<Stripes;++s) {
        int p=t+32*s;
        g[s]=p<words ? rho[a+p]^rho[b+p]^rho[c+p]^rho[d+p] : 0;
    }
    for (int s=Stripes-1;s>=0;--s) {
        unsigned lanes;
        while ((lanes=__ballot_sync(all,g[s]!=0))) {
            int lane=31-__clz(lanes);
            int bit=__shfl_sync(all,63-__clzll(g[s]),lane);
            int k=64*(32*s+lane)+bit;
            Word flag=1ULL<<bit;
            bool known=__shfl_sync(all,int((used[s]&flag)!=0),lane);
            #pragma unroll
            for (int q=0;q<Stripes;++q) {
                int p=t+32*q;
                if (p<words) {
                    if (known) g[q]^=piv[k*words+p];
                    else piv[k*words+p]=g[q];
                }
            }
            if (!known) {
                if (t==lane) used[s]|=flag;
                return k;
            }
        }
    }
    return -1;
}

template<bool Wide, int Limit=W>
__device__ void solve(const float* d, float* out, int* status, Word* program, Word* extra) {
    __shared__ union { Sort::TempStorage sorting; Work<Wide> w; } block;
    int t=threadIdx.x;
    float keys[4];
    int ids[4];
    for (int k=0;k<4;++k) {
        int r=4*t+k;
        int i=int((63.f-sqrtf(3969.f-8.f*min(r,495)))*.5f);
        int j=i+1+r-i*(63-i)/2;
        ids[k]=32*i+j;
        keys[k]=r<496 ? d[ids[k]] : __int_as_float(0x7f800000);
    }
    Sort(block.sorting).Sort(keys,ids);
    __syncthreads();
    auto &w=block.w;
    for (int k=0;k<4;++k) {
        int r=4*t+k, e=ids[k];
        if (r>=496) break;
        w.edge[r]=e;
        w.rank[e]=w.rank[32*(e%32)+e/32]=r;
    }
    if (t<32) w.rank[33*t]=496;
    if (t<8) w.events[t]=0;
    if (!t) { w.last=-1; w.cut=496; }
    for (int i=t;i<1024;i+=128) out[i]=0;
    __syncthreads();
    // Stop after the first vertex has become a cone over the whole cloud.
    if (t<32) {
        int last=0;
        for (int j=0;j<32;++j) if (j!=t) last=max(last,int(w.rank[32*t+j]));
        atomicMin(&w.cut,last+1);
    }
    __syncthreads();
    // Consecutive ranks of a thread share one prefix sum.
    int total=0;
    for (int r=4*t;r<min(w.cut,4*t+4);++r) {
        int e=w.edge[r], u=e/32, v=e%32;
        unsigned common=0;
        for (int j=0;j<32;++j)
            if (max(w.rank[32*u+j],w.rank[32*v+j])<r) common|=1u<<j;
        w.common[r]=common;
        total+=__popc(common);
    }
    using Scan = cub::BlockScan<int,128>;
    __shared__ typename Scan::TempStorage scan;
    int pos;
    Scan(scan).ExclusiveSum(total,pos);
    for (int r=4*t;r<min(w.cut,4*t+4);++r) {
        w.offset[r]=pos;
        pos+=__popc(w.common[r]);
    }
    __syncthreads();
    int critical=0;
    for (int r=4*t;r<min(w.cut,4*t+4);++r) {
        int e=w.edge[r], u=e/32, v=e%32, dst=w.offset[r];
        unsigned common=w.common[r];
        w.cyclic[r]=false;
        w.base[r]=critical;
        if (!common) continue;
        // A star supplies all substitutions. Its remaining tetrahedra
        // follow from the star and earlier relations (torch/h2.py).
        int apex=-1;
        for (unsigned s=common;s;s&=s-1) {
            int a=__ffs(s)-1;
            apex=a;
            for (unsigned rest=common^(1u<<a);rest;rest&=rest-1)
                if (w.rank[32*a+__ffs(rest)-1]>=r) { apex=-1; break; }
            if (apex>=0) break;
        }
        if (apex>=0) {
            program[dst++]=(1ULL<<63)|tri(u,v,apex);
            for (unsigned s=common^(1u<<apex);s;s&=s-1)
                program[dst++]=assign(u,v,apex,__ffs(s)-1);
            continue;
        }
        unsigned remaining=common;
        int roots=0;
        bool cyclic=false;
        while (remaining) {
            int root=__ffs(remaining)-1;
            program[dst++]=(1ULL<<63)|tri(u,v,root)|(Word(roots++)<<16);
            unsigned todo=1u<<root;
            remaining^=todo;
            while (todo) {
                int i=__ffs(todo)-1;
                todo&=todo-1;
                for (unsigned s=remaining|todo;s;s&=s-1) {
                    int j=__ffs(s)-1;
                    if (w.rank[32*i+j]>=r) continue;
                    if (remaining&(1u<<j)) {
                        program[dst++]=assign(u,v,i,j);
                        remaining^=1u<<j;
                        todo|=1u<<j;
                    } else cyclic=true;
                }
            }
        }
        critical+=roots-1;
        if (cyclic) {
            w.cyclic[r]=true;
            atomicMax(&w.last,r);
        }
    }
    int before, count;
    Scan(scan).ExclusiveSum(critical,before,count);
    for (int r=4*t;r<min(w.cut,4*t+4);++r) w.base[r]+=before;
    __syncthreads();
    if (w.last<0 || !count) { if (!t) *status=0; return; }
    if (!Wide && count>64) { if (!t) *status=1; return; }
    int words=Wide ? (count+63)/64 : 1;
    // Leave oversized inputs flagged. The spill kernel rebuilds the
    // program from the original distances after this launch completes.
    if (Wide && words>Limit) { if (!t) *status=1; return; }
    Word* rho=Wide ? extra : w.local;
    Word* piv=Wide ? extra+T*Limit : w.pivots;
    for (int i=t;i<T*words;i+=128) rho[i]=0;
    if (!Wide && t<count) piv[t]=0;
    __syncthreads();
    // Materialize each unit label once. No substitution reads a later
    // rank, so this is safe even for roots beyond the current tile.
    for (int r=t;r<=w.last;r+=128) {
        int start=w.offset[r], end=start+__popc(w.common[r]);
        for (int i=start;i<end;++i) {
            Word op=program[i];
            if (op>>63) {
                int index=(op>>16)&65535;
                if (index) {
                    int k=w.base[r]+index-1;
                    w.birth[k]=w.edge[r];
                    rho[(op&65535)*words+k/64]=1ULL<<(k%64);
                }
            }
        }
    }
    __syncthreads();
    int length=w.offset[w.last]+__popc(w.common[w.last]);
    // Within a rank-ordered tile, read the previous labels before
    // committing the next ones. The dependency graph is acyclic.
    for (int start=0;start<length*words;start+=128) {
        int index=start+t, col=index%words;
        Word op=index<length*words ? program[index/words] : 1ULL<<63;
        bool active=!(op>>63);
        int dst=(op&65535)*words+col;
        int a=((op>>16)&65535)*words+col, b=((op>>32)&65535)*words+col, c=(op>>48)*words+col;
        Word old=0;
        for (;;) {
            Word next=active ? rho[a]^rho[b]^rho[c] : 0;
            __syncthreads();
            bool changed=old!=next;
            if (changed) rho[dst]=old=next;
            if (!__syncthreads_or(changed)) break;
        }
    }
    // The program is dead. Reuse its slots for the nonzero relations.
    // In particular, one nonzero boundary in a dense lune must not
    // force the serial reducer to visit every tetrahedron of that edge.
    for (int r=t;r<=w.last;r+=128) {
        if (!w.cyclic[r]) continue;
        int e=w.edge[r],u=e/32,v=e%32, pos=w.offset[r];
        for (unsigned s=w.common[r];s;s&=s-1) {
            int i=__ffs(s)-1;
            unsigned keep=0;
            for (unsigned rest=s&(s-1);rest;rest&=rest-1) {
                int j=__ffs(rest)-1;
                if (w.rank[32*i+j]>=r) continue;
                int a=tri(u,v,i)*words, b=tri(u,v,j)*words;
                int c=tri(u,i,j)*words, d0=tri(v,i,j)*words;
                for (int p=0;p<words;++p) {
                    if (rho[a+p]^rho[b+p]^rho[c+p]^rho[d0+p]) {
                        keep|=1u<<j;
                        break;
                    }
                }
            }
            if (keep) program[pos++]=(Word(i)<<32)|keep;
        }
        if (pos>w.offset[r]) {
            w.base[r]=pos;
            atomicOr(w.events+r/64,1ULL<<(r%64));
        }
    }
    __syncthreads();
    if (t>=(Wide ? 32 : 1)) return;
    Word used[3]={};
    for (int h=0;h<8;++h) {
        for (Word bits=w.events[h];bits;bits&=bits-1) {
            int r=h*64+__ffsll(bits)-1, e=w.edge[r], u=e/32, v=e%32;
            for (int idx=w.offset[r];idx<w.base[r];++idx) {
                Word item=program[idx];
                int i=item>>32;
                for (unsigned rest=unsigned(item);rest;rest&=rest-1) {
                    int j=__ffs(rest)-1;
                    int a=tri(u,v,i)*words, b=tri(u,v,j)*words;
                    int c=tri(u,i,j)*words, d0=tri(v,i,j)*words;
                    if (Wide) {
                        int k=words<=32 ? reduce_wide<1>(used,rho,piv,words,a,b,c,d0)
                                        : reduce_wide<3>(used,rho,piv,words,a,b,c,d0);
                        if (!t && k>=0 && w.birth[k]!=e) { ++out[w.birth[k]]; ++out[e]; }
                    } else {
                        Word g=rho[a]^rho[b]^rho[c]^rho[d0];
                        while (g) {
                            int k=63-__clzll(g);
                            if (piv[k]) g^=piv[k];
                            else {
                                piv[k]=g;
                                if (w.birth[k]!=e) { ++out[w.birth[k]]; ++out[e]; }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    if (!t) *status=0;
}

extern "C" __global__ void histogram32(const float* d, float* out, int* status, Word* scratch) {
    int b=blockIdx.x;
    solve<false>(d+1024LL*b,out+1024LL*b,status+b,scratch+1LL*T*b,nullptr);
}

extern "C" __global__ void retry32(const float* d,float* out,int* status,Word* scratch,int batch) {
    Word* extra=scratch+1LL*T*batch+WorkerWords*blockIdx.x;
    // Rotate ownership on each tile so corresponding reference and
    // student indices need not queue behind each other.
    unsigned offset=blockIdx.x;
    for (long long tile=0;tile<batch;tile+=gridDim.x) {
        long long b=tile+offset;
        if (++offset==gridDim.x) offset=0;
        if (b>=batch) continue;
        if (!__syncthreads_or(threadIdx.x==0 && status[b]==1)) continue;
        solve<true,RetryWords>(d+1024LL*b,out+1024LL*b,status+b,scratch+1LL*T*b,extra);
        __syncthreads();
    }
}

extern "C" __global__ void spill32(const float* d,float* out,int* status,Word* scratch,int batch) {
    for (int b=0;b<batch;++b) {
        if (!__syncthreads_or(threadIdx.x==0 && status[b]==1)) continue;
        solve<true>(d+1024LL*b,out+1024LL*b,status+b,scratch+1LL*T*b,scratch+1LL*T*batch);
        __syncthreads();
    }
}

#ifndef FLASHTDA_FATBIN
extern "C" int h2_counts_v3(cudaStream_t stream, const float* d, float* out, int* status,
                            Word* scratch, int batch, long long capacity) {
    if (batch<=0) return int(cudaErrorInvalidValue);
    int workers=batch<MaxWorkers ? batch : MaxWorkers;
    int extra=WorkerWords*workers;
    if (capacity!=1LL*T*batch+(extra<SpillWords ? SpillWords : extra))
        return int(cudaErrorInvalidValue);
    histogram32<<<batch,128,0,stream>>>(d,out,status,scratch);
    if (auto err=cudaGetLastError()) return int(err);
    retry32<<<workers,128,0,stream>>>(d,out,status,scratch,batch);
    if (auto err=cudaGetLastError()) return int(err);
    spill32<<<1,128,0,stream>>>(d,out,status,scratch,batch);
    return int(cudaGetLastError());
}
#endif
