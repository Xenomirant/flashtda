// Complete finite 64-point clouds, in lexicographic tie order.
// Count both endpoints of every pivot, retaining multiplicity.
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
using Word = unsigned long long;
struct Label {
    Word lo, hi;
    __device__ Label operator^(Label v) const { return {lo^v.lo, hi^v.hi}; }
    __device__ explicit operator bool() const { return lo || hi; }
    __device__ int highest() const { return hi ? 127-__clzll(hi) : 63-__clzll(lo); }
};
using Sort = cub::BlockRadixSort<float,128,16,int>;
struct Work {
    unsigned short rank[4096], edge[2016], birth[128];
    // Reuse the label memory for inclusive adjacency prefixes while
    // classifying edges. One 64-bit row per vertex per 64-edge slab.
    union { Label rho[2016]; Word prior[32][64]; };
    Label pivot[128];
    Word events[32];
    int parent[64], last, births, cut;
};

template<bool Components>
__device__ void histogram64(const float* d, float* out, int* status, Word* mask) {
    __shared__ union { Sort::TempStorage sorting; Work w; } block;
    int t=threadIdx.x;
    d += 4096LL*blockIdx.x;
    out += 4096LL*blockIdx.x;
    status += blockIdx.x;
    mask += 2016LL*blockIdx.x;
    // Map 2016 lexicographically ordered edges into 2048 radix slots.
    float keys[16];
    int ids[16];
    for (int k=0; k<16; ++k) {
        int r=t*16+k;
        int i=int((127.f-sqrtf(16129.f-8.f*min(r,2015)))*.5f);
        int j=i+1+r-i*(127-i)/2;
        ids[k]=64*i+j;
        keys[k]=r<2016 ? d[ids[k]] : __int_as_float(0x7f800000);
    }
    Sort(block.sorting).Sort(keys,ids);
    __syncthreads();
    Work &w=block.w;
    for (int k=0; k<16; ++k) {
        int r=t*16+k;
        if (r>=2016) break;
        int e=ids[k];
        w.edge[r]=e;
        w.rank[e]=w.rank[64*(e%64)+e/64]=r;
    }
    if (t<64) { w.rank[65*t]=2016; w.parent[t]=t; }
    if (t<32) w.events[t]=0;
    if (!t) { w.last=-1; w.cut=2016; }
    w.pivot[t]={};
    for (int r=t;r<4096;r+=128) out[r]=0.f;
    __syncthreads();
    for (int h=t/64;h<32;h+=2) w.prior[h][t%64]=0;
    __syncthreads();
    for (int r=t;r<2016;r+=128) {
        int e=w.edge[r], u=e/64, v=e%64;
        atomicOr(&w.prior[r/64][u],1ULL<<v);
        atomicOr(&w.prior[r/64][v],1ULL<<u);
    }
    __syncthreads();
    if (t<64) {
        Word seen=0;
        for (int h=0;h<32;++h) w.prior[h][t]=(seen|=w.prior[h][t]);
        // Include the edge completing the first cone. All later
        // complexes are cones, with no further births or deaths.
        int last=0;
        for (int j=0;j<64;++j) if (t!=j) last=max(last,int(w.rank[64*t+j]));
        atomicMin(&w.cut,last+1);
    }
    __syncthreads();
    for (int r=t;r<w.cut;r+=128) {
        int e=w.edge[r], u=e/64, v=e%64, h=r/64;
        Word common=h ? w.prior[h-1][u]&w.prior[h-1][v] : 0;
        // Inspect only witnesses entering within this slab.
        for (Word rest=(w.prior[h][u]&w.prior[h][v])&~common;rest;rest&=rest-1) {
            int j=__ffsll(rest)-1;
            if (w.rank[64*u+j]<r && w.rank[64*v+j]<r) common |= 1ULL<<j;
        }
        Word keep=0;
        if (!common) atomicOr(w.events+r/64,1ULL<<(r%64));
        else {
            // Earlier slabs certify paths between witnesses. Omitting
            // within-slab links may retain redundant relations, never
            // remove an independent one. Always substitute the first.
            while (common) {
                Word todo=common & -common;
                common ^= todo;
                keep |= todo;
                while (todo && common && h) {
                    int j=__ffsll(todo)-1;
                    todo &= todo-1;
                    Word next=common & w.prior[h-1][j];
                    common ^= next;
                    if (Components) todo |= next;
                    else break;
                }
                if (!Components) { keep |= common; break; }
            }
            if (keep&(keep-1)) atomicMax(&w.last,r);
        }
        mask[r]=keep;
    }
    __syncthreads();
    for (int r=t;r<2016;r+=128) w.rho[r]={};
    __syncthreads();
    if (!t) {
        int k=0;
        for (int h=0;h<32 && k<=128;++h) {
            for (Word bits=w.events[h];bits;bits&=bits-1) {
                int r=h*64+__ffsll(bits)-1, e=w.edge[r], u=e/64, v=e%64;
                while (w.parent[u]!=u) u=w.parent[u]=w.parent[w.parent[u]];
                while (w.parent[v]!=v) v=w.parent[v]=w.parent[w.parent[v]];
                if (u!=v) w.parent[u]=v;
                else {
                    if (k==128) { ++k; break; }
                    w.birth[k]=e;
                    w.rho[r]=k<64 ? Label{1ULL<<k,0} : Label{0,1ULL<<(k-64)};
                    ++k;
                }
            }
        }
        w.births=k;
        *status=k>128;
    }
    __syncthreads();
    if (w.births>128) {
        // Preserve the masks. The empty output can temporarily hold
        // sorted IDs and the cone cutoff, all exactly representable.
        for (int r=t;r<2016;r+=128) out[r]=float(w.edge[r]);
        if (!t) out[2016]=float(w.cut);
        return;
    }
    if (!w.births) return;
    if (t<32) w.events[t]=0;
    __syncthreads();
    for (int start=0;start<=w.last;start+=128) {
        int r=start+t;
        Word active=r<=w.last ? mask[r] : 0;
        int j=__ffsll(active)-1, e=active ? w.edge[r] : 0;
        int a=active ? w.rank[64*(e/64)+j] : 0;
        int b=active ? w.rank[64*(e%64)+j] : 0;
        Label old={};
        for (;;) {
            Label next=active ? w.rho[a]^w.rho[b] : Label{};
            __syncthreads();
            bool changed=bool(old^next);
            if (changed) w.rho[r]=old=next;
            if (!__syncthreads_or(changed)) break;
        }
    }
    for (int r=t;r<=w.last;r+=128) {
        int e=w.edge[r];
        Word keep=0, rest=mask[r];
        while ((rest&=rest-1)) {
            int j=__ffsll(rest)-1;
            if (w.rho[r]^w.rho[w.rank[64*(e/64)+j]]^w.rho[w.rank[64*(e%64)+j]])
                keep|=1ULL<<j;
        }
        mask[r]=keep;
        if (keep) atomicOr(w.events+r/64,1ULL<<(r%64));
    }
    __syncthreads();
    if (t) return;
    int live=w.births;
    for (int h=0;h<32;++h) {
        for (Word bits=w.events[h];bits;bits&=bits-1) {
            int r=h*64+__ffsll(bits)-1, e=w.edge[r];
            for (Word rest=mask[r];rest;rest&=rest-1) {
                int j=__ffsll(rest)-1;
                Label g=w.rho[r]^w.rho[w.rank[64*(e/64)+j]]^w.rho[w.rank[64*(e%64)+j]];
                while (g) {
                    int k=g.highest();
                    if (w.pivot[k]) g=g^w.pivot[k];
                    else {
                        w.pivot[k]=g;
                        out[w.birth[k]]+=1.f;
                        out[e]+=1.f;
                        if (!--live) return;
                        break;
                    }
                }
            }
        }
    }
    *status=2; // finite complete graph must kill every class
}

// Candidate birth edges have no earlier common neighbour. They are
// triangle-free (consider the last edge of any triangle), so there are
// at most 64^2/4 = 1024 by Mantel's bound, before subtracting the forest.
constexpr int MaxBirths=1024, Width=MaxBirths/64;
constexpr int WorkerWords=(2016+MaxBirths)*Width;
constexpr int MaxWorkers=16;

// Half a warp owns the label. Only the pivot's lane tests its used bit.
__device__ void wide64(float* hist, int* status, Word* mask, Word* rho) {
    __shared__ unsigned short rank[4096], edge[2016], birth[MaxBirths];
    __shared__ int parent[64], live, cut;
    __shared__ Word events[32];
    Word* pivot=rho+2016*Width;
    int t=threadIdx.x;
    if (!t) cut=int(hist[2016]);
    if (t<32) events[t]=0;
    for (int r=t;r<2016;r+=128) {
        int e=int(hist[r]);
        edge[r]=e;
        rank[e]=rank[64*(e%64)+e/64]=r;
    }
    if (t<64) { rank[65*t]=2016; parent[t]=t; }
    __syncthreads();
    for (int i=t;i<4096;i+=128) hist[i]=0.f;
    for (int i=t;i<cut*Width;i+=128) rho[i]=0;
    for (int r=t;r<cut;r+=128)
        if (!mask[r]) atomicOr(events+r/64,1ULL<<(r%64));
    __syncthreads();
    if (!t) {
        int k=0;
        for (int h=0;h<32;++h) {
            for (Word bits=events[h];bits;bits&=bits-1) {
                int r=h*64+__ffsll(bits)-1, e=edge[r], u=e/64, v=e%64;
                while (parent[u]!=u) u=parent[u]=parent[parent[u]];
                while (parent[v]!=v) v=parent[v]=parent[parent[v]];
                if (u!=v) parent[u]=v;
                else {
                    birth[k]=e;
                    rho[r*Width+k/64]=1ULL<<(k%64);
                    ++k;
                }
            }
        }
        live=k;
    }
    __syncthreads();
    if (t<32) events[t]=0;
    __syncthreads();
    int words=(live+63)/64;
    for (int start=0;start<cut*words;start+=128) {
        int r=(start+t)/words, col=(start+t)%words;
        Word active=r<cut ? mask[r] : 0;
        int j=__ffsll(active)-1, e=active ? edge[r] : 0;
        int a=active ? rank[64*(e/64)+j] : 0;
        int b=active ? rank[64*(e%64)+j] : 0;
        Word old=0;
        for (;;) {
            Word next=active ? rho[Width*a+col]^rho[Width*b+col] : 0;
            __syncthreads();
            bool changed=old!=next;
            if (changed) rho[Width*r+col]=old=next;
            if (!__syncthreads_or(changed)) break;
        }
    }
    for (int r=t;r<cut;r+=128) {
        Word rest=mask[r];
        if (rest&(rest-1)) atomicOr(events+r/64,1ULL<<(r%64));
    }
    __syncthreads();
    if (t>=Width) return;
    constexpr unsigned all=(1u<<Width)-1;
    int remaining=live;
    Word used=0;
    for (int h=0;h<32;++h) {
        for (Word bits=events[h];bits;bits&=bits-1) {
            int r=h*64+__ffsll(bits)-1, e=edge[r];
            for (Word rest=mask[r]&(mask[r]-1);rest;rest&=rest-1) {
                int j=__ffsll(rest)-1, a=rank[64*(e/64)+j], b=rank[64*(e%64)+j];
                Word g=rho[Width*r+t]^rho[Width*a+t]^rho[Width*b+t];
                unsigned lanes;
                while ((lanes=__ballot_sync(all,g!=0))) {
                    int lane=31-__clz(lanes);
                    int bit=__shfl_sync(all,63-__clzll(g),lane);
                    int k=64*lane+bit;
                    Word flag=1ULL<<bit;
                    if (__shfl_sync(all,int((used&flag)!=0),lane)) {
                        g^=pivot[Width*k+t];
                    } else {
                        pivot[Width*k+t]=g;
                        if (t==lane) used|=flag;
                        if (!t) { ++hist[birth[k]]; ++hist[e]; }
                        if (!--remaining) {
                            if (!t) *status=0;
                            return;
                        }
                        break;
                    }
                }
            }
        }
    }
    if (!t) *status=2;
}

extern "C" __global__ void retry64(float* out, int* status, Word* mask, int batch) {
    Word* rho=mask+2016LL*batch+WorkerWords*blockIdx.x;
    // Rotate ownership on each tile so corresponding reference and
    // student indices need not queue behind each other.
    unsigned offset=blockIdx.x;
    for (long long tile=0;tile<batch;tile+=gridDim.x) {
        long long b=tile+offset;
        if (++offset==gridDim.x) offset=0;
        if (b>=batch) continue;
        if (!__syncthreads_or(threadIdx.x==0 && status[b]==1)) continue;
        wide64(out+4096LL*b,status+b,mask+2016LL*b,rho);
        __syncthreads();
    }
}

extern "C" __global__ void components64(const float* d, float* out, int* status, Word* mask) {
    histogram64<true>(d,out,status,mask);
}

extern "C" __global__ void direct64(const float* d, float* out, int* status, Word* mask) {
    histogram64<false>(d,out,status,mask);
}

#ifndef FLASHTDA_FATBIN
extern "C" int h1_counts_v2(cudaStream_t stream, const float* d, float* out,
                             int* status, Word* mask, int batch, long long capacity, int components) {
    if (batch<=0) return int(cudaErrorInvalidValue);
    int workers=batch<MaxWorkers ? batch : MaxWorkers;
    if (capacity!=2016LL*batch+WorkerWords*workers) return int(cudaErrorInvalidValue);
    if (components) components64<<<batch,128,0,stream>>>(d,out,status,mask);
    else direct64<<<batch,128,0,stream>>>(d,out,status,mask);
    if (auto err=cudaGetLastError()) return int(err);
    retry64<<<workers,128,0,stream>>>(out,status,mask,batch);
    return int(cudaGetLastError());
}
#endif
