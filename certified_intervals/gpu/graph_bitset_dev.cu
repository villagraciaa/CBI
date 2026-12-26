// Stage71RB development CUDA kernels, independent CPU verification required.
// No floating-point decisions. Host validates all dimensions and inputs.
extern "C" __global__ void cbi_bfs_frontier(
    const unsigned int* ptr, const unsigned int* dst,
    const unsigned int* frontier, unsigned int size, int level,
    int* dist, int* parent, unsigned int* next, unsigned int* count) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size) return;
    unsigned int u=frontier[i];
    for(unsigned int e=ptr[u];e<ptr[u+1];++e) {
        unsigned int v=dst[e];
        if(atomicCAS(dist+v,-1,level)==-1) {
            parent[v]=(int)u;
            unsigned int k=atomicAdd(count,1U);
            next[k]=v;
        }
    }
}
extern "C" __global__ void cbi_cnf_scan_gpu(
    const unsigned long long* masks,const unsigned long long* t,
    const unsigned long long* f,unsigned int m,unsigned int words,int* out) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m) return;
    const unsigned long long* p=masks+(unsigned long long)i*2*words;
    const unsigned long long* q=p+words;
    unsigned int count=0;
    for(unsigned int j=0;j<words;++j) {
        if((p[j]&q[j])||(p[j]&t[j])||(q[j]&f[j])) return;
        count+=__popcll((p[j]|q[j])&~(t[j]|f[j]));
    }
    if(count==0) atomicMin(out,(int)i);
    else {
        if(count==1) atomicMin(out+1,(int)i);
        atomicMin(out+2,(int)i);
    }
}
extern "C" __global__ void cbi_subset_shift_gpu(
    const unsigned long long* old,unsigned long long* next,int* pred,
    unsigned int words,unsigned int target,unsigned int weight,int item) {
    unsigned int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=words) return;
    unsigned int q=weight/64,r=weight%64;
    unsigned long long shift=0;
    if(j>=q) {
        shift=old[j-q]<<r;
        if(r&&j>q) shift|=old[j-q-1]>>(64-r);
    }
    unsigned long long value=old[j]|shift;
    if(j==words-1 && target%64!=63) value&=(1ULL<<((target%64)+1))-1;
    next[j]=value;
    unsigned long long fresh=value&~old[j];
    while(fresh) {
        unsigned int bit=(unsigned int)(__ffsll((long long)fresh)-1);
        pred[j*64+bit]=item;
        fresh&=fresh-1;
    }
}
extern "C" __global__ void cbi_intersection_count_gpu(
    const unsigned long long* a,const unsigned long long* b,
    unsigned int rows,unsigned int words,unsigned int* counts) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows) return;
    unsigned int count=0;
    unsigned long long off=(unsigned long long)i*words;
    for(unsigned int j=0;j<words;++j) count+=__popcll(a[off+j]&b[off+j]);
    counts[i]=count;
}
