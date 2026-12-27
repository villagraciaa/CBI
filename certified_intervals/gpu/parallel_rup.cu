// DEV only: independent block-per-addition RUP propagation. No host proposals.
// Canonical uint64 mask words, n <= 4096, L <= 64. Every preceding addition
// is separately checked, making parallel verification valid by induction.
extern "C" __global__ void cbi_parallel_rup(const unsigned long long* db,
    int m, int n, int L, int rank, int ranks, int first, int count,
    unsigned char* passed) {
    const int job=first+(int)blockIdx.x;
    if ((int)blockIdx.x>=count) return;
    const int proof_id=rank+job*ranks;
    const int end=m+proof_id;
    const unsigned long long* clause=db+((long long)end)*2*L;
    __shared__ unsigned long long T[64],F[64];
    __shared__ unsigned int winner;
    __shared__ int done,ok;
    for (int j=threadIdx.x;j<L;j+=blockDim.x) { T[j]=clause[L+j]; F[j]=clause[j]; }
    if(threadIdx.x==0){done=0;ok=0;}
    __syncthreads();
    for (int pass=0;pass<=n;pass++) {
        if(threadIdx.x==0)winner=0xffffffffu;
        __syncthreads();
        for(int i=threadIdx.x;i<end;i+=blockDim.x) {
            const unsigned long long* p=db+((long long)i)*2*L;
            const unsigned long long* q=p+L;
            int free_count=0;bool live=true;
            for(int j=0;j<L;j++) {
                if((p[j]&q[j]) || (p[j]&T[j]) || (q[j]&F[j])){live=false;break;}
                free_count+=__popcll((p[j]|q[j])&~(T[j]|F[j]));
                if(free_count>1){live=false;break;}
            }
            if(live)atomicMin(&winner,(unsigned int)i);
        }
        __syncthreads();
        if(threadIdx.x==0){
            if(winner==0xffffffffu)done=1;
            else{
                const unsigned long long* p=db+((long long)winner)*2*L;
                const unsigned long long* q=p+L;bool found=false;
                for(int j=0;j<L;j++){
                    unsigned long long u=(p[j]|q[j])&~(T[j]|F[j]);
                    if(u){if(p[j]&u)T[j]|=u;else F[j]|=u;found=true;break;}
                }
                if(!found){ok=1;done=1;}
            }
        }
        __syncthreads();
        if(done)break;
    }
    if(threadIdx.x==0)passed[job]=(unsigned char)ok;
}
