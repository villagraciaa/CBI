// DEV: batch of independent partial assignments for the SAME resident CNF.
// Each block covers a clause tile of one assignment, exact uint64 masks.
extern "C" __global__ void cbi_sat_scan_batch(
    const unsigned long long* masks,const unsigned long long* tf,
    unsigned int m,unsigned int words,unsigned int tiles,int* out) {
    unsigned int task=blockIdx.x/tiles;
    unsigned int i=(blockIdx.x%tiles)*blockDim.x+threadIdx.x;
    if(i>=m) return;
    const unsigned long long* t=tf+(unsigned long long)task*2*words;
    const unsigned long long* f=t+words;
    const unsigned long long* p=masks+(unsigned long long)i*2*words;
    const unsigned long long* q=p+words;
    unsigned int count=0;
    for(unsigned int j=0;j<words;++j){
        if((p[j]&q[j])||(p[j]&t[j])||(q[j]&f[j])) return;
        count+=__popcll((p[j]|q[j])&~(t[j]|f[j]));
    }
    int* r=out+3ULL*task;
    if(count==0) atomicMin(r,(int)i);
    else {
        if(count==1) atomicMin(r+1,(int)i);
        atomicMin(r+2,(int)i);
    }
}
