// DEV72 candidate bounds only. One block per candidate; one lane per mask word.
// Exact order: ascending global row, one color class per full tile sweep.
extern "C" __global__ void cbi_paged_graph_color_tile(
    const unsigned long long* rows, unsigned long long* remaining,
    unsigned long long* available, unsigned int offset,
    unsigned int nr, unsigned int words) {
    unsigned int lane=threadIdx.x, candidate=blockIdx.x;
    unsigned int idx=candidate*words+lane;
    unsigned long long rem=lane<words?remaining[idx]:0ULL;
    unsigned long long avail=lane<words?available[idx]:0ULL;
    for(unsigned int j=0;j<nr;++j){
        unsigned int v=offset+j, vw=v>>6;
        unsigned long long bit=1ULL<<(v&63U);
        int selected=__syncthreads_or(lane==vw && (avail&bit)!=0ULL);
        if(selected && lane<words){
            unsigned long long remove=(lane==vw)?bit:0ULL;
            rem &= ~remove;
            avail &= ~(remove|rows[j*words+lane]);
        }
    }
    if(lane<words){remaining[idx]=rem;available[idx]=avail;}
}
