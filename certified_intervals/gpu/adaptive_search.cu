// DEV: exact greedy proper coloring of independent candidate bitsets (one block per candidate). 64 threads,
// one word/thread, <=4096 vertices; leader chooses smallest available vertex.
extern "C" __global__ void cbi_search_color_batch(const unsigned long long *adj,
 const unsigned long long *P, int words, int *out) {
 __shared__ unsigned long long todo[64], avail[64];
 __shared__ int v, count;
 int j=threadIdx.x;
 P += (unsigned long long)blockIdx.x*words;
 out += blockIdx.x;
 todo[j]=j<words?P[j]:0ULL;
 if(j==0)count=0;
 __syncthreads();
 while(true){
   if(j==0){v=-1;for(int w=0;w<words;++w)if(todo[w]){v=64*w+__ffsll((long long)todo[w])-1;break;}if(v>=0)++count;}
   __syncthreads();if(v<0)break;
   avail[j]=todo[j];__syncthreads();
   while(true){
     if(j==0){v=-1;for(int w=0;w<words;++w)if(avail[w]){v=64*w+__ffsll((long long)avail[w])-1;break;}}
     __syncthreads();if(v<0)break;
     unsigned long long bit=(j==v/64)?(1ULL<<(v%64)):0ULL;
     todo[j]&=~bit;
     if(j<words)avail[j]&=~(bit|adj[(unsigned long long)v*words+j]);
     __syncthreads();
   }
   __syncthreads();
 }
 if(j==0)*out=count;
}
