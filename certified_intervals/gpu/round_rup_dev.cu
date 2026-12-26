// DEV101: one block per proof addition; simultaneous unit closure rounds.
// All previous additions are checked independently. No CPU propagation in
// this explicit experimental path. Never use its output as certified alone.
extern "C" __global__ void cbi_round_rup(const unsigned long long* db,
    int m,int n,int L,int rank,int size,int first,int count,unsigned char* passed,int* rounds){
    if((int)blockIdx.x>=count)return;
    int slot=first+(int)blockIdx.x,job=rank+slot*size,end=m+job;
    const unsigned long long* clause=db+(long long)end*2*L;
    __shared__ unsigned long long T[64],F[64],UT[64],UF[64];
    __shared__ int conflict,changed,done,ok,steps;
    for(int j=threadIdx.x;j<L;j+=blockDim.x){T[j]=clause[L+j];F[j]=clause[j];}
    if(threadIdx.x==0){done=0;ok=0;steps=0;}
    __syncthreads();
    for(int pass=0;pass<=n;pass++){
        for(int j=threadIdx.x;j<L;j+=blockDim.x){UT[j]=0;UF[j]=0;}
        if(threadIdx.x==0){conflict=0;changed=0;steps=pass+1;}
        __syncthreads();
        for(int i=threadIdx.x;i<end;i+=blockDim.x){
            const unsigned long long* p=db+(long long)i*2*L;
            const unsigned long long* q=p+L;
            int free_count=0,word=-1;unsigned long long unit=0;bool live=true;
            for(int j=0;j<L;j++){
                if((p[j]&q[j])||(p[j]&T[j])||(q[j]&F[j])){live=false;break;}
                unsigned long long u=(p[j]|q[j])&~(T[j]|F[j]);
                if(u){free_count+=__popcll(u);word=j;unit=u;}
                if(free_count>1){live=false;break;}
            }
            if(!live)continue;
            if(free_count==0)atomicExch(&conflict,1);
            else if(p[word]&unit)atomicOr(&UT[word],unit);
            else atomicOr(&UF[word],unit);
        }
        __syncthreads();
        for(int j=threadIdx.x;j<L;j+=blockDim.x){
            if((UT[j]&UF[j])||(UT[j]&F[j])||(UF[j]&T[j]))atomicExch(&conflict,1);
            if(UT[j]||UF[j])atomicExch(&changed,1);
            T[j]|=UT[j];F[j]|=UF[j];
        }
        __syncthreads();
        if(threadIdx.x==0){if(conflict){ok=1;done=1;}else if(!changed)done=1;}
        __syncthreads();
        if(done)break;
    }
    if(threadIdx.x==0){passed[slot]=(unsigned char)ok;rounds[slot]=steps;}
}
