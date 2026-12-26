// One thread per locally owned clause, resident database, global unit OR.
// Experimental CUDA source, not a certified backend until real parity tests.
extern "C" __global__ void cbi_owner_round_rup(const unsigned long long* db,
    int count,int L,const unsigned long long* state,unsigned long long* units,int* conflict){
    for(int i=(int)(blockIdx.x*blockDim.x+threadIdx.x);i<count;i+=(int)(gridDim.x*blockDim.x)){
        const unsigned long long* p=db+(long long)i*2*L;
        const unsigned long long* q=p+L;
        const unsigned long long* T=state;const unsigned long long* F=state+L;
        int free_count=0,word=-1;unsigned long long u0=0;bool live=true;
        for(int j=0;j<L;j++){
            if((p[j]&q[j])||(p[j]&T[j])||(q[j]&F[j])){live=false;break;}
            unsigned long long u=(p[j]|q[j])&~(T[j]|F[j]);
            if(u){free_count+=__popcll(u);word=j;u0=u;}
            if(free_count>1){live=false;break;}
        }
        if(!live)continue;
        if(!free_count)atomicExch(conflict,1);
        else atomicOr(units+word+((p[word]&u0)?0:L),u0);
    }
}
