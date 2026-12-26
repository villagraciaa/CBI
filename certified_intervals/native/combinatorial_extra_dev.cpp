// Stage71R-A continuation. Caller-owned validated CSR, exact integer kernels.
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <limits>
#include <vector>
#include <new>
using U=std::uint64_t;
using I=std::int64_t;
constexpr U NIL=std::numeric_limits<U>::max();
extern "C" int cbi_combinatorial_extra_abi(){return 1;}
static unsigned lowbit(U x){return static_cast<unsigned>(__builtin_ctzll(x));}
static U root(U* p,U a){while(p[a]!=a){p[a]=p[p[a]];a=p[a];}return a;}
template<class K> static int components(U n,const K* ptr,const K* dst,U* p,U* sz,U* labels){
    for(U i=0;i<n;++i){p[i]=i;sz[i]=1;labels[i]=NIL;}
    for(U i=0;i<n;++i)for(U k=ptr[i];k<ptr[i+1];++k){
        U a=root(p,i),b=root(p,dst[k]);if(a==b)continue;
        if(sz[a]<sz[b])std::swap(a,b);
        p[b]=a;sz[a]+=sz[b];
    }
    // Reuse size array for root IDs; output IDs ordered by first vertex.
    for(U i=0;i<n;++i)sz[i]=NIL;
    U count=0;for(U i=0;i<n;++i){U a=root(p,i);if(sz[a]==NIL)sz[a]=count++;labels[i]=sz[a];}
    return 0;
}
extern "C" int cbi_components32(U n,const uint32_t* p,const uint32_t* d,U* parent,U* sz,U* label){return components(n,p,d,parent,sz,label);}
extern "C" int cbi_components64(U n,const U* p,const U* d,U* parent,U* sz,U* label){return components(n,p,d,parent,sz,label);}
// Same deterministic smallest-vertex greedy independent color classes as _color.
extern "C" int cbi_clique_color(U n,U words,const U* adj,U* todo,U* available,U* out){
    U colors=0;
    while(true){
        U j=0;while(j<words && !todo[j])++j;if(j==words)break;
        ++colors;std::copy(todo,todo+words,available);
        for(U k=j;k<words;++k)while(available[k]){
            unsigned b=lowbit(available[k]);U v=64*k+b;if(v>=n)return 2;
            U mask=U(1)<<b;todo[k]&=~mask;available[k]&=~mask;
            const U* row=adj+v*words;
            for(U q=k;q<words;++q)available[q]&=~row[q];
        }
    }
    *out=colors;return 0;
}
// Descending destinations prevent reuse of one item. Only previously unseen
// reachable bits receive a predecessor. Each nonzero target has at most one.
extern "C" int cbi_subset_first_reach(U n,U target,const U* weights,U* bits,uint32_t* pred){
    U words=target/64+1;std::fill(bits,bits+words,0);bits[0]=1;
    std::fill(pred,pred+target+1,std::numeric_limits<uint32_t>::max());
    const unsigned rem=static_cast<unsigned>(target%64);
    const U top=rem==63?NIL:((U(1)<<(rem+1))-1);
    if(target==0)return 0;
    for(U i=0;i<n;++i){
        U w=weights[i];if(!w||w>target)continue;
        U a=w/64;unsigned b=static_cast<unsigned>(w%64);
        for(U j=words;j-->a;){
            U shifted=bits[j-a]<<b;
            if(b && j>a)shifted|=bits[j-a-1]>>(64-b);
            if(j==words-1)shifted&=top;
            U fresh=shifted&~bits[j];bits[j]|=shifted;
            while(fresh){unsigned k=lowbit(fresh);pred[64*j+k]=static_cast<uint32_t>(i);fresh&=fresh-1;}
        }
        if((bits[target/64]>>(target%64))&1)return 0;
    }
    return 1;
}
// Iterative Dinic with distinct paired residual arcs; per-edge capacities and
// flows fit uint64. No total-flow accumulation here; Python sums exactly.
// 0 complete, 1 scan/augmentation cap, 2 invalid, 3 allocation failure.
template<class K> static int flow(U n,U m,const K* ptr,const K* dst,const I* cap,U s,U t,U limit,U* flows,U* side,U* work_out){
    if(s>=n||t>=n||s==t||m>NIL/2)return 2;
    for(U i=0;i<m;++i)if(cap[i]<0)return 2;
    try{
        std::vector<U> head(n,NIL),next(2*m),to(2*m),res(2*m),queue(n),cur(n),path(n);
        std::vector<I> level(n,-1);
        for(U u=0;u<n;++u)for(U k=ptr[u];k<ptr[u+1];++k){U v=dst[k],e=2*k;to[e]=v;to[e+1]=u;res[e]=static_cast<U>(cap[k]);res[e+1]=0;next[e]=head[u];head[u]=e;next[e+1]=head[v];head[v]=e+1;}
        U work=0;
        auto finish=[&](int status){for(U i=0;i<m;++i)flows[i]=res[2*i+1];for(U i=0;i<n;++i)side[i]=(status==0 && level[i]>=0)?1:0;*work_out=work;return status;};
        auto tick=[&](){if(work==limit)return false;++work;return true;};
        while(true){
            std::fill(level.begin(),level.end(),-1);level[s]=0;U front=0,back=0;queue[back++]=s;
            while(front<back){U u=queue[front++];for(U e=head[u];e!=NIL;e=next[e]){if(!tick())return finish(1);U v=to[e];if(res[e]&&level[v]<0){level[v]=level[u]+1;queue[back++]=v;}}}
            if(level[t]<0)return finish(0);
            std::copy(head.begin(),head.end(),cur.begin());U depth=0,u=s;
            while(true){
                if(u==t){
                    if(depth>limit-work)return finish(1);
                    U amount=NIL;for(U j=0;j<depth;++j)amount=std::min(amount,res[path[j]]);
                    for(U j=0;j<depth;++j){U e=path[j];res[e]-=amount;res[e^1]+=amount;}
                    work+=depth;depth=0;u=s;continue;
                }
                if(cur[u]==NIL){level[u]=-1;if(!depth)break;U e=path[--depth];u=to[e^1];cur[u]=next[e];continue;}
                if(!tick())return finish(1);
                U e=cur[u],v=to[e];if(res[e]&&level[v]==level[u]+1){path[depth++]=e;u=v;}else cur[u]=next[e];
            }
        }
    }catch(const std::bad_alloc&){return 3;}catch(...){return 2;}
}
extern "C" int cbi_flow32(U n,U m,const uint32_t* p,const uint32_t* d,const I* cap,U s,U t,U limit,U* f,U* side,U* work){return flow(n,m,p,d,cap,s,t,limit,f,side,work);}
extern "C" int cbi_flow64(U n,U m,const U* p,const U* d,const I* cap,U s,U t,U limit,U* f,U* side,U* work){return flow(n,m,p,d,cap,s,t,limit,f,side,work);}
