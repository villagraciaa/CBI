// Stage 71R-A, explicit DEV ABI; exact uint64 arithmetic, no implicit fallback.
// Inputs are validated by Python wrapper: canonical CSR, disjoint truth masks.
#include <cstdint>
#include <cstddef>
#include <limits>
#include <algorithm>
extern "C" int cbi_graph_dev_abi() noexcept { return 1; }
using U=std::uint64_t; using I=std::int64_t;
static constexpr U INF=std::numeric_limits<U>::max();
template<class T> static int bfs(U n,const T* ptr,const T* dst,U s,U* d,I* p,U* queue) noexcept {
    std::fill_n(d,n,INF);std::fill_n(p,n,I(-1));U head=0,tail=1;queue[0]=s;d[s]=0;
    while(head<tail){U u=queue[head++];for(U k=ptr[u];k<ptr[u+1];++k){U v=dst[k];if(d[v]==INF){d[v]=d[u]+1;p[v]=I(u);queue[tail++]=v;}}}return 0;
}
template<class T> static int dijkstra(U n,const T* ptr,const T* dst,const I* wt,U s,U* d,I* p,U* heap,I* pos) noexcept {
    std::fill_n(d,n,INF);std::fill_n(p,n,I(-1));std::fill_n(pos,n,I(-1));
    U size=1;d[s]=0;heap[0]=s;pos[s]=0;
    auto less=[&](U a,U b){return d[a]<d[b]||(d[a]==d[b]&&a<b);};
    auto swap=[&](U a,U b){std::swap(heap[a],heap[b]);pos[heap[a]]=I(a);pos[heap[b]]=I(b);};
    auto up=[&](U i){while(i){U j=(i-1)/2;if(!less(heap[i],heap[j]))break;swap(i,j);i=j;}};
    while(size){U u=heap[0],last=heap[--size];pos[u]=-2;
        if(size){heap[0]=last;pos[last]=0;U i=0;while(i<size/2){U j=2*i+1;if(j+1<size&&less(heap[j+1],heap[j]))++j;if(!less(heap[j],heap[i]))break;swap(i,j);i=j;}}
        for(U k=ptr[u];k<ptr[u+1];++k){if(wt[k]<0)return 2;U v=dst[k],w=U(wt[k]);
            // INF is reserved for unreachable. Refuse even an overflowing non-improving edge.
            if(w>=INF-d[u])return 1;
            U a=d[u]+w;if(a<d[v]){if(pos[v]==-2)return 3;d[v]=a;p[v]=I(u);if(pos[v]==-1){pos[v]=I(size);heap[size++]=v;}up(U(pos[v]));}
        }
    }return 0;
}
#define WRAP(T,S) \
extern "C" int cbi_bfs##S(U n,const T* ptr,const T* dst,U s,U* d,I* p,U* queue) noexcept{return bfs(n,ptr,dst,s,d,p,queue);} \
extern "C" int cbi_dijkstra##S(U n,const T* ptr,const T* dst,const I* wt,U s,U* d,I* p,U* heap,I* pos) noexcept{return dijkstra(n,ptr,dst,wt,s,d,p,heap,pos);}
WRAP(std::uint32_t,32)
WRAP(std::uint64_t,64)
// Clause masks in row-major [clause,positive/negative,word]; least-significant word first.
// Returns first conflict, first unit and first branching literal, same scan order as reference.
// Visit cap enforced by caller-supplied allowance. 0=complete/early conflict, 1=budget.
extern "C" int cbi_cnf_scan(U m,U words,const U* masks,const U* t,const U* f,U allowance,I* result) noexcept {
    I conflict=-1,unit=-1,lit=0,branch=0;U visits=0;
    for(U i=0;i<m;++i){if(visits==allowance){result[4]=I(visits);return 1;}++visits;
        const U* p=masks+(2*i)*words;const U* q=p+words;bool skip=false;
        for(U j=0;j<words;++j)if((p[j]&q[j])||(p[j]&t[j])||(q[j]&f[j])){skip=true;break;}
        if(skip)continue;
        U count=0;I first=0,sign=0;
        for(U j=0;j<words;++j){U a=(p[j]|q[j])&~(t[j]|f[j]);if(!a)continue;
            if(!first){unsigned k=0;U b=a;while(!(b&1)){++k;b>>=1;}first=I(64*j+k+1);sign=(p[j]&(U(1)<<k))?first:-first;}
            if(count|| (a&(a-1)))count=2;else count=1;
            if(count==2)break;
        }
        if(!count){conflict=I(i);break;}if(!branch)branch=first;if(unit<0&&count==1){unit=I(i);lit=sign;}
    }
    result[0]=conflict;result[1]=unit;result[2]=lit;result[3]=branch;result[4]=I(visits);return 0;
}
