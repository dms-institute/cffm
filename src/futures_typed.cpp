// Working definition of RCD (David, 2026-12-25; form as in the physics chat's agency.py):
// RCD(v) = sum_L (new patterns first reached after L merges v takes part in)/L! / direct relations of v. Entities with the same relations are one. No relations: 0.
// Patterns are compared by colour-refinement hash, not exact isomorphism.
#include <bits/stdc++.h>
using namespace std; typedef unsigned __int128 B; typedef uint64_t u;
struct G{vector<B>a;vector<int>k;};
static inline u mx(u x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
template<class F>static inline void each(B b,F f){u l=(u)b,h=(u)(b>>64);while(l){f(__builtin_ctzll(l));l&=l-1;}while(h){f(64+__builtin_ctzll(h));h&=h-1;}}
static void del(G&g,int x){int l=g.a.size()-1;B bx=(B)1<<x,bl=(B)1<<l;each(g.a[x],[&](int y){g.a[y]&=~bx;});if(x!=l){each(g.a[l],[&](int y){g.a[y]&=~bl;g.a[y]|=bx;});g.a[x]=g.a[l];g.k[x]=g.k[l];}g.a.pop_back();g.k.pop_back();}
static void red(G&g,int&v){bool c=true;while(c){c=false;int n=g.a.size();vector<tuple<B,int,int>>s(n);for(int i=0;i<n;i++)s[i]={g.a[i],g.k[i],i};sort(s.begin(),s.end());for(int i=1;i<n;i++)if(get<0>(s[i])==get<0>(s[i-1])&&get<1>(s[i])==get<1>(s[i-1])){int x=get<2>(s[i])==v?get<2>(s[i-1]):get<2>(s[i]);int l=n-1;del(g,x);if(v==l)v=x;c=true;break;}}}
static u hs(const G&g,int v){int n=g.a.size();u c[128],d[128];for(int i=0;i<n;i++)c[i]=mx(g.k[i]*2+(i==v)+99);for(int r=0;r<7;r++){for(int i=0;i<n;i++)d[i]=mx(c[i]+0x9e3779b97f4a7c15ULL);for(int i=0;i<n;i++){u s=0;each(g.a[i],[&](int y){s+=d[y];});c[i]=mx(d[i]*3+mx(s+11));}}u h=n;for(int i=0;i<n;i++)h+=mx(c[i]^0x1234567ULL);return mx(h);}
struct R{double r;vector<long>c;int d;};
static R rcd(G g,int v,int D){red(g,v);int d=0;each(g.a[v],[&](int){d++;});R o{0,{},d};if(!d)return o;vector<pair<G,int>>F{{g,v}};vector<u>seen{hs(g,v)};double f=1,s=0;
 for(int L=1;L<=D;L++){vector<pair<u,pair<int,int>>>N;f*=L;auto mk=[&](const G&p,int pv,int k){int y=k/4;if(y>=pv)y++;int go=k%4;G h=p;int m=h.a.size();B ad=h.a[pv]|h.a[y];h.a.push_back(ad);h.k.push_back(p.k[pv]);each(ad,[&](int z){h.a[z]|=(B)1<<m;});int a=max(pv,y),b=min(pv,y),mm=m;if(go>>(a==y)&1){int l=h.a.size()-1;del(h,a);if(mm==l)mm=a;}if(go>>(b==y)&1){int l=h.a.size()-1;del(h,b);if(mm==l)mm=b;}red(h,mm);return make_pair(h,mm);};
  for(int i=0;i<(int)F.size();i++){int M=4*(F[i].first.a.size()-1);for(int k=0;k<M;k++){int yy=k/4;if(yy>=F[i].second)yy++;if(F[i].first.k[yy]!=F[i].first.k[F[i].second])continue;auto h=mk(F[i].first,F[i].second,k);N.push_back({hs(h.first,h.second),{i,k}});}}
  sort(N.begin(),N.end());vector<pair<G,int>>Q;vector<u>ns;for(size_t i=0;i<N.size();i++)if((!i||N[i].first!=N[i-1].first)&&!binary_search(seen.begin(),seen.end(),N[i].first)){ns.push_back(N[i].first);if(L<D)Q.push_back(mk(F[N[i].second.first].first,F[N[i].second.first].second,N[i].second.second));}
  o.c.push_back(ns.size());s+=ns.size()/f;size_t k=seen.size();seen.insert(seen.end(),ns.begin(),ns.end());inplace_merge(seen.begin(),seen.begin()+k,seen.end());F=move(Q);}
 o.r=s/d;return o;}
// typed version (merges only inside one kind, as FEL types allow), library for loop.py. partner u>=0: RCD of v after v and u became one.
extern "C" void rcd_all(int n,const u*lo,const u*hi,const int*kind,int q,const int*v,const int*p,int D,double*out){G g;g.a.resize(n);g.k.assign(kind,kind+n);for(int i=0;i<n;i++)g.a[i]=(B)lo[i]|((B)hi[i]<<64);
 for(int i=0;i<q;i++){G h=g;int x=v[i],y=p[i];if(y>=0){B ad=(h.a[x]|h.a[y])&~((B)1<<x)&~((B)1<<y);each(ad,[&](int z){h.a[z]|=(B)1<<x;h.a[z]&=~((B)1<<y);});each(h.a[y],[&](int z){h.a[z]&=~((B)1<<y);});h.a[x]=ad;h.a[y]=0;int l=n-1;del(h,y);if(x==l)x=y;}out[i]=rcd(h,x,D).r;}}
