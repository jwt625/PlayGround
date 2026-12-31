// Grid router, two layers, 0.05 mm, rip-up with rising cost (PathFinder). in: job, out: csv
#include <vector>
#include <map>
#include <set>
#include <queue>
#include <string>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <algorithm>
using namespace std;
const double g=0.05,W=85,H=56; const int NX=1701,NY=1121,N=NX*NY;
struct S{char k;string n;int l;double x0,y0,x1,y1,r,h;int root;};
vector<S> sh; map<string,int> id; vector<string> nm;
double TW=0.2,CL=0.155,VD=0.5;
vector<int> stT[2],stV; vector<unsigned char> ownV; // static owner: 0 free, >0 one net, -1 many
vector<short> ocT[2],ocV; vector<float> hiT[2],hiV;
inline int I(int x,int y){return y*NX+x;}
double dseg(double x,double y,const S&s){ if(s.k=='P'){double a=max({s.x0-x,0.0,x-s.x1}),b=max({s.y0-y,0.0,y-s.y1});return hypot(a,b);}
 double dx=s.x1-s.x0,dy=s.y1-s.y0,l=dx*dx+dy*dy,t=l?max(0.0,min(1.0,((x-s.x0)*dx+(y-s.y0)*dy)/l)):0;return hypot(x-s.x0-t*dx,y-s.y0-t*dy)-s.r;}
template<class F> void each(const S&s,double r,F f){double R=r+s.r;int a=max(0,(int)floor((min(s.x0,s.x1)-R)/g)),b=min(NX-1,(int)ceil((max(s.x0,s.x1)+R)/g)),c=max(0,(int)floor((min(s.y0,s.y1)-R)/g)),d=min(NY-1,(int)ceil((max(s.y0,s.y1)+R)/g));
 for(int y=c;y<=d;y++)for(int x=a;x<=b;x++) if(dseg(x*g,y*g,s)<r-1e-9) f(I(x,y));}
void own(vector<int>&m,int i,int n){ if(m[i]==0)m[i]=n; else if(m[i]!=n)m[i]=-1;}
struct Seg{int l;int a,b;}; // cells; l=2 via
struct Net{int id;vector<vector<int>> groups; vector<vector<pair<int,int>>> paths; double len=0;};
int main(int c,char**v){ ifstream f(v[1]); S s; string k; nm.push_back("");
 while(f>>k>>s.n>>s.l>>s.x0>>s.y0>>s.x1>>s.y1>>s.r>>s.h>>s.root){s.k=k[0]; if(!id.count(s.n)){id[s.n]=nm.size();nm.push_back(s.n);} sh.push_back(s);}
 for(int l=0;l<2;l++){stT[l].assign(N,0);ocT[l].assign(N,0);hiT[l].assign(N,0);} stV.assign(N,0);ownV.assign(N,0);ocV.assign(N,0);hiV.assign(N,0);
 double tr=TW/2,vr=VD/2;
 for(auto&s:sh){int n=s.n=="-"?-1:id[s.n]; double cl= (s.n=="USB_P"||s.n=="USB_N")?0.25:(s.k=='Z'?0.21:CL);
  for(int l=0;l<2;l++) if(s.l>>l&1) each(s,tr+cl,[&](int i){own(stT[l],i,n);});
  each(s,vr+cl,[&](int i){own(stV,i,n);});
  if(s.h>0){S q=s; if(s.k=='P'){double cx=(s.x0+s.x1)/2,cy=(s.y0+s.y1)/2;q.k='V';q.x0=q.x1=cx;q.y0=q.y1=cy;} q.r=s.h/2; each(q,0.15+0.26,[&](int i){ownV[i]=1;}); if(s.n=="-") {each(q,tr+0.21,[&](int i){own(stT[0],i,-1);own(stT[1],i,-1);});}}
  if(s.k=='P'&&s.h==0) each(s,vr+0.02,[&](int i){ownV[i]=1;});}
 for(int y=0;y<NY;y++)for(int x=0;x<NX;x++){double e=min({x*g,y*g,W-x*g,H-y*g}); double cx=min(x*g,W-x*g),cy=min(y*g,H-y*g); if(cx<3&&cy<3)e=min(e,3-hypot(3-cx,3-cy)); if(e<0.35+tr){stT[0][I(x,y)]=stT[1][I(x,y)]=-1;} if(e<0.35+vr)stV[I(x,y)]=-1;}
 vector<Net> nets; map<string,map<int,vector<int>>> gr; for(int i=0;i<(int)sh.size();i++) if(sh[i].n!="-") gr[sh[i].n][sh[i].root].push_back(i);
 for(auto&p:gr) if(p.second.size()>1){Net n;n.id=id[p.first]; set<pair<double,double>> pts; double x0=1e9,x1=-1e9,y0=1e9,y1=-1e9; for(auto&q:p.second){n.groups.push_back(q.second);auto&z=sh[q.second[0]];x0=min(x0,z.x0);x1=max(x1,z.x0);y0=min(y0,z.y0);y1=max(y1,z.y0);} n.len=x1-x0+y1-y0; nets.push_back(n);}
 sort(nets.begin(),nets.end(),[](const Net&a,const Net&b){return a.len<b.len;});
 printf("nets to route %zu\n",nets.size());
 auto cellsOf=[&](const S&s,vector<int>&out){ // copper cells as nodes
  for(int l=0;l<2;l++) if(s.l>>l&1){ size_t b=out.size(); if(s.k=='P'){S q=s;double m=min(max(0.1,0.17*min(s.x1-s.x0,s.y1-s.y0)),min(s.x1-s.x0,s.y1-s.y0)/2-0.03);q.x0+=m;q.x1-=m;q.y0+=m;q.y1-=m; each(q,0.03,[&](int i){out.push_back(i+l*N);});}
   else {S q=s;q.r=0; each(q,0.04,[&](int i){out.push_back(i+l*N);});}
  }};
 auto stamp=[&](Net&n,int d){ for(auto&p:n.paths) for(size_t i=0;i<p.size();i++){ // path of runs (node,node)
   int a=p[i].first,b=p[i].second; S q;q.k='T';q.x0=(a%N%NX)*g;q.y0=(a%N/NX)*g;q.x1=(b%N%NX)*g;q.y1=(b%N/NX)*g;
   if(a/N!=b/N){q.r=vr;for(int l=0;l<2;l++)each(q,CL+tr,[&](int i){ocT[l][i]+=d;});each(q,CL+vr,[&](int i){ocV[i]+=d;});}
   else{q.r=tr;int l=a/N;each(q,CL+tr,[&](int i){ocT[l][i]+=d;});each(q,CL+vr,[&](int i){ocV[i]+=d;});}}};
 vector<float> D(2*N);vector<int> par(2*N);vector<char> tgt(2*N); 
 int maxit=atoi(v[3]); double pf=0.5; int fails=0;
 auto route=[&](Net&n){ n.paths.clear(); int me=n.id; vector<char> used(n.groups.size(),0); 
  // start from the largest group
  int st=0; for(size_t i=0;i<n.groups.size();i++) if(n.groups[i].size()>n.groups[st].size()) st=i; used[st]=1; vector<int> src; for(int i:n.groups[st])cellsOf(sh[i],src);
  vector<vector<int>> gc(n.groups.size()); for(size_t i=0;i<n.groups.size();i++) for(int j:n.groups[i])cellsOf(sh[j],gc[i]);
  int left=n.groups.size()-1; int bad=0;
  while(left){ fill(D.begin(),D.end(),1e18f);fill(tgt.begin(),tgt.end(),0); map<int,int> dummy; vector<int> tg(0); double tx0=1e9,tx1=-1,ty0=1e9,ty1=-1;
   for(size_t i=0;i<gc.size();i++) if(!used[i]) for(int q:gc[i]){tgt[q]=1;int x=q%N%NX,y=q%N/NX;tx0=min(tx0,(double)x);tx1=max(tx1,(double)x);ty0=min(ty0,(double)y);ty1=max(ty1,(double)y);}
   auto hh=[&](int q){int x=q%N%NX,y=q%N/NX;double a=max({tx0-x,0.0,x-tx1}),b=max({ty0-y,0.0,y-ty1});return max(a,b)+0.414*min(a,b);};
   typedef pair<float,int> PI; priority_queue<PI,vector<PI>,greater<PI>> Q; for(int q:src){D[q]=0;par[q]=-1;Q.push({(float)hh(q),q});}
   int end=-1; static const int dx[8]={1,1,0,-1,-1,-1,0,1},dy[8]={0,1,1,1,0,-1,-1,-1};
   while(!Q.empty()){auto [d,q]=Q.top();Q.pop(); if(d>D[q]+hh(q)+1e-3)continue; if(tgt[q]){end=q;break;}
    int l=q/N,i=q%N,x=i%NX,y=i/NX; int pd=-1; if(par[q]>=0&&par[q]/N==l){int px=par[q]%N%NX,py=par[q]%N/NX;for(int k=0;k<8;k++)if(px+dx[k]==x&&py+dy[k]==y)pd=k;}
    for(int k=0;k<8;k++){int a=x+dx[k],b=y+dy[k]; if(a<0||b<0||a>=NX||b>=NY)continue; int j=I(a,b); if(stT[l][j]&&stT[l][j]!=me)continue; 
      if(pd>=0){int t=abs(pd-k);t=min(t,8-t);if(t>2)continue;}
      double co=(k&1?1.4142:1)*(1+hiT[l][j])*(1+pf*ocT[l][j])+(pd>=0&&pd!=k?0.6:0); float nd=D[q]+co; if(nd<D[j+l*N]-1e-4){D[j+l*N]=nd;par[j+l*N]=q;Q.push({(float)(nd+hh(j)),j+l*N});}}
    if((!stV[i]||stV[i]==me)&&!ownV[i]){double co=22*(1+hiV[i])*(1+pf*ocV[i]);int j=i+(1-l)*N;float nd=D[q]+co;if(nd<D[j]-1e-4){D[j]=nd;par[j]=q;Q.push({(float)(nd+hh(j)),j});}}}
   if(end<0){bad++; break;}
   vector<int> path; for(int q=end;q>=0;q=par[q])path.push_back(q); 
   vector<pair<int,int>> runs; size_t a=0; for(size_t b=1;b<path.size();b++){ bool viaStep=path[b]/N!=path[b-1]/N; auto dir=[&](size_t t){return path[t]/N!=path[t-1]/N?999999:path[t]-path[t-1];}; if(b+1==path.size()||dir(b+1)!=dir(b)||viaStep){runs.push_back({path[a],path[b]});a=b;} }
   n.paths.push_back(runs); for(int q:path)src.push_back(q);
   for(size_t i=0;i<gc.size();i++) if(!used[i]) if(find(gc[i].begin(),gc[i].end(),end)!=gc[i].end()){used[i]=1;left--;src.insert(src.end(),gc[i].begin(),gc[i].end());}
  } return bad;};
 auto conflicts=[&](Net&n){ // with own stamp removed
   int k=0; for(auto&p:n.paths)for(auto&r:p){int a=r.first,b=r.second; if(a/N!=b/N){int i=a%N;if(ocV[i]){k++;hiV[i]+=1;}}
     else{int l=a/N,x=a%N%NX,y=a%N/NX,X=b%N%NX,Y=b%N/NX;int m=max(abs(X-x),abs(Y-y));int sx=(X>x)-(X<x),sy=(Y>y)-(Y<y);for(int t=0;t<=m;t++){int i=I(x+sx*t,y+sy*t);if(ocT[l][i]){k++;hiT[l][i]+=0.3;}}}} return k;};
 for(int it=0;it<maxit;it++){ int bad=0,conf=0,rr=0; for(auto&n:nets){ if(it){stamp(n,-1); int k=conflicts(n); if(!k){stamp(n,1);continue;} } rr++; int b=route(n); if(b){bad+=b; if(it==0||it==maxit-1)printf("  no way: %s\n",nm[n.id].c_str());} stamp(n,1);}
  for(auto&n:nets){stamp(n,-1);if(conflicts(n)){conf++; if(it>=maxit-1)printf("  conflict %s\n",nm[n.id].c_str());}stamp(n,1);} 
  printf("pass %d rerouted %d unreachable %d nets in conflict %d\n",it,rr,bad,conf);fflush(stdout); if(!conf)break; pf=min(pf*1.25,60.0);}
 ofstream o(v[2]); o<<"kind,net,layer,width,x1,y1,x2,y2\n"; char bf[200]; double tot=0;int nv=0;
 for(auto&n:nets)for(auto&p:n.paths)for(auto&r:p){double x0=(r.first%N%NX)*g,y0=(r.first%N/NX)*g,x1=(r.second%N%NX)*g,y1=(r.second%N/NX)*g; if(r.first/N!=r.second/N){nv++;sprintf(bf,"via,%s,,%.2f,%.2f,%.2f,,\n",nm[n.id].c_str(),VD,x0,y0);}else{tot+=hypot(x1-x0,y1-y0);sprintf(bf,"track,%s,%c,%.2f,%.2f,%.2f,%.2f,%.2f\n",nm[n.id].c_str(),r.first/N?'B':'F',TW,x0,y0,x1,y1);}o<<bf;}
 printf("length %.0f mm, vias %d\n",tot,nv);}
