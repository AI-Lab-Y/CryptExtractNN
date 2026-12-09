// IEEE binary128 black-box forward and finite-query observation arithmetic.
// No analytic G0 or hidden-component values are exported.
#include <quadmath.h>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cfloat>
#include <omp.h>
using q = __float128;
static thread_local std::string error;
static int quad_threads=1;
struct Layer { std::vector<q> Q,K,OV,OVsum,G,U,D; };
struct Model {
 int L,d,h,r,m; q eps; std::vector<Layer> layers; std::vector<q> angles,eta,w0,w1,rot_cs,rot_sn;
 Model(int L_,int d_,int h_,int r_,int m_,double ep,const double* flat,const double* ang,int ne,const double* es):L(L_),d(d_),h(h_),r(r_),m(m_),eps(ep) {
  if(L<1||d<1||h<1||r<2||r%2||m<1||ne<2)throw std::runtime_error("invalid model shape");
  auto copy=[&](std::vector<q>&v,int n){v.resize(n);for(int i=0;i<n;i++)v[i]=(q)*flat++;};
  for(int l=0;l<L;l++){
   Layer a;a.Q.resize(h*r*d);a.K.resize(h*r*d);a.OV.resize(h*d*d);a.OVsum.assign(d*d,0);
   for(int j=0;j<h;j++){
    std::vector<q> Q,K,V,O;copy(Q,r*d);copy(K,r*d);copy(V,r*d);copy(O,d*r);
    std::copy(Q.begin(),Q.end(),a.Q.begin()+j*r*d);std::copy(K.begin(),K.end(),a.K.begin()+j*r*d);
    for(int i=0;i<d;i++)for(int k=0;k<d;k++){
     q x=0;for(int z=0;z<r;z++)x+=O[i*r+z]*V[z*d+k];
     a.OV[(j*d+i)*d+k]=x;a.OVsum[i*d+k]+=x;
    }
   }
   copy(a.G,m*d);copy(a.U,m*d);copy(a.D,d*m);layers.push_back(std::move(a));
  }
  for(int i=0;i<r/2;i++)angles.push_back((q)ang[i]);
  rot_cs.resize(128*r/2);rot_sn.resize(128*r/2);for(int t=0;t<128;t++)for(int b=0;b<r/2;b++){q a=(t+1)*angles[b];rot_cs[t*r/2+b]=cosq(a);rot_sn[t*r/2+b]=sinq(a);}
  for(int i=0;i<ne;i++)eta.push_back((q)es[i]);
  q base=*std::min_element(eta.begin(),eta.end());
  std::vector<q> A(ne*2*ne,0);
  for(int i=0;i<ne;i++){q x=1;for(int j=0;j<ne;j++){A[i*2*ne+j]=x;x*=base/eta[i];}A[i*2*ne+ne+i]=1;}
  for(int j=0;j<ne;j++){
   int p=j;for(int i=j+1;i<ne;i++)if(fabsq(A[i*2*ne+j])>fabsq(A[p*2*ne+j]))p=i;
   if(A[p*2*ne+j]==0)throw std::runtime_error("radial nodes must be distinct");
   if(p!=j)for(int k=0;k<2*ne;k++)std::swap(A[p*2*ne+k],A[j*2*ne+k]);
   q z=A[j*2*ne+j];for(int k=0;k<2*ne;k++)A[j*2*ne+k]/=z;
   for(int i=0;i<ne;i++)if(i!=j){z=A[i*2*ne+j];for(int k=0;k<2*ne;k++)A[i*2*ne+k]-=z*A[j*2*ne+k];}
  }
  for(int i=0;i<ne;i++){w0.push_back(A[ne+i]);w1.push_back(base*A[2*ne+ne+i]);}
 }
 void norm(const std::vector<q>&x,std::vector<q>&z,int n)const{
  for(int t=0;t<n;t++){q s=0;for(int i=0;i<d;i++)s+=x[i*n+t]*x[i*n+t];q f=1/sqrtq(s/d+eps);for(int i=0;i<d;i++)z[i*n+t]=x[i*n+t]*f;}
 }
 void forward(const q* input,int n,std::vector<q>&y)const{
  y.assign(input,input+d*n);std::vector<q> z(d*n),out(d*n),act(m*n);
  std::vector<q> extra_cs,extra_sn;const q*cs=rot_cs.data();const q*sn=rot_sn.data();
  if(n>128){extra_cs.resize(n*r/2);extra_sn.resize(n*r/2);for(int t=0;t<n;t++)for(int b=0;b<r/2;b++){q a=(t+1)*angles[b];extra_cs[t*r/2+b]=cosq(a);extra_sn[t*r/2+b]=sinq(a);}cs=extra_cs.data();sn=extra_sn.data();}
  for(const Layer&a:layers){
   norm(y,z,n);std::fill(out.begin(),out.end(),0);
   if(n==1){
    for(int i=0;i<d;i++){q v=0;for(int j=0;j<d;j++)v+=a.OVsum[i*d+j]*z[j];out[i]=v;}
   }else{
    std::vector<q> qs(r*n),ks(r*n),values(d*n),weights(n);
    for(int head=0;head<h;head++){
     for(int i=0;i<r;i++)for(int t=0;t<n;t++){
      q qv=0,kv=0;for(int j=0;j<d;j++){qv+=a.Q[(head*r+i)*d+j]*z[j*n+t];kv+=a.K[(head*r+i)*d+j]*z[j*n+t];}qs[i*n+t]=qv;ks[i*n+t]=kv;
     }
     for(int b=0;b<r/2;b++)for(int t=0;t<n;t++){
      q c=cs[t*r/2+b],s=sn[t*r/2+b],v=qs[2*b*n+t],w=qs[(2*b+1)*n+t];
      qs[2*b*n+t]=c*v-s*w;qs[(2*b+1)*n+t]=s*v+c*w;
      v=ks[2*b*n+t];w=ks[(2*b+1)*n+t];ks[2*b*n+t]=c*v-s*w;ks[(2*b+1)*n+t]=s*v+c*w;
     }
     for(int i=0;i<d;i++)for(int t=0;t<n;t++){q v=0;for(int j=0;j<d;j++)v+=a.OV[(head*d+i)*d+j]*z[j*n+t];values[i*n+t]=v;}
     for(int t=0;t<n;t++){
      q mx=0;for(int s=0;s<=t;s++){q v=0;for(int i=0;i<r;i++)v+=qs[i*n+t]*ks[i*n+s];weights[s]=v/sqrtq((q)r);if(s==0||weights[s]>mx)mx=weights[s];}
      q den=0;for(int s=0;s<=t;s++){weights[s]=expq(weights[s]-mx);den+=weights[s];}
      for(int i=0;i<d;i++){q v=0;for(int s=0;s<=t;s++)v+=weights[s]*values[i*n+s];out[i*n+t]+=v/den;}
     }
    }
   }
   for(int i=0;i<d*n;i++)y[i]+=out[i];
   norm(y,z,n);
   for(int j=0;j<m;j++)for(int t=0;t<n;t++){
    q gate=0,up=0;for(int i=0;i<d;i++){gate+=a.G[j*d+i]*z[i*n+t];up+=a.U[j*d+i]*z[i*n+t];}
    q e=expq(gate>=0?-gate:gate);q sig=gate>=0?1/(1+e):e/(1+e);act[j*n+t]=gate*sig*up;
   }
   for(int i=0;i<d;i++)for(int t=0;t<n;t++){q v=0;for(int j=0;j<m;j++)v+=a.D[i*m+j]*act[j*n+t];y[i*n+t]+=v;}
  }
 }
 void radial(const q*x,int n,int order,std::vector<q>&out)const{
  out.assign(d*n,0);std::vector<q> point(d*n),y;const auto&w=order?w1:w0;
  for(size_t b=0;b<eta.size();b++){for(int i=0;i<d*n;i++)point[i]=eta[b]*x[i];forward(point.data(),n,y);for(int i=0;i<d*n;i++)out[i]+=w[b]*(y[i]-point[i]);}
 }
};
extern "C" {
const char* quad_last_error(){return error.c_str();}
int quad_mantissa_bits(){return FLT128_MANT_DIG;}
int quad_storage_bytes(){return sizeof(q);}
void* quad_create(int L,int d,int h,int r,int m,double eps,const double* flat,const double* angles,int ne,const double* eta){try{return new Model(L,d,h,r,m,eps,flat,angles,ne,eta);}catch(const std::exception&e){error=e.what();return nullptr;}}
void quad_destroy(void*p){delete static_cast<Model*>(p);}
int quad_query(void*ptr,int B,int n,const double*X,int kind,double*out){try{Model&M=*static_cast<Model*>(ptr);
#pragma omp parallel for schedule(static) num_threads(quad_threads)
 for(int b=0;b<B;b++){std::vector<q>x(M.d*n),y;for(int i=0;i<M.d*n;i++)x[i]=X[b*M.d*n+i];if(kind==0)M.forward(x.data(),n,y);else M.radial(x.data(),n,kind==2,y);for(int i=0;i<M.d*n;i++)out[b*M.d*n+i]=(double)y[i];}return 0;}catch(const std::exception&e){error=e.what();return -1;}}
// Each group has S independent raw-map-derived G0/G1 inputs, summed in binary128.
int quad_combination(void*ptr,int B,int S,int n,const double*X,const double*weights,int order,double*out){try{Model&M=*static_cast<Model*>(ptr);
#pragma omp parallel for schedule(static) num_threads(quad_threads)
 for(int b=0;b<B;b++){std::vector<q>x(M.d*n),y,sum(M.d*n);for(int s=0;s<S;s++){for(int i=0;i<M.d*n;i++)x[i]=X[(b*S+s)*M.d*n+i];M.radial(x.data(),n,order,y);for(int i=0;i<M.d*n;i++)sum[i]+=(q)weights[s]*y[i];}for(int i=0;i<M.d*n;i++)out[b*M.d*n+i]=(double)sum[i];}return 0;}catch(const std::exception&e){error=e.what();return -1;}}
int quad_cubics(void*ptr,int B,const double*anchor,const double*directions,double tau,double*out){try{Model&M=*static_cast<Model*>(ptr);std::vector<q>a(M.d);q an=0;for(int i=0;i<M.d;i++){a[i]=anchor[i];an+=a[i]*a[i];}q af=sqrtq((q)M.d/an);for(int i=0;i<M.d;i++)a[i]*=af;q t0=(q)tau;int nodes[4]={-2,-1,1,2},weights[4]={-1,2,-2,1};
#pragma omp parallel for schedule(static) num_threads(quad_threads)
 for(int b=0;b<B;b++){std::vector<q>v(M.d),x(M.d),y,sum(M.d);q vn=0;for(int i=0;i<M.d;i++){v[i]=directions[b*M.d+i];vn+=v[i]*v[i];}q vf=1/sqrtq(vn);for(int i=0;i<M.d;i++)v[i]*=vf;for(int s=0;s<4;s++){q t=nodes[s]*t0,f=sqrtq(1-t*t/M.d);for(int i=0;i<M.d;i++)x[i]=f*a[i]+t*v[i];M.radial(x.data(),1,0,y);for(int i=0;i<M.d;i++)sum[i]+=weights[s]*y[i];}for(int i=0;i<M.d;i++)out[b*M.d+i]=(double)(sum[i]/(12*t0*t0*t0));}return 0;}catch(const std::exception&e){error=e.what();return -1;}}
int quad_jacobians(void*ptr,int anchor,int n,int B,const int*lags,double step,int richardson,double*out,double*changes){try{Model&M=*static_cast<Model*>(ptr);q root=sqrtq((q)M.d),h0=(q)step;
#pragma omp parallel for schedule(static) num_threads(quad_threads)
 for(int task=0;task<B*(M.d-1);task++){int b=task/(M.d-1),j=task%(M.d-1),axis=j+(j>=anchor),token=n-lags[b]-1;std::vector<q>x(M.d*n,0),plus,minus,coarse(M.d),fine(M.d);for(int t=0;t<n;t++)x[anchor*n+t]=root;
  for(int level=0;level<(richardson?2:1);level++){q h=h0/(level?2:1);x[anchor*n+token]=sqrtq((q)M.d-h*h);x[axis*n+token]=h;M.radial(x.data(),n,0,plus);x[axis*n+token]=-h;M.radial(x.data(),n,0,minus);for(int i=0;i<M.d;i++)(level?fine:coarse)[i]=(plus[i*n+n-1]-minus[i*n+n-1])/(2*h);}
  q change=0;for(int i=0;i<M.d;i++){q v=coarse[i];if(richardson){q delta=fine[i]-coarse[i];change+=delta*delta;v=(4*fine[i]-coarse[i])/3;}out[(b*M.d+i)*(M.d-1)+j]=(double)v;}changes[b*(M.d-1)+j]=(double)sqrtq(change);
 }return 0;}catch(const std::exception&e){error=e.what();return -1;}}
int quad_precision_probe(){volatile q one=1;volatile q delta=scalbnq((q)1,-100);q got=(one+delta)-one;return got==delta && got!=0 && FLT128_MANT_DIG==113;}
void quad_set_threads(int n){quad_threads=std::max(1,n);}
int quad_get_threads(){return quad_threads;}
// Exact binary128 decimal text for independent high-precision checks, not decoder use.
int quad_debug(void*ptr,int n,const double*X,int kind,char*out,int stride){try{Model&M=*static_cast<Model*>(ptr);std::vector<q>x(M.d*n),y;for(int i=0;i<M.d*n;i++)x[i]=X[i];if(kind==0)M.forward(x.data(),n,y);else M.radial(x.data(),n,kind==2,y);for(int i=0;i<M.d*n;i++)quadmath_snprintf(out+i*stride,stride,"%.40Qg",y[i]);return 0;}catch(const std::exception&e){error=e.what();return -1;}}
// Eight-node centered cubic coefficient, exact through polynomial degree eight.
// Integer weights preserve moment cancellation before a single binary128 division.
int quad_cubics_eight(void*ptr,int B,const double*anchor,const double*directions,double tau,double*out){try{Model&M=*static_cast<Model*>(ptr);std::vector<q>a(M.d);q an=0;for(int i=0;i<M.d;i++){a[i]=anchor[i];an+=a[i]*a[i];}q af=sqrtq((q)M.d/an);for(int i=0;i<M.d;i++)a[i]*=af;q t0=(q)tau;int weights[4]={-488,338,-72,7};
#pragma omp parallel for schedule(static) num_threads(quad_threads)
 for(int b=0;b<B;b++){std::vector<q>v(M.d),x(M.d),yp,ym,sum(M.d);q vn=0;for(int i=0;i<M.d;i++){v[i]=directions[b*M.d+i];vn+=v[i]*v[i];}q vf=1/sqrtq(vn);for(int i=0;i<M.d;i++)v[i]*=vf;for(int s=0;s<4;s++){q t=(s+1)*t0,f=sqrtq(1-t*t/M.d);for(int i=0;i<M.d;i++)x[i]=f*a[i]+t*v[i];M.radial(x.data(),1,0,yp);for(int i=0;i<M.d;i++)x[i]=f*a[i]-t*v[i];M.radial(x.data(),1,0,ym);for(int i=0;i<M.d;i++)sum[i]+=weights[s]*(yp[i]-ym[i]);}for(int i=0;i<M.d;i++)out[b*M.d+i]=(double)(sum[i]/(1440*t0*t0*t0));}return 0;}catch(const std::exception&e){error=e.what();return -1;}}
}
