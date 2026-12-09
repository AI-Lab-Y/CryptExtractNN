"""Genuine IEEE binary128 raw network and finite-query observation backend.

Hidden weights are binary64 values lifted exactly. Public RoPE is defined by
exactly lifted binary64 angles; sin/cos are evaluated by libquadmath. Native
outputs cross a documented binary128 -> binary64 observation boundary. This
module does NOT claim to upgrade NumPy SVD/eigendecompositions to binary128.
"""
from __future__ import annotations
import ctypes
import os
import hashlib
from pathlib import Path
import subprocess
import uuid
import numpy as np

HERE=Path(__file__).resolve().parent
COMPILE_FLAGS=['-std=gnu++17','-O3','-fPIC','-shared','-fno-fast-math','-fopenmp']

def build_library():
    source=HERE/'quad_backend.cpp'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    library=HERE/f'_quad_backend_{digest}.so'
    if not library.exists():
        temporary=library.with_name(f'{library.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.so')
        try:
            subprocess.run(['g++',*COMPILE_FLAGS,str(source),'-o',str(temporary),'-lquadmath'],check=True,capture_output=True)
            os.replace(temporary,library)
        finally:
            temporary.unlink(missing_ok=True)
    return library


def _load():
    lib=ctypes.CDLL(str(build_library()))
    P=ctypes.POINTER(ctypes.c_double);I=ctypes.c_int;V=ctypes.c_void_p
    lib.quad_last_error.restype=ctypes.c_char_p
    lib.quad_create.argtypes=[I,I,I,I,I,ctypes.c_double,P,P,I,P];lib.quad_create.restype=V
    lib.quad_destroy.argtypes=[V]
    lib.quad_query.argtypes=[V,I,I,P,I,P];lib.quad_query.restype=I
    lib.quad_combination.argtypes=[V,I,I,I,P,P,I,P];lib.quad_combination.restype=I
    lib.quad_cubics.argtypes=[V,I,P,P,ctypes.c_double,P];lib.quad_cubics.restype=I
    lib.quad_cubics_eight.argtypes=[V,I,P,P,ctypes.c_double,P];lib.quad_cubics_eight.restype=I
    lib.quad_jacobians.argtypes=[V,I,I,I,ctypes.POINTER(I),ctypes.c_double,I,P,P];lib.quad_jacobians.restype=I
    lib.quad_set_threads.argtypes=[I]
    lib.quad_debug.argtypes=[V,I,P,I,V,I];lib.quad_debug.restype=I
    return lib

_LIB=None

def _ptr(a): return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

class QuadOracle:
    """Private quad raw F with fused radial/derivative public-query operations.

    Counters count all scalar-equivalent calls to the underlying raw map,
    including each eta node and cubic stencil node. No analytic G0 is used.
    """
    def __init__(self,layers,R,eps=.001,*,rope_angles,eta=(64,128,256,512,1024,2048)):
        global _LIB
        if _LIB is None:_LIB=_load()
        self._lib=_LIB
        self.threads=max(1,int(os.environ.get('QUAD_THREADS','1')))
        self._lib.quad_set_threads(self.threads)
        self.d=len(layers[0]['units'][0]['g']);self.L=len(layers);self.h=len(layers[0]['heads']);self.r=R.shape[0];self.m=len(layers[0]['units'])
        values=[]
        for layer in layers:
            if len(layer['heads'])!=self.h or len(layer['units'])!=self.m:raise ValueError('homogeneous layer sizes required')
            for head in layer['heads']:
                for key in ('Q','K','V','O'):values.append(np.asarray(head[key],dtype=np.float64).ravel())
            values.extend([np.asarray([u['g'] for u in layer['units']]).ravel(),np.asarray([u['u'] for u in layer['units']]).ravel(),np.stack([u['down'] for u in layer['units']],axis=1).ravel()])
        flat=np.ascontiguousarray(np.concatenate(values),dtype=np.float64)
        angles=np.ascontiguousarray(rope_angles,dtype=np.float64);self.eta=np.ascontiguousarray(eta,dtype=np.float64)
        if angles.shape!=(self.r//2,) or not np.all(np.isfinite(flat)) or not np.all(np.isfinite(angles)):raise ValueError('invalid finite coefficients/angles')
        self._handle=self._lib.quad_create(self.L,self.d,self.h,self.r,self.m,float(eps),_ptr(flat),_ptr(angles),len(self.eta),_ptr(self.eta))
        if not self._handle:raise RuntimeError(self._lib.quad_last_error().decode())
        self.calls=0;self.batch_calls=0;self.g0_calls=0;self.g1_calls=0;self.cubic_directions=0
        self.precision={'backend':'GCC __float128 + libquadmath','storage_bits':8*self._lib.quad_storage_bytes(),'significand_bits':self._lib.quad_mantissa_bits(),'observation_output_dtype':'float64','linear_algebra_dtype':'outside this module','threads':self.threads,'roundoff_probe_1_plus_2pow_minus100':bool(self._lib.quad_precision_probe())}
        self.precision.update({'native_source_sha256':hashlib.sha256((HERE/'quad_backend.cpp').read_bytes()).hexdigest(),'native_library_sha256':hashlib.sha256(build_library().read_bytes()).hexdigest(),'compile_flags':COMPILE_FLAGS,'link_libraries':['quadmath','gomp'],'cpp_compiler':'g++','public_rope_definition':'exact binary64 angles lifted to binary128, then quad sin/cos','weight_lift':'exact binary64 to binary128','epsilon_lift':'exact binary64 to binary128','finite_difference_step_lift':'exact binary64 to binary128'})
        if self.precision['significand_bits']!=113:raise RuntimeError('backend is not IEEE binary128')
    def __del__(self):
        if getattr(self,'_handle',None):self._lib.quad_destroy(self._handle);self._handle=None
    @property
    def quad_calls(self):return self.calls
    @property
    def counters(self):return {'binary128_raw_scalar_equivalent':self.calls,'binary128_batch_calls':self.batch_calls,'g0_scalar_equivalent':self.g0_calls,'g1_scalar_equivalent':self.g1_calls,'cubic_directions':self.cubic_directions}
    def _check(self,code):
        if code:raise RuntimeError(self._lib.quad_last_error().decode())
    def _query_batch(self,X,kind):
        X=np.ascontiguousarray(X,dtype=np.float64)
        if X.ndim!=3 or X.shape[1]!=self.d or X.shape[2]<1 or not np.all(np.isfinite(X)):raise ValueError('expected finite (batch,d,n)')
        out=np.empty_like(X);self.calls+=len(X)*(1 if kind==0 else len(self.eta));self.batch_calls+=1
        if kind==1:self.g0_calls+=len(X)
        if kind==2:self.g1_calls+=len(X)
        self._check(self._lib.quad_query(self._handle,len(X),X.shape[2],_ptr(X),kind,_ptr(out)))
        return out
    def query_batch(self,X):return self._query_batch(X,0)
    def __call__(self,X):return self.query_batch(np.asarray(X)[None])[0]
    def g0_batch(self,X):return self._query_batch(X,1)
    def g0(self,X):return self.g0_batch(np.asarray(X)[None])[0]
    def g1_batch(self,X):return self._query_batch(X,2)
    def g1(self,X):return self.g1_batch(np.asarray(X)[None])[0]
    def linear_combination(self,points,weights,order=0):
        points=np.ascontiguousarray(points,dtype=np.float64);weights=np.ascontiguousarray(weights,dtype=np.float64)
        if points.ndim!=4 or points.shape[2]!=self.d or weights.shape!=(points.shape[1],):raise ValueError('expected points (groups,samples,d,n), weights(samples)')
        B,S,d,n=points.shape;out=np.empty((B,d,n),dtype=np.float64)
        self.calls+=B*S*len(self.eta);self.batch_calls+=1
        if order:self.g1_calls+=B*S
        else:self.g0_calls+=B*S
        self._check(self._lib.quad_combination(self._handle,B,S,n,_ptr(points),_ptr(weights),int(order),_ptr(out)))
        return out
    def cubic_batch(self,anchor,directions,tau=.003):
        anchor=np.ascontiguousarray(anchor,dtype=np.float64);directions=np.ascontiguousarray(directions,dtype=np.float64)
        if anchor.shape!=(self.d,) or directions.ndim!=2 or directions.shape[1]!=self.d:raise ValueError('expected anchor(d), directions(batch,d)')
        if tau<=0 or 4*tau*tau>=self.d:raise ValueError('invalid sphere cubic tau')
        out=np.empty_like(directions);B=len(directions)
        self.calls+=B*4*len(self.eta);self.batch_calls+=1;self.g0_calls+=B*4;self.cubic_directions+=B
        self._check(self._lib.quad_cubics(self._handle,B,_ptr(anchor),_ptr(directions),float(tau),_ptr(out)))
        return out
    def cubic_eight_batch(self,anchor,directions,tau=.001):
        anchor=np.ascontiguousarray(anchor,dtype=np.float64);directions=np.ascontiguousarray(directions,dtype=np.float64)
        if anchor.shape!=(self.d,) or directions.ndim!=2 or directions.shape[1]!=self.d:raise ValueError('expected anchor(d), directions(batch,d)')
        if tau<=0 or 16*tau*tau>=self.d:raise ValueError('invalid sphere cubic tau')
        out=np.empty_like(directions);B=len(directions)
        self.calls+=B*8*len(self.eta);self.batch_calls+=1;self.g0_calls+=B*8;self.cubic_directions+=B
        self._check(self._lib.quad_cubics_eight(self._handle,B,_ptr(anchor),_ptr(directions),float(tau),_ptr(out)))
        return out
    def jacobian_batch(self,anchor_coordinate,n,lags,step=.001,derivative='richardson'):
        lags=np.ascontiguousarray(lags,dtype=np.int32)
        if not 0<=anchor_coordinate<self.d or n<2 or np.any(lags<1) or np.any(lags>=n):raise ValueError('invalid attention chart indices')
        if not 0<step<np.sqrt(self.d) or derivative not in ('central','richardson'):raise ValueError('invalid derivative scheme')
        out=np.empty((len(lags),self.d,self.d-1),dtype=np.float64);changes=np.empty((len(lags),self.d-1),dtype=np.float64)
        count=len(lags)*(self.d-1)*(4 if derivative=='richardson' else 2)
        self.calls+=count*len(self.eta);self.g0_calls+=count;self.batch_calls+=1
        lp=lags.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        self._check(self._lib.quad_jacobians(self._handle,int(anchor_coordinate),int(n),len(lags),lp,float(step),int(derivative=='richardson'),_ptr(out),_ptr(changes)))
        return out,changes
    def debug_decimal(self,X,kind='raw'):
        X=np.ascontiguousarray(X,dtype=np.float64)
        if X.ndim!=2 or X.shape[0]!=self.d:raise ValueError('expected (d,n)')
        stride=96;buffer=ctypes.create_string_buffer(X.size*stride)
        code={'raw':0,'g0':1,'g1':2}[kind]
        self.calls+=1 if code==0 else len(self.eta);self.batch_calls+=1
        self._check(self._lib.quad_debug(self._handle,X.shape[1],_ptr(X),code,buffer,stride))
        return np.array([buffer.raw[i*stride:(i+1)*stride].split(b'\0')[0].decode() for i in range(X.size)],dtype=object).reshape(X.shape)
