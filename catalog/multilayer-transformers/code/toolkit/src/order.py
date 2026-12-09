"""Section 6 ordering with exact tokenwise elimination of FFN--FFN terms.

The recoverer receives only previously recovered components and a raw-derived
G1 callable. No target parameters or posthoc assignments enter this module.
For every sequence X, subtract the concatenated singleton observations from
Eq. (40). FFN--FFN directional derivatives cancel because FFNs are tokenwise.
For a head h and FFN u, their sublayers differ, hence b_uh=1-b_hu; substitute
this identity to retain one mixed variable per pair. Head--head variables
remain directed and unconstrained. These operations are linear combinations
and substitutions of the paper's equations, not an additional oracle.
"""
import time
import numpy as np
from scipy.special import expit
from scipy.linalg import svd
from model import normalize


def ordering_dimensions(H, m, d, n_sequences):
    columns = H*(H-1)+H*m
    rows = d*sum((1, 2, 3)[j % 3] for j in range(n_sequences))
    return rows, columns


def _normalization_jvp(X, V):
    """V has leading direction axis; N0 uses column RMS normalization."""
    scale = np.sqrt(np.mean(X*X,axis=0))
    Z = X/scale
    dZ = (V-Z[None]*np.mean(Z[None]*V,axis=1,keepdims=True))/scale[None,None]
    return Z,dZ


def _head_value_jvp(X, V, head, R, singleton=False):
    """Analytic derivative of a recovered head, in all V directions at once."""
    Z,dZ = _normalization_jvp(X,V)
    OV = head['O']@head['V']
    if singleton:
        return OV@Z, np.einsum('ab,cbs->cas',OV,dZ)
    n=X.shape[1]; r=R.shape[0]
    powers=[]; Rt=np.eye(r)
    for _ in range(n):
        Rt=Rt@R; powers.append(Rt)
    powers=np.stack(powers)
    q=np.einsum('tac,ct->at',powers,head['Q']@Z)
    k=np.einsum('tac,ct->at',powers,head['K']@Z)
    dq=np.einsum('tac,vct->vat',powers,np.einsum('ab,vbt->vat',head['Q'],dZ))
    dk=np.einsum('tac,vct->vat',powers,np.einsum('ab,vbt->vat',head['K'],dZ))
    scores=q.T@k/np.sqrt(r)
    scores[np.triu_indices(n,1)]=-np.inf
    scores-=scores.max(axis=1,keepdims=True)
    P=np.exp(scores); P/=P.sum(axis=1,keepdims=True)
    ds=(np.einsum('vat,as->vts',dq,k)+np.einsum('at,vas->vts',q,dk))/np.sqrt(r)
    dP=P[None]*(ds-np.sum(P[None]*ds,axis=2,keepdims=True))
    values=OV@Z
    dvalues=np.einsum('ab,vbs->vas',OV,dZ)
    return values@P.T, (np.einsum('vas,ts->vat',dvalues,P)+np.einsum('as,vts->vat',values,dP))


def _unit_value_jvp(X, V, unit):
    Z,dZ=_normalization_jvp(X,V)
    a=unit['g']@Z; b=unit['u']@Z; sigmoid=expit(a)
    phi=a*sigmoid; prime=sigmoid+a*sigmoid*(1-sigmoid)
    da=np.einsum('d,vdt->vt',unit['g'],dZ)
    db=np.einsum('d,vdt->vt',unit['u'],dZ)
    return (unit['down'][:,None]*(phi*b)[None],
            unit['down'][None,:,None]*(prime[None]*da*b[None]+phi[None]*db)[:,None,:])


def _values(X, heads, units, R, singleton=False):
    # Zero-direction JVP calls avoid maintaining a second head implementation.
    empty=np.empty((0,*X.shape))
    return np.stack([_head_value_jvp(X,empty,h,R,singleton)[0] for h in heads]+
                    [_unit_value_jvp(X,empty,u)[0] for u in units])


def difference_design(X, heads, units, R):
    """Return exact derivative design and the known reverse-mixed offset.

    Rows discard the first token, whose singleton difference is always zero.
    Columns are directed head--head pairs, then b_(head,FFN) in h-major order.
    """
    H,m=len(heads),len(units); d,n=X.shape
    values=_values(X,heads,units,R)
    single=_values(X,heads,units,R,True)
    head_derivatives=[]; reverse=[]
    for h,head in enumerate(heads):
        multi=_head_value_jvp(X,values,head,R)[1]
        one=_head_value_jvp(X,single,head,R,True)[1]
        diff=multi-one
        head_derivatives.append(diff)
        reverse.append(diff[H:])
    # incoming FFN u -> outgoing head h, for all h,u
    reverse=np.stack(reverse)
    hh=[head_derivatives[j][i,:,1:].ravel() for i in range(H) for j in range(H) if i!=j]
    mixed=[]
    for u,unit in enumerate(units):
        # Outgoing FFN Jacobian is tokenwise. Incoming head's multi-token
        # update minus singleton update is its complete difference argument.
        forward=_unit_value_jvp(X,values[:H]-single[:H],unit)[1]
        mixed.append(forward-reverse[:,u])
    mixed=np.stack(mixed,axis=1) # H,m,d,n
    columns=hh+[mixed[h,u,:,1:].ravel() for h in range(H) for u in range(m)]
    A=np.stack(columns,axis=1)
    offset=reverse.sum(axis=(0,1))[:,1:].ravel()
    return A,offset


def _group_layers(beta, H, m, heads, units, heads_per_layer, units_per_layer, threshold, diag):
    start=H*(H-1); mixed=beta[start:].reshape(H,m)
    diag['mixed_max_distance_from_binary']=float(np.max(np.minimum(np.abs(mixed),np.abs(mixed-1))))
    diag['mixed_head_before_ffn_coefficients']=mixed.tolist()
    if diag['mixed_max_distance_from_binary']>.25:
        diag.update(status='failure',first_failure='§6 inferred mixed precedence is not near binary')
        return None,diag
    C=H+m; adjacency=np.zeros((C,C),dtype=bool)
    adjacency[:H,H:]=mixed>threshold
    adjacency[H:,:H]=~adjacency[:H,H:].T
    remaining=set(range(C)); groups=[]
    while remaining:
        group=sorted(j for j in remaining if not any(adjacency[i,j] for i in remaining))
        if not group:
            diag.update(status='failure',first_failure='§6 mixed precedence graph contains a cycle')
            return None,diag
        groups.append(group); remaining.difference_update(group)
    diag['groups']=groups
    if len(groups)!=2*len(heads_per_layer):
        diag.update(status='failure',first_failure='§6 topological groups do not match public layer count')
        return None,diag
    layers=[]
    for ell in range(len(heads_per_layer)):
        gh,gf=groups[2*ell:2*ell+2]
        if len(gh)!=heads_per_layer[ell] or len(gf)!=units_per_layer[ell] or any(i>=H for i in gh) or any(i<H for i in gf):
            diag.update(status='failure',first_failure='§6 topological groups do not match public sublayer types/sizes')
            return None,diag
        layers.append({'heads':[heads[i] for i in gh],'units':[units[i-H] for i in gf]})
    diag['status']='success'
    return layers,diag


def recover_order(g1, heads, units, d, R, heads_per_layer, units_per_layer,
                  seed=30000, n_sequences=None, derivative_step=1e-4,
                  rank_rtol=1e-7, binary_threshold=.5, progress_callback=None):
    H,m=len(heads),len(units); columns=H*(H-1)+H*m
    if n_sequences is None:
        n_sequences=max(30,2*int(np.ceil(columns/(2*d))))
    rows,_=ordering_dimensions(H,m,d,n_sequences)
    A=np.empty((rows,columns)); y=np.empty(rows)
    rng=np.random.default_rng(seed); cursor=0; started=time.monotonic()
    for q in range(n_sequences):
        X=rng.normal(size=(d,(2,3,4)[q%3]))
        block,offset=difference_design(X,heads,units,R)
        observed=g1(X)-np.concatenate([g1(X[:,t:t+1]) for t in range(X.shape[1])],axis=1)
        end=cursor+len(block); A[cursor:end]=block; y[cursor:end]=observed[:,1:].ravel()-offset
        cursor=end
        if progress_callback is not None:
            progress_callback({'kind':'order_difference_rows','sequence':q+1,'total_sequences':n_sequences,'rows':cursor,'elapsed_seconds':time.monotonic()-started})
    column_norms=np.linalg.norm(A,axis=0)
    if np.any(column_norms==0):
        return None,{'status':'failure','first_failure':'§6 difference design has zero derivative columns','matrix_shape':list(A.shape)}
    A/=column_norms[None]
    U,s,Vt=svd(A,full_matrices=False,lapack_driver='gesdd',overwrite_a=False,check_finite=False)
    rank=int(np.sum(s>rank_rtol*s[0])); Vr=Vt[:rank]
    gamma=Vr.T@((U[:,:rank].T@y)/s[:rank]); beta=gamma/column_norms
    # Identifiability is invariant to invertible diagonal column scaling.
    # This diagnostic is computed in equilibrated coefficient coordinates.
    if rank==columns:
        null_row_norms=np.zeros(columns)
    else:
        null_row_norms=np.sqrt(np.maximum(0.,1.-np.sum(Vr**2,axis=0)))
    ident=null_row_norms[H*(H-1):]
    diag={'source':'G1 from raw radial queries; only recovered component coefficients used for analytic derivatives',
          'equation':'(40), tokenwise singleton subtraction and b_uh=1-b_hu for distinct component types',
          'method':'tokenwise_difference_analytic_jvp', 'matrix_shape':list(A.shape),
          'rank':rank,'nullity':columns-rank,'n_sequences':n_sequences,
          'g1_sequence_queries':sum(1+(2,3,4)[q%3] for q in range(n_sequences)),
          'singular_values':s.tolist(),'column_norms':column_norms.tolist(),
          'relative_residual':float(np.linalg.norm(A@gamma-y)/max(np.linalg.norm(y),1e-30)),
          'mixed_nullspace_row_norms':ident.tolist(),'all_reduced_coefficients':beta.tolist(),
          'nullspace_method':'thin-SVD projector in equilibrated coordinates; exact zero if measured full column rank',
          'choices':['Discard identically zero first-token difference rows',
                     'Analytic JVP including RMSNorm, causal softmax and public RoPE; no finite differences',
                     'Subtract tokenwise singleton G1 observations to eliminate all FFN-FFN terms exactly',
                     'Use b_(FFN,head)=1-b_(head,FFN), since the two component types occupy distinct sublayers',
                     'Column Euclidean equilibration before rank-revealing thin SVD',
                     f'SVD relative rank tolerance {rank_rtol}; mixed nullspace tolerance 1e-5',
                     f'{n_sequences} fixed-seed standard-normal sequences, lengths cyclic 2/3/4',
                     'This is a linear reduction of Section 6 equations; not an extra black-box interface'],
          'ignored_compatibility_argument':{'derivative_step':derivative_step,'reason':'exact analytic component JVP used'}}
    if len(ident) and max(ident)>1e-5:
        diag.update(status='failure',first_failure='§6 mixed precedence is not identifiable in the reduced design at configured rank tolerance')
        return None,diag
    return _group_layers(beta,H,m,heads,units,heads_per_layer,units_per_layer,binary_threshold,diag)
