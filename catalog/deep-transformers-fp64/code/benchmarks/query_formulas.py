"""Exact query counts of JointFit per step (Tables 10 and 11 and Appendix C of the paper), written from the code. d width, H heads in total, q head width, m neurons in total, hp = 32-digit."""
from math import ceil, comb
NETA=6
def lr_dy(d,q,H):
    if H<8 or d<16 or q>=d-6: return None
    def feas(dy,cap):
        k=d-dy
        if k<q+4 or H>cap*(d-q)*(k-q): return False
        return k-min(k-4,ceil(H/d)+3)>=4
    top=min(16,d-q-4)
    good=[y for y in range(4,top+1) if feas(y,0.48)]
    if good:
        for y in good:
            if y*(y+1)//2>=H+4: return y
        return good[-1]
    t=[y for y in range(4,top+1) if feas(y,0.65)]
    return t[0] if t else None
def step2_values(d,H,q,hp):
    dy=lr_dy(d,q,H)
    if dy is None: return None
    k=d-dy; nt=2 if hp else 4
    Ny=H+max(24,H//2); rs=min(k,ceil(H/d)+4); C3=min(16,Ny); rs2=min(k-4,ceil(H/d)+3); Ny2=max(2*H+16,H+32)
    return (Ny*k+C3*2*rs+Ny2*(rs2+dy))*nt*NETA
def mode2_dc(d,m):
    def odd(c): return c+(comb(c+2,3)-c)+(comb(c+4,5)-comb(c+2,3))
    fs=[c for c in range(4,min(11,d-5)) if d-c>=6 and 2*m<=0.72*d*((d-c)*(d-c+1)//2-1)]
    if not fs: return None
    for c in fs:
        if odd(c)>=2*m: return c
    return fs[-1]
def step3(d,m,hp):
    """Mode 2 (used when 2m > 0.62 d(d-3)). Returns the queries of the first split tried."""
    if 2*m<=0.62*d*(d-3): return None
    dc=mode2_dc(d,m)
    if dc is None: return None
    k=d-dc; K=min(k*(k+1)//2+4,max(k+6,ceil(3.4*m/d)+4)); na=10 if hp else 24; nt=4 if hp else 8
    tot=2*m+24+na
    nk=min(2*m+24,ceil(5*m/d)+24); ev=d*(dc*(dc+1)//2)>=int(1.25*m)+12
    main=tot*K*nt*NETA; scale=(2 if ev else 1)*nk*NETA
    check=64*NETA if hp else (15*m+5*d)*NETA
    return dict(total=main+scale+check,main=main,dc=dc,K=K,anchors=tot)
def step4(d,H,q,m):
    P=3*m*d+4*H*q*d; sa=H*q*d
    return P,sa
def step6(P,d):
    n=16 if P>=2_000_000 else 12
    return max(48,ceil(2.6*P/(n*d)))
def step2_extra(d,H,q,hp,ffn_m):
    """Everything in Step 2 after the value matrices, when H <= d and d < 48 (dense case)."""
    n=d*d+d*(d+1)//2; big=(not hp) and H>=d-2 and n<=2048
    np_=(int(1.5*n)+2*d) if big else n+2*d
    nc=min(np_,ceil(1.25*H*ffn_m/d)+8); nreq=8*q*q+48
    return (2*np_+2*nc+max(0,nreq-np_)+2*nreq)*NETA
def step4_queries(P,sa,d,q):
    th=10000.0**(-(q-2)/q) if q>2 else 1.0
    nl=int(min(168,max(24,ceil(0.35/max(th,1e-6)))))
    return (ceil(3.0*P/(8*d))+max(24,ceil(3.0*4*sa/(nl*d))))*NETA
def step2(d,H,q,hp,m):
    """All queries of Step 2 (None where the low-rank value step does not apply or d >= 48)."""
    v=step2_values(d,H,q,hp)
    if v is None or d>=48: return None
    n=d*d+d*(d+1)//2; near=(not hp) and H>=d-2 and n<=2048
    nt=(4 if hp else (16 if near else 8))*q*q+48
    if H<=d:
        np_=(int(1.5*n)+2*d) if near else n+2*d
        nc=min(np_,ceil(1.25*H*m/d)+8)
        return v+(2*np_+2*nc+max(0,nt-np_)+2*nt)*NETA
    K=min(d-1,max(6,ceil(2.6*H/d)+2)); pairs=K*(K-1)//2
    nt=(4 if hp else 8)*q*q+48
    probes=ceil(1.5*d*d/K)+6+ceil(nt/K)+4
    return v+probes*2*pairs*(4 if hp else 8)*NETA
def step5(d,H,q,hp,m,cached):
    P=H*m; need=ceil((1.35 if P>=15000 else 1.25)*P/d)+4
    return 24*max(0,need-cached)
def step5_cached(d,H,q,hp,m):
    """Pairs already measured in Step 2 and reused in Step 5 (none when H > d)."""
    if H>d: return 0
    n=d*d+d*(d+1)//2; near=(not hp) and H>=d-2 and n<=2048
    return min((int(1.5*n)+2*d) if near else n+2*d, ceil(1.25*H*m/d)+8)
def step3_few(d,m,hp):
    """Step 3 when 2m <= 0.62 d(d-3) (few neurons). Without the conditional extra fit."""
    if 2*m>0.62*d*(d-3): return None
    def sh(dc): return sum(comb(dc+r-1,r)-(comb(dc+r-3,r-2) if r>=2 else 0) for r in range(6))
    if d>=48:
        need=max(12,ceil(2.0*m/(0.58*d))+4)
        kp=d-16 if (need>d-16 and 2.0*m<=0.61*d*(d-16)) else min(d-6,need)
        dc=min(d-kp,min(64,max(8,m//2)),max(8,ceil((4.5*m)**0.5)+3)); rem=d-kp-dc
        if 0<rem<=4:
            if dc+rem<=64 and dc+rem<=max(8,m//2): dc+=rem
            else: kp+=rem
    else:
        t=6
        while t<14 and sh(t)<2*m: t+=1
        dc=3
        for c in range(t,3,-1):
            if d-c>=6 and 2*m<=0.61*d*(d-c): dc=c; break
        kp=d-dc
    nt=2 if hp else 4; n2=d-kp-dc
    na=min(m+8,max(18,2*dc+12)); ex=max(0,2*m-dc+24-na); tot=2*na+ex
    ev=d*(dc*(dc+1)//2)>=int(1.4*m)+16
    nk=min(tot,ceil(4.0*m/d)+20) if ev else min(tot,ceil(3.5*m/d)+16)
    return dict(base=(tot*kp*nt+(2 if ev else 1)*nk+((ceil(3.0*m/d)+20)*n2*nt if n2>0 else 0))*NETA,check=64*NETA,fit=(15*m+5*d)*NETA)
import json as _j
RS={int(k):v for k,v in _j.load(open(__import__("os").path.join(__import__("os").path.dirname(__file__),"query_formulas_ropestep.json"))).items()}
def n_lag(q,hp,near):
    """Inputs for the query-key part, or None when the code uses its multi-distance method."""
    s,himl=RS[q]["hp" if hp else "noisy"]
    if himl: return None
    mult=(16 if near else 8) if (not hp and s>=80 and q<=16) else 4
    return max(int(mult*q*q)+48,128)
_old2=step2
def step2(d,H,q,hp,m):
    v=step2_values(d,H,q,hp)
    if v is None or d>=48: return None
    near=(not hp) and H>=d-2
    n=d*d+d*(d+1)//2
    if H<=d:
        nt=n_lag(q,hp,near)
        if nt is None: return None
        big=near and n<=2048
        np_=(int(1.5*n)+2*d) if big else n+2*d
        nc=min(np_,ceil(1.25*H*m/d)+8)
        return v+(2*np_+2*nc+max(0,nt-np_)+2*nt)*NETA
    nt=n_lag(q,hp,False)
    if nt is None: return None
    K=min(d-1,max(6,ceil(2.6*H/d)+2)); pairs=K*(K-1)//2
    probes=ceil(1.5*d*d/K)+6+ceil(nt/K)+4
    return v+probes*2*pairs*(4 if hp else 8)*NETA
