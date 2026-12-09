"""Small synthetic acceptance-guard tests; no raw queries or recovery claim."""
import json
import numpy as np
from ffn import _stitch,FFNRecoveryError
from model import random_target,rotation
from order import recover_order


def main():
    g=np.ones(5);u=np.array([1,1,2,3,4.])
    locals_=[]
    for axes in ([0,2,1],[0,3,1],[0,4,1]):
        locals_.append({'axes':axes,'neurons':[{'ratios':g[axes]/g[axes][0],
                                              'plane':np.column_stack([g[axes],u[axes]])}]})
    diag={}
    try:
        _stitch(locals_,5,1,{'decoder_rtol':1e-4,'min_nonzero':1e-12},diag)
        plane={'passes':False,'unexpected_acceptance':True,'diagnostics':diag}
    except FFNRecoveryError as e:
        plane={'passes':diag['plane_stitching'][0]['nullity']==4,'rejection':str(e),'diagnostics':diag}
    supplied=random_target(101,d=5,layers=1,units_per_layer=4)[0]
    _,order_diag=recover_order(lambda X:np.zeros_like(X),supplied['heads'],supplied['units'],5,rotation([.7]),[1],[4],n_sequences=1)
    width_guard={'passes':order_diag['matrix_shape']==[10,20] and
                  max(order_diag['mixed_nullspace_row_norms'])>1e-5 and
                  'not identifiable' in order_diag.get('first_failure',''),
                 'known_inputs':'synthetically supplied component parameters and artificial zero G1 RHS; not recovered components or an end-to-end experiment',
                 'diagnostics':order_diag}
    result={'scope':'synthetic acceptance guard regression only; no raw oracle or analytic oracle recovery',
            'plane_underdetermined':plane,'wide_order_matrix':width_guard,
            'all_pass':plane['passes'] and width_guard['passes']}
    with open('acceptance_regressions.json','w') as f:json.dump(result,f,indent=2)
    print(json.dumps({'all_pass':result['all_pass'],'plane_nullity':diag['plane_stitching'][0]['nullity'],
                      'order_shape':order_diag['matrix_shape'],'order_nullspace_max_row':max(order_diag['mixed_nullspace_row_norms'])}))
    if not result['all_pass']:raise SystemExit(1)


if __name__=='__main__':main()
