"""Independent posthoc component/full-network evaluation on fixed fresh inputs.

No model.py or recovering functions are imported. Hidden arrays are read only
after component completion and only for evaluation. Truth ordering is never
used to assemble an otherwise unrecovered network.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def normalize(X,eps=0.):
 d=X.shape[0]
 return X/np.sqrt(np.sum(X*X,axis=0,keepdims=True)/d+eps)

def token_loop_attention(X,head,R,eps=0.):
 d,n=X.shape;r=R.shape[0];Z=normalize(X,eps);result=np.zeros((d,n))
 for t in range(n):
  query=np.linalg.matrix_power(R,t+1)@(head['Q']@Z[:,t]);logits=np.empty(t+1);values=[]
  for s in range(t+1):
   key=np.linalg.matrix_power(R,s+1)@(head['K']@Z[:,s]);logits[s]=(query@key)/np.sqrt(r);values.append(head['O']@(head['V']@Z[:,s]))
  weights=np.exp(logits-np.max(logits));weights/=np.sum(weights)
  for s in range(t+1):result[:,t]+=weights[s]*values[s]
 return result

def unit_loop_ffn(X,unit,eps=0.):
 Z=normalize(X,eps);gate=unit['g']@Z;up=unit['u']@Z
 # Independent stable sigmoid, no model evaluator.
 sig=np.empty_like(gate);positive=gate>=0;sig[positive]=1/(1+np.exp(-gate[positive]));z=np.exp(gate[~positive]);sig[~positive]=z/(1+z)
 return unit['down'][:,None]*(gate*sig*up)[None,:]

def full_network(X,layers,R,eps):
 Y=np.array(X,copy=True)
 for layer in layers:
  Y+=sum((token_loop_attention(Y,h,R,eps) for h in layer['heads']),start=np.zeros_like(Y))
  Y+=sum((unit_loop_ffn(Y,u,eps) for u in layer['units']),start=np.zeros_like(Y))
 return Y

def relative(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))
def converted(items):return [{k:np.asarray(v,dtype=float) for k,v in obj.items()} for obj in items]

def evaluate_pool(true,recovered,inputs,evaluator):
 if len(true)!=len(recovered):raise ValueError('Incomplete component list')
 truths=[np.stack([evaluator(X,c) for c in true]) for _,X in inputs]
 estimates=[np.stack([evaluator(X,c) for c in recovered]) for _,X in inputs]
 trueflat=np.concatenate([x.reshape(len(true),-1) for x in truths],axis=1)
 recflat=np.concatenate([x.reshape(len(true),-1) for x in estimates],axis=1)
 cost=np.array([[relative(a,b) for b in trueflat] for a in recflat]);rows,cols=linear_sum_assignment(cost);assignment=cols[np.argsort(rows)]
 per_input=[];allerrs=[]
 for (spec,_),truth,estimate in zip(inputs,truths,estimates):
  hs=[relative(a,b) for a,b in zip(estimate,truth[assignment])];allerrs.append(hs);ts=truth.sum(axis=0);rs=estimate.sum(axis=0)
  per_input.append({**spec,'sum_relative_error':relative(rs,ts),'sum_max_abs_error':float(np.max(np.abs(rs-ts))),'matched_component_relative_errors':hs,'matched_component_max_relative_error':max(hs),'per_token_sum_relative_errors':[relative(rs[:,t],ts[:,t]) for t in range(spec['n'])]})
 return {'component_count':len(true),'single_evaluation_only_assignment_recovered_to_true':assignment.tolist(),'aggregate_matched_component_relative_errors':cost[rows,cols].tolist(),'maximum_matched_component_relative_error':float(np.max(allerrs)),'sum_relative_error_maximum':max(r['sum_relative_error'] for r in per_input),'sum_relative_error_median':float(np.median([r['sum_relative_error'] for r in per_input])),'aggregate_sum_relative_error':relative(np.concatenate([x.sum(axis=0).ravel() for x in estimates]),np.concatenate([x.sum(axis=0).ravel() for x in truths])),'per_input':per_input}
