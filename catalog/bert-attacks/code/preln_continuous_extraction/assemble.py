"""Assemble multi-layer equivalent model and aligned parameter metrics."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from e2e import EquivModel


def assemble_multi(rec, oracle, comps, sublayers, consts):
    a = rec['attn']
    sls = []
    for idx, C in zip(sublayers, consts):
        typ = comps[idx[0]][0]
        if typ == 'attn':
            ids = [comps[i][1] for i in idx]
            sls.append(dict(type='attn', Mh=[a['Mh'][i] for i in ids],
                            uh=[a['uh'][i] for i in ids],
                            MOs=[a['MOs'][i] for i in ids], const=C))
        else:
            ids = [comps[i][1] for i in idx]
            sls.append(dict(type='ffn', G=rec['G'][ids], b=rec['b'][ids],
                            D=rec['D'][:, ids], const=C))
    return EquivModel(oracle.B, oracle.R, sls)


def centered_const_error(a, b):
    """Constants are identifiable modulo the all-ones LayerNorm null direction."""
    delta = np.asarray(a) - np.asarray(b)
    return np.abs(delta - delta.mean()).max()


def align_multi(rec, truth_layers, comps, sublayers, consts):
    a = rec['attn']
    out = {}
    for idx, C in zip(sublayers, consts):
        typ = comps[idx[0]][0]
        ids = [comps[i][1] for i in idx]
        # layer index = position in sublayer sequence // 2 handled by caller order
        sl_pos = sublayers.index(idx)
        l = sl_pos // 2
        T = truth_layers[l]
        if typ == 'attn':
            H = len(ids)
            Cm = np.zeros((H, H))
            for ii, i in enumerate(ids):
                for j in range(H):
                    Cm[ii, j] = np.linalg.norm(a['Mh'][i] - T['Mh'][j])
            r, c = linear_sum_assignment(Cm)
            out[f'L{l}_M'] = Cm[r, c].max()
            out[f'L{l}_u'] = max(np.linalg.norm(a['uh'][ids[ii]] - T['uh'][c[ii]])
                                 for ii in range(H))
            out[f'L{l}_MO'] = max(np.linalg.norm(a['MOs'][ids[ii]] - T['MOs'][c[ii]])
                                  for ii in range(H))
            out[f'L{l}_attn_const'] = centered_const_error(C, T['ch'])
        else:
            m = len(ids)
            Cm = np.linalg.norm(rec['G'][ids][:, None, :] - T['G'][None, :, :], axis=2)
            r, c = linear_sum_assignment(Cm)
            out[f'L{l}_G'] = Cm[r, c].max()
            out[f'L{l}_b'] = np.abs(rec['b'][ids] - T['b'][c]).max()
            out[f'L{l}_D'] = np.abs(rec['D'][:, ids] - T['D'][:, c]).max()
            out[f'L{l}_ffn_const'] = centered_const_error(C, T['b2'])
    return out
