"""Configurable end-to-end extraction experiment for pre-LN bidirectional encoders."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from bert_core import PreLNBert, G0_analytic
from e2e import Oracle, recover_G0_components, effective_truth
from order_recover import recover_order, group_sublayers
from assemble import assemble_multi, align_multi


def unpack(path):
    z = np.load(path)
    return {
        'attn': {'Mh': list(z['Mh']), 'uh': list(z['uh']), 'MOs': list(z['MOs'])},
        'G': z['G'], 'b': z['b'], 'D': z['D'], 'c0': z['c0'],
    }


def output_tests(model, equiv, n_tests=50, seed=2026):
    results = {}
    for scale in (0.01, 0.1, 1.0, 10.0):
        for n_tokens in (1, 5, 32):
            rng = np.random.default_rng(seed + n_tokens)
            errs = []
            for _ in range(n_tests):
                X = scale * rng.standard_normal((model.d, n_tokens))
                errs.append(np.abs(model(X) - equiv(X)).max())
            results[f'scale_{scale:g}/tokens_{n_tokens}'] = {
                'max': float(np.max(errs)), 'mean': float(np.mean(errs)),
            }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--d', type=int, default=16)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=2, help='heads per layer')
    p.add_argument('--dff', type=int, default=4, help='FFN neurons per layer')
    p.add_argument('--dhead', type=int, default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--order-samples', type=int, default=100)
    p.add_argument('--output-tests', type=int, default=50)
    p.add_argument('--jobs', type=int, default=1, help='parallel attention base-point groups; Linux fork only')
    p.add_argument('--ffn-anchors', type=int, default=None,
                   help='initial random FFN anchors; default adapts to rank')
    p.add_argument('--max-groups', type=int, default=40,
                   help='maximum random attention base-point groups')
    p.add_argument('--prefix', default='generic', help='output path prefix')
    p.add_argument('--resume-g0', action='store_true',
                   help='reuse PREFIX_g0rec.npz, or PREFIX_attn.npz if G0 is absent')
    p.add_argument('--param-tol', type=float, default=1e-5)
    p.add_argument('--output-tol', type=float, default=1e-4)
    args = p.parse_args()

    model = PreLNBert(d=args.d, L=args.layers, Hl=args.heads, dff=args.dff,
                      dhead=args.dhead, seed=args.seed)
    if min(args.d, args.layers, args.heads, args.dff, args.order_samples,
           args.output_tests, args.jobs, args.max_groups) < 1:
        p.error('model dimensions, sample counts, jobs and max-groups must be positive')
    if args.dhead is not None and args.dhead < 1:
        p.error('--dhead must be positive')
    if args.ffn_anchors is not None and args.ffn_anchors < 1:
        p.error('--ffn-anchors must be positive')
    if args.layers * args.dff > args.d - 2:
        p.error('current FFN recovery requires layers*dff <= d-2; '
                'increase --d or reduce --layers/--dff')

    oracle = Oracle(model)
    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    g0_path = prefix.with_name(prefix.name + '_g0rec.npz')
    attn_path = prefix.with_name(prefix.name + '_attn.npz')

    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal(oracle.db)
    x *= oracle.R / np.linalg.norm(x)
    oracle_err = np.abs(G0_analytic(model, (oracle.B @ x[:, None]))
                        - oracle.G01(x[:, None])).max()
    print(f'config: L={args.layers}, d={args.d}, H/layer={args.heads}, '
          f'dff/layer={args.dff}, dhead={model.dhead}', flush=True)
    print(f'oracle G0 err {oracle_err:.3e}', flush=True)

    t0 = time.time()
    if args.resume_g0 and g0_path.exists():
        rec = unpack(g0_path)
        print(f'resumed {g0_path}', flush=True)
    else:
        if not args.resume_g0:
            attn_path.unlink(missing_ok=True)
        rec = recover_G0_components(oracle, H=args.layers * args.heads,
                                    m=args.layers * args.dff,
                                    seed=args.seed, verbose=True, n_jobs=args.jobs,
                                    attention_cache=str(attn_path),
                                    n_anchors=args.ffn_anchors,
                                    max_groups=args.max_groups)
        np.savez(g0_path, G=rec['G'], b=rec['b'], D=rec['D'], c0=rec['c0'],
                 Mh=np.array(rec['attn']['Mh']), uh=np.array(rec['attn']['uh']),
                 MOs=np.array(rec['attn']['MOs']))
    print(f'G0 component recovery time {time.time() - t0:.1f}s', flush=True)

    t0 = time.time()
    theta, kappa, g1_resid, comps = recover_order(
        rec, oracle, n_samples=args.order_samples, seed=args.seed, verbose=True)
    sublayers, consts, rank = group_sublayers(
        theta, comps, kappa, rec['c0'], oracle.d)
    if len(sublayers) != 2 * args.layers:
        raise RuntimeError(f'Expected {2 * args.layers} sublayers, got {len(sublayers)}.')
    for pos, sl in enumerate(sublayers):
        expected = args.heads if pos % 2 == 0 else args.dff
        if len(sl) != expected:
            raise RuntimeError(f'Unexpected component count in sublayer {pos}: {len(sl)} != {expected}.')
    print('sublayers:', [[comps[i] for i in sl] for sl in sublayers], flush=True)
    equiv = assemble_multi(rec, oracle, comps, sublayers, consts)
    truth = effective_truth(model, oracle.B)
    param_errors = align_multi(rec, truth, comps, sublayers, consts)
    print('param errors:', {k: float(f'{v:.3e}') for k, v in param_errors.items()}, flush=True)
    print(f'order recovery time {time.time() - t0:.1f}s', flush=True)

    tests = output_tests(model, equiv, n_tests=args.output_tests, seed=args.seed + 2026)
    for name, values in tests.items():
        print(f"output {name}: max={values['max']:.3e}, mean={values['mean']:.3e}", flush=True)
    metrics = {
        'config': vars(args), 'oracle_G0_error': float(oracle_err),
        'G1_relative_residual': float(g1_resid),
        'sublayers': [[comps[i] for i in sl] for sl in sublayers],
        'parameter_errors': {k: float(v) for k, v in param_errors.items()},
        'max_parameter_error': float(max(param_errors.values())),
        'output_errors': tests,
        'max_output_error': float(max(v['max'] for v in tests.values())),
    }
    metrics['acceptance'] = {
        'parameter_tolerance': args.param_tol,
        'output_tolerance': args.output_tol,
        'passed': bool(metrics['max_parameter_error'] <= args.param_tol and
                       metrics['max_output_error'] <= args.output_tol),
    }
    np.savez(prefix.with_name(prefix.name + '_order.npz'), theta=theta, kappa=kappa,
             rank=rank, consts=np.array(consts))
    prefix.with_name(prefix.name + '_metrics.json').write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"SUMMARY max_param={metrics['max_parameter_error']:.3e} "
          f"max_output={metrics['max_output_error']:.3e} "
          f"passed={metrics['acceptance']['passed']}", flush=True)
    if not metrics['acceptance']['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
