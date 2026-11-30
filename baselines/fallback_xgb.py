"""Step 5 for the combined XGBoost: fall back to a label-free score when it beats the supervised model on validation.

Usage: python -m baselines.fallback_xgb --tabular CACHE --graphs GRAPHS
The label-free score is the field-wise histogram score ("marginal" in baselines.unsup_xgb), fitted on 8192 unlabelled
training rows per seed. The choice uses validation AP only (mean over seeds), like every other step of baselines.auto_xgb.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .common import RESULTS
from . import unsup_xgb as U


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tabular', type=Path, required=True); p.add_argument('--graphs', type=Path, required=True)
    args = p.parse_args()
    rows = []
    for name in list(U.TABULAR) + ['graph_banksim', 'graph_s_ffsd']:
        Xtr, Xte, yte, names = U.load(args, name)
        if name.startswith('graph_'):
            with np.load(args.graphs / name[6:] / 'calibration.graph.npz', allow_pickle=False) as z:
                x = z['x']
            payer = x[0, :, 0] > .5
            Xva, yva = x.transpose(1, 0, 2).reshape(x.shape[1], -1)[payer], np.load(args.graphs / name[6:] / 'calibration.y.npy')[payer]
        else:
            m = json.loads((args.tabular / name / 'manifest.json').read_text())
            Xva = np.asarray(np.memmap(args.tabular / name / 'calibration.x.f32', mode='r', dtype=np.float32, shape=(m['splits']['calibration']['rows'], len(names))))
            yva = np.fromfile(args.tabular / name / 'calibration.y.i8', dtype=np.int8)
        val, test = [], []
        for seed in U.SEEDS:
            idx = np.sort(np.random.default_rng(seed).choice(len(Xtr), min(8192, len(Xtr)), replace=False))
            raw = np.asarray(Xtr[idx])
            train, va = U.scale(raw, Xva); _, te = U.scale(raw, Xte)
            flds = U.fields(train, names)
            sv, st = U.marginal(train, va, flds), U.marginal(train, te, flds)
            val.append(float(average_precision_score(yva[yva >= 0], sv[yva >= 0]))); test.append(float(average_precision_score(yte[yte >= 0], st[yte >= 0])))
        auto = json.loads((RESULTS / 'finunsup_auto' / f'fu_{name}__raw.json').read_text())
        sup_val, sup_test = auto['chosen_val_AP'], float(np.mean([f['test_AP'] for f in auto['final']]))
        use = float(np.mean(val)) > sup_val
        rows.append(dict(task=name, supervised_val_AP=sup_val, labelfree_val_AP=float(np.mean(val)), supervised_test_AP=sup_test,
                         labelfree_test_AP=float(np.mean(test)), labelfree_test_AP_sd=float(np.std(test, ddof=1)), fallback=bool(use),
                         final_test_AP=float(np.mean(test)) if use else sup_test))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    (RESULTS / 'unsup_xgb' / 'fallback.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
