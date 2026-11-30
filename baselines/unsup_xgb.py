"""Label-free XGBoost anomaly detection on the tasks of SansaZheng/Financial_unsuperviesdAD, under its protocol.

Usage: python -m baselines.unsup_xgb --tabular CACHE --graphs GRAPHS [--datasets ...]

Protocol copied from that repository: at most 8192 training rows sampled with np.random.default_rng(seed) (labels never
read, unknown rows kept), its train-only robust scaling (median / IQR, clip to +-8), full test part, seeds 42 / 43 / 44,
test AP on rows with a known label. No label is read before the final metric; nothing is chosen on labels.

Scores (higher = more anomalous):
  marginal   sum over fields of -log(histogram density)                    [HBOS-like, no XGBoost; reference]
  depend     XGBoost margin, real rows vs rows whose fields are shuffled independently
             (an estimate of  log prod_j p_j(x_j) - log p(x), the part of the density the marginals miss)
  density    marginal + depend  =  an estimate of -log p(x)                 [main method, fixed before any test result]
  residual   each column predicted from the others by XGBoost; squared standardised errors weighted by out-of-fold R^2
  uniform    XGBoost margin, real rows vs rows drawn uniformly over the training range (a direct estimate of -log p(x))
  mixed      XGBoost margin, real rows vs both kinds of reference rows
  corrupt    XGBoost margin, real rows vs real rows with one to three fields replaced by a flat draw
  marg+corr  mean of the test ranks of marginal and corrupt
  dens+res   mean of the test ranks of density and residual
A "field" is one continuous column, or one block of 0/1 columns sharing a name prefix (a one-hot or hashed category).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import RESULTS

OUT = RESULTS / 'unsup_xgb'
SEEDS = (42, 43, 44)
TABULAR = ('ulb', 'banksim', 's_ffsd', 'sapienza_5S', 'sapienza_15S', 'sapienza_25S', 'sd_stock', 'sd_crypto', 'sd_synth')
BINS, DRAWS = 32, 5


def load(args, name):
    if name.startswith('graph_'):
        parts = {}
        for s in ('train', 'test'):
            with np.load(args.graphs / name[6:] / f'{s}.graph.npz', allow_pickle=False) as z:
                x = z['x']
            payer = x[0, :, 0] > .5
            parts[s] = (x.transpose(1, 0, 2).reshape(x.shape[1], -1)[payer], np.load(args.graphs / name[6:] / f'{s}.y.npy')[payer])
        return parts['train'][0], parts['test'][0], parts['test'][1], [f'snap{t}_f{j}' for t in range(4) for j in range(x.shape[2])]
    m = json.loads((args.tabular / name / 'manifest.json').read_text())
    f = m['features']
    X = {s: np.memmap(args.tabular / name / f'{s}.x.f32', mode='r', dtype=np.float32, shape=(m['splits'][s]['rows'], len(f))) for s in ('train', 'test')}
    return X['train'], np.asarray(X['test']), np.fromfile(args.tabular / name / 'test.y.i8', dtype=np.int8), f


def scale(train, test):
    """Financial_unsuperviesdAD's Preprocessor (no missing values occur in these caches)."""
    c = np.median(train, 0); q1, q3 = np.quantile(train, [.25, .75], 0); sd = train.std(0)
    s = (q3 - q1) / 1.349
    s = np.where(s > 1e-8, s, np.where(sd > 1e-8, sd, 1.))
    return [np.clip((a.astype(np.float64) - c) / s, -8, 8).astype(np.float32) for a in (train, test)]


def fields(X, names):
    binary = [bool(np.isin(X[:, j], (0, 1)).all()) for j in range(X.shape[1])]
    key = [re.sub(r'_(hash_)?[^_]+$', '', n) if b else n for n, b in zip(names, binary)]
    out = []
    for k in dict.fromkeys(key):
        cols = [j for j, q in enumerate(key) if q == k]
        out.append((cols, binary[cols[0]]))
    return out


def marginal(train, test, flds):
    total = np.zeros(len(test))
    for cols, cat in flds:
        if cat:
            code = lambda A: (A[:, cols] > .5).astype(np.int64) @ (1 << np.arange(len(cols), dtype=np.int64)) if len(cols) < 62 else np.array([hash(r.tobytes()) for r in A[:, cols]])
            u, cnt = np.unique(code(train), return_counts=True)
            t = code(test); pos = np.clip(np.searchsorted(u, t), 0, len(u) - 1)
            c = np.where(u[pos] == t, cnt[pos], 0)
            total += -np.log((c + 1) / (len(train) + len(u) + 1))
        else:
            a = train[:, cols[0]]
            lo, hi = a.min(), a.max()
            if hi - lo < 1e-12:
                total += np.where(np.abs(test[:, cols[0]] - lo) < 1e-12, 0.0, np.log(len(train) + 1))
                continue
            w = (hi - lo) / BINS
            cnt = np.bincount(np.clip(((a - lo) / w).astype(int), 0, BINS - 1), minlength=BINS)
            t = test[:, cols[0]]
            idx = np.clip(((t - lo) / w).astype(int), 0, BINS - 1)
            c = np.where((t < lo) | (t > hi), 0, cnt[idx])
            total += -np.log((c + 1) / (len(train) + BINS) / w)
    return total


def shuffled(X, flds, rng):
    out = np.empty_like(X)
    for cols, _ in flds:
        out[:, cols] = X[rng.permutation(len(X))][:, cols]
    return out


def uniform(X, flds, rng):
    """Rows drawn uniformly over the training range widened by 10 % each side; a category block draws a uniformly chosen seen pattern."""
    out = np.empty_like(X)
    for cols, cat in flds:
        if cat:
            u = np.unique(X[:, cols], axis=0)
            out[:, cols] = u[rng.integers(0, len(u), len(X))]
        else:
            lo, hi = X[:, cols[0]].min(), X[:, cols[0]].max()
            pad = 0.1 * (hi - lo) + 1e-6
            out[:, cols[0]] = rng.uniform(lo - pad, hi + pad, len(X))
    return out


def corrupt(X, flds, rng):
    """Real rows in which one to three randomly chosen fields are replaced by a flat draw: the reference stays close to the
    data, so the classifier cannot separate it with one easy field and has to judge every field given the others."""
    flat, out = uniform(X, flds, rng), X.copy()
    k = rng.integers(1, 4, len(X))
    order = np.argsort(rng.random((len(X), len(flds))), axis=1)
    for f, (cols, _) in enumerate(flds):
        take = (order[:, :3] == f).argmax(1) < k
        take &= (order[:, :3] == f).any(1)
        out[np.ix_(take, cols)] = flat[np.ix_(take, cols)]
    return out


def depend(train, test, flds, seed, reference='shuffle'):
    rng = np.random.default_rng(seed + 1)
    draw = {'shuffle': shuffled, 'uniform': uniform, 'corrupt': corrupt}
    kinds = ['shuffle', 'uniform'] if reference == 'mixed' else [reference]
    fake = np.vstack([draw[kinds[i % len(kinds)]](train, flds, rng) for i in range(DRAWS + (reference == 'mixed'))])
    X = np.vstack([train, fake]); y = np.r_[np.zeros(len(train)), np.ones(len(fake))]
    w = np.r_[np.full(len(train), len(fake) / len(train)), np.ones(len(fake))]
    hold = rng.random(len(X)) < .2                       # label-free early stopping: real-vs-shuffled log loss
    m = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                          eval_metric='logloss', early_stopping_rounds=30, random_state=seed, n_jobs=2)
    m.fit(X[~hold], y[~hold], sample_weight=w[~hold], eval_set=[(X[hold], y[hold])], sample_weight_eval_set=[w[hold]], verbose=False)
    return m.get_booster().predict(xgb.DMatrix(test), output_margin=True, iteration_range=(0, m.best_iteration + 1)).astype(np.float64), m.best_iteration + 1


def residual(train, test, seed):
    rng = np.random.default_rng(seed + 2)
    fold = rng.integers(0, 2, len(train))
    total, used = np.zeros(len(test)), 0
    for j in range(train.shape[1]):
        yj = train[:, j]
        if yj.std() < 1e-8:
            continue
        others = np.delete(np.arange(train.shape[1]), j)
        reg = lambda: xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, subsample=0.8, colsample_bytree=0.8, tree_method='hist', random_state=seed, n_jobs=2)
        oof = np.empty(len(train))
        for f in (0, 1):
            oof[fold == f] = reg().fit(train[fold != f][:, others], yj[fold != f]).predict(train[fold == f][:, others])
        mse = float(np.mean((yj - oof) ** 2))
        r2 = 1 - mse / float(yj.var())
        if r2 <= 0:
            continue
        pred = reg().fit(train[:, others], yj).predict(test[:, others])
        total += r2 * (test[:, j] - pred) ** 2 / max(mse, 1e-12); used += 1
    return total, used


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tabular', type=Path, required=True); p.add_argument('--graphs', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', default=list(TABULAR) + ['graph_banksim', 'graph_s_ffsd'])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        Xtr_all, Xte_raw, yte, names = load(args, name)
        rows, started = [], time.time()
        for seed in SEEDS:
            idx = np.sort(np.random.default_rng(seed).choice(len(Xtr_all), min(8192, len(Xtr_all)), replace=False))
            train, test = scale(np.asarray(Xtr_all[idx]), Xte_raw)
            flds = fields(train, names)
            s = {'marginal': marginal(train, test, flds)}
            s['depend'], trees = depend(train, test, flds, seed)
            s['density'] = s['marginal'] + s['depend']
            s['uniform'], _ = depend(train, test, flds, seed, 'uniform')      # direct estimate of -log p(x) against a flat reference
            s['mixed'], _ = depend(train, test, flds, seed, 'mixed')
            s['corrupt'], _ = depend(train, test, flds, seed, 'corrupt')
            s['marg+corr'] = rankdata(s['marginal']) + rankdata(s['corrupt'])
            s['residual'], used = residual(train, test, seed)
            s['dens+res'] = rankdata(s['density']) + rankdata(s['residual'])
            known = yte >= 0                                   # first and only label read
            for k, v in s.items():
                rows.append(dict(score=k, seed=seed, test_AP=float(average_precision_score(yte[known], v[known])),
                                 test_ROC_AUC=float(roc_auc_score(yte[known], v[known])), depend_trees=int(trees), residual_columns=int(used), fields=len(flds)))
            print(name, seed, ' '.join(f"{r['score']} {r['test_AP']:.4f}" for r in rows[-9:]), f'trees {trees} fields {len(flds)}', flush=True)
        (OUT / f'{name}.json').write_text(json.dumps(dict(dataset=name, test_rows=int((yte >= 0).sum()), test_pos=int((yte == 1).sum()), rows=rows,
                                                          seconds=round(time.time() - started, 1)), indent=1) + '\n')


if __name__ == '__main__':
    main()
