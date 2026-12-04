from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import pickle
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import rankdata
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, GroupKFold
from lightgbm import LGBMRegressor

# LightGBM assigns internal column names to ndarray fits; feature order is
# explicitly verified in load_data. Keep other warnings visible.
warnings.filterwarnings('ignore', message='X does not have valid feature names, but LGBMRegressor was fitted with feature names', category=UserWarning)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
MAP = DATA / 'feature_mapping.csv'
OUT = ROOT / '结果' / 'comparison_q2'
SEED = 20261026
METHODS = ['pearson', 'spearman', 'spearman_graph', 'shap_original',
           'fusion_original', 'shap_regularized', 'fusion_regularized',
           'fusion_regularized_graph']
EXCLUDED = {'color.EBC.', 'pH', 'kcalperc', 'protein.g.L.',
            'betaglucan.mg.L.', 'bitterness', 'GFS', 'unfermentables',
            'esters_sum', 'aroma_hops_sum', 'acids_sum', 'sulfur_sum'}
VALIDATORS = ['ridge_raw', 'ridge_rank', 'extra_trees']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_data():
    """Strict named alignment: never assume row/column order of the matrix."""
    from utils import load_training, load_official_graph
    c1, x, y, features, dims = load_training(DATA)
    r = load_official_graph(DATA / '2.csv', MAP, features)
    pools = {'all231': np.arange(len(features)),
             'analytes219': np.array([i for i, f in enumerate(features) if f not in EXCLUDED])}
    if min(map(len, pools.values())) < 3:
        raise ValueError('Each candidate pool needs at least 3 features.')
    return c1, x, y, features, dims, r, pools


def fill_fit(x):
    med = np.nanmedian(x, axis=0)
    if not np.isfinite(med).all():
        raise ValueError('A training feature is entirely missing; inspect before proceeding.')
    return np.where(np.isnan(x), med, x), med


def standardize(x):
    scale = np.std(x, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (x - np.mean(x, axis=0)) / scale, np.mean(x, axis=0), scale


def correlations(x, y):
    return standardize(x)[0].T @ standardize(y)[0] / len(x)


def graph_info(r):
    p = len(r)
    graph = nx.Graph()
    graph.add_nodes_from(range(p))
    for a, b in zip(*np.where(np.triu(np.abs(r) >= .6, 1))):
        graph.add_edge(int(a), int(b), weight=float(abs(r[a, b])))
    communities = nx.community.louvain_communities(graph, weight='weight', seed=42)
    modules = np.empty(p, dtype=int)
    for number, members in enumerate(communities):
        modules[list(members)] = number
    return modules, graph.number_of_edges(), len(communities)


def train_graph(x):
    xr = rankdata(x, axis=0)
    r = correlations(xr, xr)
    r = np.clip((r + r.T) / 2, -1, 1)
    np.fill_diagonal(r, 1)
    return r


def tree_model(regularized=False):
    common = dict(learning_rate=.05, subsample=.9, subsample_freq=1,
                  colsample_bytree=.8, random_state=42, n_jobs=2, verbosity=-1)
    if regularized:
        return LGBMRegressor(objective='regression', n_estimators=200,
                             num_leaves=7, min_child_samples=20, reg_lambda=5, **common)
    return LGBMRegressor(objective='huber', alpha=1.0, n_estimators=300,
                         num_leaves=15, min_child_samples=5, reg_lambda=1, **common)


def native_shap(model, x):
    contrib = np.asarray(model.predict(x, pred_contrib=True))
    assert contrib.shape == (len(x), x.shape[1] + 1)
    error = float(np.max(np.abs(contrib.sum(axis=1) - model.predict(x, raw_score=True))))
    if error > 1e-7:
        raise AssertionError(f'TreeSHAP additivity error {error}')
    return np.mean(np.abs(contrib[:, :-1]), axis=0), error


def score_matrices(xraw, y, methods, saved_models=None, dims=None, xvalid=None, row_groups=None):
    """Every fit/SHAP/EN calculation uses only the supplied training rows.
    Regularized SHAP is aggregated on inner validation rows; bootstrap reruns it.
    """
    xc, _ = fill_fit(xraw)
    # Match original epsilon convention in descriptive replay and old recipe.
    xz = (xc - xc.mean(0)) / (xc.std(0) + 1e-12)
    yz = (y - y.mean(0)) / (y.std(0) + 1e-12)
    pear = np.abs(xz.T @ yz) / len(xc)
    spear = np.abs(correlations(rankdata(xc, axis=0), rankdata(y, axis=0)))
    p, d = pear.shape
    scores = {'pearson': pear, 'spearman': spear}
    need_old = any(m in methods for m in ['shap_original', 'fusion_original'])
    need_reg = any('regularized' in m for m in methods)
    need_en = any('fusion' in m for m in methods)
    if need_en:
        en = np.empty((p, d))
        for j in range(d):
            model = ElasticNet(alpha=.01, l1_ratio=.5, max_iter=5000, random_state=42)
            model.fit(xz, yz[:, j])
            en[:, j] = np.abs(model.coef_)
        scores['elasticnet'] = en
    diagnostics = {'max_native_shap_additivity_error': 0.0}
    full_predictions = {}
    if need_old:
        phi = np.empty((p, d))
        predictions = []
        for j in range(d):
            if saved_models is None:
                model = tree_model(False).fit(xraw, y[:, j])
            else:
                model = saved_models[dims[j]]
            phi[:, j], error = native_shap(model, xraw)
            diagnostics['max_native_shap_additivity_error'] = max(diagnostics['max_native_shap_additivity_error'], error)
            if xvalid is not None:
                predictions.append(model.predict(xvalid))
        scores['shap_original'] = phi
        if predictions:
            full_predictions['all_features_original_lgb'] = np.column_stack(predictions)
    if need_reg:
        phi = np.zeros((p, d))
        if row_groups is None:
            inner = list(KFold(2, shuffle=True, random_state=SEED).split(xraw))
        else:
            # All duplicate copies of a beer stay together in bootstrap inner CV.
            inner = list(GroupKFold(2).split(xraw, groups=row_groups))
        for tr, va in inner:
            for j in range(d):
                model = tree_model(True).fit(xraw[tr], y[tr, j])
                values, error = native_shap(model, xraw[va])
                phi[:, j] += values * len(va) / len(xraw)
                diagnostics['max_native_shap_additivity_error'] = max(diagnostics['max_native_shap_additivity_error'], error)
        scores['shap_regularized'] = phi
        if xvalid is not None:
            full_predictions['all_features_regularized_lgb'] = np.column_stack([
                tree_model(True).fit(xraw, y[:, j]).predict(xvalid) for j in range(d)])
    return scores, diagnostics, full_predictions


def selection(scores, method, pool, r, modules, legacy=False):
    """Ranks are calculated within each stated candidate pool."""
    base = method.removesuffix('_graph')
    if base == 'fusion_original':
        parts = ['shap_original', 'elasticnet', 'pearson']
    elif base == 'fusion_regularized':
        parts = ['shap_regularized', 'elasticnet', 'spearman']
    else:
        parts = [base]
    arrays = [scores[part][pool] for part in parts]
    if len(parts) == 1:
        importance = arrays[0]
    else:
        importance = sum(rankdata(a, axis=0) / len(pool) for a in arrays) / len(parts)
    dedup = method.endswith('_graph') or method == 'fusion_original'
    chosen = []
    for j in range(importance.shape[1]):
        order = np.argsort(-importance[:, j], kind='quicksort' if legacy else 'stable')
        selected = []
        for local in order:
            candidate = int(pool[local])
            if dedup and any(modules[candidate] == modules[s] and abs(r[candidate, s]) >= .7 for s in selected):
                continue
            selected.append(candidate)
            if len(selected) == 3:
                break
        if len(selected) < 3:
            for local in order:
                candidate = int(pool[local])
                if candidate not in selected:
                    selected.append(candidate)
                if len(selected) == 3:
                    break
        assert len(set(selected)) == 3
        chosen.append(selected)
    return np.asarray(chosen)


def ecdf_transform(train, values):
    out = np.empty_like(values, dtype=float)
    for j in range(train.shape[1]):
        ordered = np.sort(train[:, j])
        left = np.searchsorted(ordered, values[:, j], side='left')
        right = np.searchsorted(ordered, values[:, j], side='right')
        out[:, j] = (left + right) / (2 * len(train))
    return out


def predict_top3(xtr, ytr, xva, top3, validator, cache=None):
    a, med = fill_fit(xtr)
    b = np.where(np.isnan(xva), med, xva)
    if validator == 'ridge_rank':
        # Use the SAME training ECDF for training and validation rows.
        ref = a.copy()
        a, b = ecdf_transform(ref, a), ecdf_transform(ref, b)
    az, mu, sd = standardize(a)
    bz = (b - mu) / sd
    pred = np.empty((len(b), ytr.shape[1]))
    for j, features in enumerate(top3):
        # The cache lives in one fold only. Preserve feature ORDER because it
        # affects deterministic ExtraTrees split selection.
        key = (validator, j, tuple(int(k) for k in features))
        if cache is not None and key in cache:
            pred[:, j] = cache[key]
            continue
        if validator == 'extra_trees':
            model = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=5,
                                         max_features=1.0, random_state=42, n_jobs=1)
        else:
            # Gram/n + .05 I, identical regularization scale in every fold.
            model = Ridge(alpha=.05 * len(a))
        model.fit(az[:, features], ytr[:, j])
        pred[:, j] = model.predict(bz[:, features])
        if cache is not None:
            cache[key] = pred[:, j].copy()
    return pred


def provenance():
    paths = [DATA / '1.csv', DATA / '2.csv', DATA / '4.csv', MAP,
             Path(__file__), Path(__file__).with_name('utils.py')]
    return {p.name: digest(p) for p in paths}


def freeze_protocol(args):
    protocol = {
        'version': 1, 'seed': SEED, 'methods': METHODS, 'validators': VALIDATORS,
        'repeats': args.repeats, 'folds': 5, 'graph_cv': 'training Spearman, tau=.6, Louvain seed42, dedup=.7',
        'primary': 'average NMSE of raw Ridge and training-ECDF Ridge; all 50 targets equally weighted',
        'secondary': '30 A_/F_ targets, ExtraTrees NMSE, per-dimension NMSE, mean baseline',
        'history': 'All 250 samples have already been examined. Repeated CV is internal evidence, not untouched confirmation.',
        'scope': 'Top-3 predictive retention; not ground-truth causal feature accuracy or chemical mechanism proof.',
        'ranking': 'within each pool; all231 and analytes219 are reported separately (pool names denote supplied data)',
        'bootstrap': 'same formal selector, refit trees/EN, median and training graph on each replicate; not fast_consensus',
        'provenance': provenance(),
    }
    path = OUT / 'protocol.json'
    if path.exists():
        if read_json(path) != protocol:
            raise RuntimeError('Protocol/source changed; use a new --out directory rather than mixing experiments.')
    else:
        save_json(path, protocol)
    return protocol


def preflight(c1, x, y, feats, dims, r, pools):
    info = {'python': sys.version, 'executable': sys.executable,
            'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'networkx']},
            'optional_shap_installed': importlib.util.find_spec('shap') is not None,
            'n_samples': len(x), 'n_features': len(feats), 'n_targets': len(dims),
            'missing_count': int(np.isnan(x).sum()), 'n_analytes': len(pools['analytes219']),
            'beer_id_kept_as_string': True, 'matrix_mapping_verified': True,
            'source_hashes': provenance()}
    save_json(OUT / 'preflight.json', info)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


def compare(c1, x, y, feats, dims, official_r, pools, args):
    freeze_protocol(args)
    folder = OUT / 'cv_checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    manifests = []
    if args.fold_worker is None:
        # Keep native model allocations in separate fold processes. The parent
        # only combines checkpoints, so failed native calls cannot poison later
        # fits. Retries are restricted to Windows access-violation exit codes.
        def run_fold(pair):
            repeat, fold = pair
            name = f'r{repeat}_f{fold}'
            if (folder/(name+'.npz')).exists():
                print('resume: '+name, flush=True)
                return
            env = os.environ.copy()
            env.update(PYTHONMALLOC='malloc', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            cmd = [sys.executable, '-B', '-X', 'faulthandler', '-u', str(Path(__file__).resolve()),
                   '--stage', 'compare', '--data-dir', str(DATA), '--out', str(OUT),
                   '--repeats', str(args.repeats), '--fold-worker', str(repeat), str(fold)]
            for attempt in range(1, 4):
                print(f'{name}: isolated process, attempt {attempt}', flush=True)
                p = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                   encoding='utf-8', errors='replace')
                (folder/f'{name}_attempt{attempt}.log').write_text(p.stdout+p.stderr, encoding='utf-8')
                if p.returncode == 0:
                    if not (folder/(name+'.npz')).exists():
                        raise RuntimeError(f'Worker produced no checkpoint: {name}')
                    print(p.stdout, end='', flush=True)
                    return
                if p.returncode not in (-1073741819, 3221225477):
                    raise RuntimeError(f'{name} failed ({p.returncode}): {p.stdout[-2000:]} {p.stderr[-2000:]}')
                print(f'{name}: Windows native access violation; fresh-process retry', flush=True)
            raise RuntimeError(f'{name}: failed after three native attempts; see {folder}')
        with ThreadPoolExecutor(max_workers=args.fold_workers) as executor:
            list(executor.map(run_fold, [(r,f) for r in range(args.repeats) for f in range(5)]))
    for repeat in range(args.repeats):
        splitter = KFold(5, shuffle=True, random_state=SEED + repeat)
        for fold, (tr, va) in enumerate(splitter.split(x)):
            if args.fold_worker is not None and tuple(args.fold_worker) != (repeat, fold):
                continue
            name = f'r{repeat}_f{fold}'
            for index in va:
                manifests.append({'repeat': repeat, 'fold': fold, 'beer': c1.beer.iloc[index], 'beer_id': c1.beer_id.iloc[index]})
            checkpoint = folder / (name + '.npz')
            if checkpoint.exists():
                print('resume: ' + name, flush=True)
                continue
            started = time.time()
            print(f'{name}: train={len(tr)}, valid={len(va)}', flush=True)
            scores, checks, fullpred = score_matrices(x[tr], y[tr], METHODS, xvalid=x[va])
            xc, _ = fill_fit(x[tr])
            r = train_graph(xc)
            modules, edges, communities = graph_info(r)
            arrays = {'validation_indices': va, 'training_indices': tr,
                      'y_true': y[va], 'y_mean': np.tile(y[tr].mean(0), (len(va), 1)),
                      'train_sd': np.maximum(y[tr].std(0), 1e-12)}
            for label, pred in fullpred.items():
                arrays[label] = pred
            prediction_cache = {}
            for pool_name, pool in pools.items():
                for method in METHODS:
                    top = selection(scores, method, pool, r, modules, legacy=method == 'fusion_original')
                    arrays[pool_name + '__' + method + '__top3'] = top
                    for validator in VALIDATORS:
                        arrays[pool_name + '__' + method + '__' + validator] = predict_top3(x[tr], y[tr], x[va], top, validator, prediction_cache)
            # Checkpoint is committed only when the entire fold completed.
            with checkpoint.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **arrays)
            checkpoint.with_suffix('.tmp').replace(checkpoint)
            checks.update({'seconds': time.time() - started, 'graph_edges': edges, 'modules': communities})
            save_json(folder / (name + '.json'), checks)
            print(f'{name}: complete in {time.time()-started:.1f}s', flush=True)
    if args.fold_worker is None:
        pd.DataFrame(manifests).to_csv(OUT / 'cv_manifest.csv', index=False, encoding='utf-8-sig')
        report(c1, x, y, feats, dims, official_r, pools, args)


def collect_losses(n, repeats):
    losses = {}
    for repeat in range(repeats):
        for fold in range(5):
            path = OUT / 'cv_checkpoints' / f'r{repeat}_f{fold}.npz'
            if not path.exists():
                raise RuntimeError(f'Incomplete CV: {path.name}')
            with np.load(path, allow_pickle=False) as data:
                idx = data['validation_indices']
                for key in data.files:
                    if key == 'y_mean' or key.startswith('all_features_') or (key.count('__') == 2 and not key.endswith('__top3')):
                        arr = losses.setdefault(key, np.full((repeats, n, data['y_true'].shape[1]), np.nan))
                        arr[repeat, idx] = ((data[key] - data['y_true']) / data['train_sd']) ** 2
    assert all(np.isfinite(a).all() for a in losses.values())
    return losses


def paired_interval(delta, draws=2000):
    # Cluster resample whole beer rows: all 50 targets and all repeats stay together.
    beer_delta = delta.mean(axis=(0, 2))
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(beer_delta), size=(draws, len(beer_delta)))
    values = beer_delta[indices].mean(axis=1)
    lo, hi = np.quantile(values, [.025, .975])
    return float(beer_delta.mean()), float(lo), float(hi)


def report(c1, x, y, feats, dims, r, pools, args):
    freeze_protocol(args)
    losses = collect_losses(len(x), args.repeats)
    main_dims = [j for j, d in enumerate(dims) if d.startswith(('A_', 'F_'))]
    rows = []
    detailed = []
    for key, values in losses.items():
        rows.append({'pipeline': key, 'nmse50': float(values.mean()), 'nmse30': float(values[:, :, main_dims].mean())})
        for j, d in enumerate(dims):
            detailed.append({'pipeline': key, 'dimension': d, 'nmse': float(values[:, :, j].mean())})
    pd.DataFrame(rows).to_csv(OUT / 'cv_all_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(detailed).to_csv(OUT / 'cv_per_dimension.csv', index=False, encoding='utf-8-sig')
    leaders, comparisons, ranking = {}, [], []
    for pool_name in pools:
        primary = {m: .5 * (losses[f'{pool_name}__{m}__ridge_raw'] + losses[f'{pool_name}__{m}__ridge_rank']) for m in METHODS}
        leader = min(METHODS, key=lambda m: primary[m].mean())
        leaders[pool_name] = leader
        for m in METHODS:
            gain, lo, hi = paired_interval(primary['fusion_original'] - primary[m])
            nonlinear_gain = float((losses[f'{pool_name}__fusion_original__extra_trees'] - losses[f'{pool_name}__{m}__extra_trees']).mean())
            row = {'pool': pool_name, 'method': m, 'primary_nmse': float(primary[m].mean()),
                   'original_minus_candidate_nmse': gain, 'ci95_low': lo, 'ci95_high': hi,
                   'extra_trees_gain_vs_original': nonlinear_gain,
                   'interpretation': 'internal exploratory comparison; CI conditional on fitted CV, no multiplicity adjustment'}
            comparisons.append(row)
            ranking.append((pool_name, m, float(primary[m].mean())))
    pd.DataFrame(comparisons).to_csv(OUT / 'cv_method_comparison.csv', index=False, encoding='utf-8-sig')
    # No automatic final winner: reuse of the dataset and selection uncertainty are explicit.
    save_json(OUT / 'internal_leaders.json', {'leaders': leaders, 'status': 'provisional; assess full-pipeline stability, per-target effects and chemistry before choosing',
                                             'not_independent_test': True})
    lines = ['# 第二问 Python 对照运行报告', '',
             '本报告仅在 Python 完整完成交叉验证后生成。全部样本已在前期研究中使用；以下是内部比较，不能宣称独立检验或全局最优。', '',
             '主指标是原值 Ridge 与训练经验分布变换 Ridge 的 NMSE 均值，越低越好。各候选池分开排名。ExtraTrees 为非线性敏感性分析。', '',
             '|候选池|方案|主指标 NMSE|', '|---|---|---:|']
    for pool_name, method, value in sorted(ranking, key=lambda item: (item[0], item[2])):
        lines.append(f'|{pool_name}|{method}|{value:.6f}|')
    lines.extend(['', '相对原融合方案的配对区间见 cv_method_comparison.csv；区间按 beer 整行重采样，保留感官维度及重复折间对应关系。它没有涵盖重新训练不确定性或多重比较校正。',
                  '', 'CV中所有模型按折重训，去冗余图由训练折重新估计。正式Pearson方案另见problem2.py，其官方图仅用于解释。',
                  '', '稳定性须单独运行 bootstrap 阶段，完整重采样同一个正式算法。报告生成不代表稳定性已经完成。',
                  '', '统计关联不能证明因果。6.csv 同批数据不作为外部验证；不以阈值常识强制替换 Top-3。'])
    (OUT / '运行后对照报告.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(leaders, ensure_ascii=False), flush=True)


def bootstrap(c1, x, y, feats, dims, official_r, pools, args):
    protocol = freeze_protocol(args)
    leaders = read_json(OUT / 'internal_leaders.json')['leaders']
    candidates = {p: sorted(set(['fusion_original', 'spearman', leaders[p]])) for p in pools}
    methods = sorted(set(m for values in candidates.values() for m in values))
    config = {'B': args.bootstrap, 'candidates': candidates, 'protocol': digest(OUT / 'protocol.json'),
              'graph': 'recomputed in every bootstrap sample and full-data reference; official graph only in descriptive replay',
              'scope': 'ordinary beer row bootstrap, not beer-style transport validation'}
    folder = OUT / 'bootstrap_checkpoints'
    folder.mkdir(exist_ok=True)
    config_path = folder / 'config.json'
    if config_path.exists():
        previous = read_json(config_path)
        old_b = previous.pop('B')
        new_config = {k: v for k, v in config.items() if k != 'B'}
        if previous != new_config or old_b > args.bootstrap:
            raise RuntimeError('Bootstrap settings differ or B decreased; use another output directory.')
    save_json(config_path, config)
    # Original full-data re-fit here is intentionally separate from saved-model replay.
    fullscores, checks, _ = score_matrices(x, y, methods)
    reference_r = train_graph(fill_fit(x)[0])
    modules, _, _ = graph_info(reference_r)
    references = {p: {m: selection(fullscores, m, pool, reference_r, modules, legacy=m == 'fusion_original') for m in candidates[p]} for p, pool in pools.items()}
    for b in range(args.bootstrap):
        path = folder / f'b{b:04d}.json'
        if path.exists():
            continue
        print(f'bootstrap {b+1}/{args.bootstrap}', flush=True)
        idx = np.random.default_rng(SEED + 10000 + b).integers(0, len(x), size=len(x))
        scores, diagnostic, _ = score_matrices(x[idx], y[idx], methods, row_groups=idx)
        xc, _ = fill_fit(x[idx])
        r = train_graph(xc)
        modules, _, _ = graph_info(r)
        selected = {p: {m: selection(scores, m, pool, r, modules, legacy=m == 'fusion_original').tolist() for m in candidates[p]} for p, pool in pools.items()}
        save_json(path, {'selected': selected, 'diagnostics': diagnostic})
    rows, summary = [], []
    for p in pools:
        for method in candidates[p]:
            ref = references[p][method]
            counts = np.zeros((len(dims), len(feats)), dtype=int)
            jac = np.zeros(len(dims))
            for b in range(args.bootstrap):
                top = np.asarray(read_json(folder / f'b{b:04d}.json')['selected'][p][method])
                for j in range(len(dims)):
                    counts[j, top[j]] += 1
                    a, z = set(ref[j]), set(top[j])
                    jac[j] += len(a & z) / len(a | z) / args.bootstrap
            assert np.all(counts.sum(1) == 3 * args.bootstrap)
            selected_freq = []
            for j, d in enumerate(dims):
                for k, f in enumerate(ref[j]):
                    freq = counts[j, f] / args.bootstrap
                    selected_freq.append(freq)
                    rows.append({'pool': p, 'method': method, 'dimension': d, 'rank': k+1,
                                 'compound': feats[f], 'frequency': freq,
                                 'monte_carlo_se': float(np.sqrt(freq*(1-freq)/args.bootstrap)),
                                 'jaccard_full_top3': float(jac[j])})
            summary.append({'pool': p, 'method': method, 'B': args.bootstrap,
                            'mean_selected_frequency': float(np.mean(selected_freq)), 'mean_jaccard': float(jac.mean()),
                            'max_monte_carlo_se': float(.5 / np.sqrt(args.bootstrap))})
    pd.DataFrame(rows).to_csv(OUT / 'bootstrap_selected_top3.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(OUT / 'bootstrap_summary.csv', index=False, encoding='utf-8-sig')
    save_json(OUT / 'bootstrap_completion.json', {'completed': True, **config})
    print('Bootstrap complete. Results are candidates, not user-approved final files.', flush=True)


def main():
    global OUT, DATA, MAP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['preflight', 'compare', 'bootstrap', 'report'], default='preflight')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--bootstrap', type=int, default=100)
    parser.add_argument('--fold-workers', type=int, default=2, help='Independent CV fold processes')
    parser.add_argument('--fold-worker', type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or args.bootstrap < 1 or args.fold_workers < 1:
        parser.error('repeats, bootstrap and fold-workers must be positive')
    OUT = args.out.resolve()
    DATA = args.data_dir.resolve()
    MAP = DATA / 'feature_mapping.csv'
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    if args.stage == 'preflight':
        preflight(*data)
    elif args.stage == 'compare':
        compare(*data, args)
    elif args.stage == 'bootstrap':
        bootstrap(*data, args)
    else:
        report(*data, args)


if __name__ == '__main__':
    main()
