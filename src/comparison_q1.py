"""第一问：默认复现已确认的ExtraTrees+DM；另提供开发比较与锁定留出检验。

仅访问指定的数据目录；不导入第二/三问。统一提交入口见main.py。
输出0—6是训练样本分位定义的相对等级，不能解释成恢复原始品评强度。
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')
import argparse
import hashlib
import json
import pickle
import platform
import time
import warnings
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import scipy
import sklearn
from joblib import Parallel, delayed, parallel_config
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261026
CODE_VERSION = 'q1-submission-v1'
IDS = ['beer', 'beer_id', 'tasting_category_fine']
BASE_MODELS = ['lgb_original', 'hgb_original', 'hgb_smooth', 'extra_trees', 'ridge']
CANDIDATES = ['lgb_original', 'hgb_original', 'original_ensemble', 'hgb_smooth',
              'extra_trees', 'ridge', 'ordinal_hgb']

def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()), encoding='utf-8')

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_data(data_dir, out_dir):
    """主键一对一连接；负值和NaN保留，不在全量数据上填补或缩放。"""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    a = pd.read_csv(data_dir / '1.csv', dtype={'beer_id': str})
    b = pd.read_csv(data_dir / '4.csv', dtype={'beer_id': str})
    for name, frame in [('1.csv', a), ('4.csv', b)]:
        if frame[IDS].isna().any().any():
            raise ValueError(f'{name}主键或风格缺失')
        if not frame.beer.is_unique:
            raise ValueError(f'{name}的beer主键重复')
    if not a.beer_id.is_unique:
        raise ValueError('1.csv完整beer_id重复')
    if set(a.beer) != set(b.beer):
        raise ValueError('化学与感官样本集合不一致')
    b = b.set_index('beer').loc[a.beer].reset_index()
    if not a.tasting_category_fine.equals(b.tasting_category_fine):
        raise ValueError('按beer连接后风格不一致')
    # 4.csv把部分长条码截成科学计数法，不能据此当作唯一主键。
    id_check = []
    for exact, rounded in zip(a.beer_id, b.beer_id):
        x, z = Decimal(exact), Decimal(rounded)
        tolerance = Decimal(10) ** z.as_tuple().exponent / 2
        id_check.append(dict(beer_id_1=exact, beer_id_4=rounded,
            exact_match=x == z, compatible_with_rounding=abs(x-z) <= tolerance))
    id_check = pd.DataFrame(id_check)
    if not id_check.compatible_with_rounding.all():
        raise ValueError('按beer连接后条码差异无法用4.csv精度截断解释，须人工核查')
    feats = [c for c in a if c not in IDS]
    dims = [c for c in b if c not in IDS]
    X, Y = a[feats].to_numpy(float), b[dims].to_numpy(float)
    if np.isinf(X).any() or not np.isfinite(Y).all():
        raise ValueError('特征含无穷或标签存在缺失/无穷，须先人工核查')
    if np.isnan(X).all(axis=0).any():
        raise ValueError('存在全缺失特征，不应静默删除')
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([a[['beer']], id_check], axis=1).to_csv(out_dir/'id_alignment_audit.csv', index=False, encoding='utf-8-sig')
    profile = pd.DataFrame({'feature': feats, 'n_missing': np.isnan(X).sum(0),
        'n_negative': (X < 0).sum(0), 'n_unique': a[feats].nunique().values,
        'min': np.nanmin(X, 0), 'median': np.nanmedian(X, 0), 'max': np.nanmax(X, 0)})
    profile.to_csv(out_dir / 'preprocessing_feature_audit.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'target': dims, 'n_unique': b[dims].nunique().values,
                  'largest_tie_count': [b[d].value_counts().iloc[0] for d in dims]}).to_csv(
        out_dir / 'target_tie_audit.csv', index=False, encoding='utf-8-sig')
    audit = dict(n_samples=len(X), n_features=len(feats), n_targets=len(dims),
        n_aroma_flavour=sum(d.startswith(('A_', 'F_')) for d in dims),
        n_missing=int(np.isnan(X).sum()), missing_fraction=float(np.isnan(X).mean()),
        n_negative=int((X < 0).sum()), beer_join='one-to-one by beer; style exact; rounded 4.csv barcode checked at stated precision; output uses 1.csv full barcode',
        n_barcode_precision_differences=int((~id_check.exact_match).sum()),
        sensory_barcode_unique=bool(b.beer_id.is_unique),
        feature_sources=['1.csv'], target_source='4.csv',
        no_global_imputation_or_scaling=True,
        score_meaning='0–6为分位相对等级，不是经证实的原始品评强度',
        hashes={f: file_hash(data_dir / f) for f in ['1.csv', '4.csv']})
    save_json(out_dir / 'preprocessing_audit.json', audit)
    return a, X, Y, feats, dims, audit

def thresholds(y):
    return np.quantile(y, np.arange(1, 7) / 7, axis=0).T

def levels(y, cuts):
    """保留原代码>=约定；并列值不随机拆分，可能出现空等级。"""
    return (np.asarray(y)[:, :, None] >= np.asarray(cuts)[None, :, :]).sum(2).astype(np.int8)

def distribution_cuts(pred, ref):
    """内层OOF分布匹配；空等级的0/1累计概率用无穷边界保留。"""
    cuts = []
    for j in range(pred.shape[1]):
        cum = np.array([np.mean(ref[:, j] <= k) for k in range(6)])
        cut = np.quantile(pred[:, j], cum)
        cut[cum == 0] = -np.inf
        cut[cum == 1] = np.inf
        cuts.append(np.maximum.accumulate(cut))
    return np.array(cuts)

def make_folds(styles, n_splits=4, seed=SEED):
    """稀有风格允许某折缺席；全局尽量均衡，每个样本恰好验证一次。"""
    styles = np.asarray(styles)
    rng = np.random.default_rng(seed)
    assignment = np.full(len(styles), -1)
    totals = np.zeros(n_splits, int)
    counts = pd.Series(styles).value_counts()
    for style in counts.index:
        idx = rng.permutation(np.flatnonzero(styles == style))
        local = np.zeros(n_splits, int)
        for i in idx:
            choices = np.flatnonzero(local == local.min())
            choices = choices[totals[choices] == totals[choices].min()]
            f = int(rng.choice(choices))
            assignment[i] = f
            totals[f] += 1
            local[f] += 1
    return [(np.flatnonzero(assignment != k), np.flatnonzero(assignment == k))
            for k in range(n_splits)]

def build_regressor(kind):
    if kind == 'lgb_original':
        return lgb.LGBMRegressor(objective='huber', alpha=1., n_estimators=300,
            learning_rate=.05, num_leaves=15, min_child_samples=5,
            subsample=.9, subsample_freq=1, colsample_bytree=.8, reg_lambda=1.,
            random_state=42, n_jobs=1, verbose=-1)
    options = dict(learning_rate=.05, max_bins=64, early_stopping=False, random_state=42)
    if kind == 'hgb_original':
        return HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=5, l2_regularization=1., **options)
    if kind == 'hgb_smooth':
        return HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=7,
            min_samples_leaf=12, l2_regularization=3., **options)
    raise ValueError(kind)

def _fit_single(kind, X, y):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='X does not have valid feature names')
        return build_regressor(kind).fit(X, y)

def fit_regression(kind, X, Y, jobs=8):
    imp = SimpleImputer(strategy='median', keep_empty_features=True).fit(X)
    # LGB原生缺失，其余使用训练中位数。
    Z = X if kind == 'lgb_original' else imp.transform(X)
    if kind == 'extra_trees':
        model = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=3,
            max_features=.7, random_state=42, n_jobs=jobs).fit(Z, Y)
        return dict(kind=kind, imputer=imp, joint=model)
    if kind == 'ridge':
        model = make_pipeline(StandardScaler(), Ridge(alpha=100.)).fit(Z, Y)
        return dict(kind=kind, imputer=imp, joint=model)
    models = Parallel(n_jobs=jobs)(delayed(_fit_single)(kind, Z, Y[:, j]) for j in range(Y.shape[1]))
    return dict(kind=kind, imputer=imp, models=models)

def predict_regression(bundle, X):
    Z = X if bundle['kind'] == 'lgb_original' else bundle['imputer'].transform(X)
    if 'joint' in bundle:
        # Serial tree accumulation fixes the floating-point reduction order at
        # ordinal cutpoints. Training can still use the requested job count.
        if bundle['kind'] == 'extra_trees':
            bundle['joint'].n_jobs = 1
        return bundle['joint'].predict(Z)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='X does not have valid feature names')
        return np.column_stack([m.predict(Z) for m in bundle['models']])

def _fit_ordinal_dim(X, y):
    models = []
    for k in range(1, 7):
        binary = y >= k
        if len(np.unique(binary)) == 1:
            models.append(float(binary[0]))
        else:
            model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05,
                max_leaf_nodes=7, min_samples_leaf=12, l2_regularization=3.,
                max_bins=64, early_stopping=False, random_state=42)
            models.append(model.fit(X, binary))
    return models

def fit_ordinal(X, y, jobs=8):
    imp = SimpleImputer(strategy='median', keep_empty_features=True).fit(X)
    Z = imp.transform(X)
    models = Parallel(n_jobs=jobs)(delayed(_fit_ordinal_dim)(Z, y[:, j]) for j in range(y.shape[1]))
    return dict(imputer=imp, models=models)

def predict_ordinal(bundle, X, decision='median'):
    Z = bundle['imputer'].transform(X)
    expected, median, modal = [], [], []
    for models in bundle['models']:
        raw = np.column_stack([np.full(len(X), m) if isinstance(m, float)
                               else m.predict_proba(Z)[:, 1] for m in models])
        p = np.array([isotonic_regression(row, increasing=False, y_min=0., y_max=1.) for row in raw])
        probs = np.column_stack([1 - p[:, 0], p[:, :-1] - p[:, 1:], p[:, -1]])
        expected.append(p.sum(1))
        median.append((p >= .5).sum(1))
        modal.append(probs.argmax(1))
    expectation = np.column_stack(expected)
    choices = {'median': np.column_stack(median), 'mode': np.column_stack(modal),
               'rounded_mean': np.floor(expectation + .5).astype(int)}
    return expectation, choices[decision].astype(np.int8)

def correlation(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])

def metric_rows(Y, pred, truth_level, pred_level, dims):
    rows = []
    for j, d in enumerate(dims):
        row = dict(target=d, group='Aroma_Flavour' if d.startswith(('A_', 'F_')) else 'Other',
            qwk=float(cohen_kappa_score(truth_level[:, j], pred_level[:, j], labels=list(range(7)), weights='quadratic')),
            ordinal_mae=float(np.mean(abs(truth_level[:, j] - pred_level[:, j]))),
            pm1=float(np.mean(abs(truth_level[:, j] - pred_level[:, j]) <= 1)),
            exact=float(np.mean(truth_level[:, j] == pred_level[:, j])))
        if not np.isfinite(row['qwk']):
            row['qwk'] = 0.
        if pred is not None:
            sst = ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
            row.update(mae=float(np.mean(abs(Y[:, j] - pred[:, j]))),
                rmse=float(np.sqrt(np.mean((Y[:, j] - pred[:, j]) ** 2))),
                r2=float(1 - ((Y[:, j] - pred[:, j]) ** 2).sum() / sst) if sst > 0 else 0.,
                spearman=correlation(Y[:, j], pred[:, j]))
        rows.append(row)
    return pd.DataFrame(rows)

def summarize(rows):
    result = {}
    for name, part in [('all50', rows), ('aroma_flavour30', rows[rows.group == 'Aroma_Flavour'])]:
        result[name] = {col: float(part[col].mean()) for col in part.select_dtypes('number')}
    return result

def cache_token(kind, train, query, salt):
    data = f'{CODE_VERSION}|{file_hash(__file__)}|{kind}|{salt}|{sklearn.__version__}'.encode()
    return hashlib.sha256(data + np.asarray(train, dtype='int64').tobytes() + np.asarray(query, dtype='int64').tobytes()).hexdigest()[:24]

def cached_prediction(kind, X, Y, train, query, cache_dir, jobs, salt):
    path = Path(cache_dir) / (cache_token(kind, train, query, salt) + '.npz')
    if path.exists():
        return np.load(path)['pred']
    started = time.monotonic()
    bundle = fit_regression(kind, X[train], Y[train], jobs)
    pred = predict_regression(bundle, X[query])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pred=pred)
    print(f'  {kind}: train={len(train)} query={len(query)} {time.monotonic()-started:.1f}s', flush=True)
    return pred

def evaluate_fold(X, Y, styles, train, valid, dims, cache_dir, jobs, salt):
    cut = thresholds(Y[train])
    ref_train, ref_valid = levels(Y[train], cut), levels(Y[valid], cut)
    inner = make_folds(styles[train], n_splits=2, seed=SEED + 17)
    all_predictions, inner_predictions = {}, {}
    for kind in BASE_MODELS:
        oof = np.full_like(Y[train], np.nan)
        for it, iv in inner:
            oof[iv] = cached_prediction(kind, X, Y, train[it], train[iv], cache_dir, jobs, salt)
        inner_predictions[kind] = oof
        all_predictions[kind] = cached_prediction(kind, X, Y, train, valid, cache_dir, jobs, salt)
    inner_predictions['original_ensemble'] = .5 * (inner_predictions['lgb_original'] + inner_predictions['hgb_original'])
    all_predictions['original_ensemble'] = .5 * (all_predictions['lgb_original'] + all_predictions['hgb_original'])
    results = {}
    for kind, pred in all_predictions.items():
        dm = distribution_cuts(inner_predictions[kind], ref_train)
        for readout in ('dm', 'direct'):
            grade = levels(pred, dm if readout == 'dm' else cut)
            name = f'{kind}__{readout}'
            results[name] = dict(pred=pred, grade=grade,
                metrics=summarize(metric_rows(Y[valid], pred, ref_valid, grade, dims)))
    # 累积概率分类直接使用训练折分位标签，不使用连续标签逆变换。
    token = cache_token('ordinal', train, valid, salt)
    path = Path(cache_dir) / (token + '.npz')
    if path.exists():
        with np.load(path) as stored:
            ordinal = {k: stored[k] for k in stored.files}
    else:
        started = time.monotonic()
        model = fit_ordinal(X[train], ref_train, jobs)
        ordinal = {}
        for decision in ['median', 'rounded_mean']:
            expectation, grade = predict_ordinal(model, X[valid], decision)
            ordinal[decision] = grade
            ordinal['expectation'] = expectation
        np.savez_compressed(path, **ordinal)
        print(f'  ordinal_hgb: {time.monotonic()-started:.1f}s', flush=True)
    for decision in ['median', 'rounded_mean']:
        name = f'ordinal_hgb__{decision}'
        results[name] = dict(pred=None, grade=ordinal[decision], rank_prediction=ordinal['expectation'],
            metrics=summarize(metric_rows(Y[valid], None, ref_valid, ordinal[decision], dims)))
    med = np.repeat(np.median(Y[train], 0)[None], len(valid), 0)
    grade = levels(med, cut)
    results['median_baseline'] = dict(pred=med, grade=grade,
        metrics=summarize(metric_rows(Y[valid], med, ref_valid, grade, dims)))
    return results, ref_valid

def paired_bootstrap_qwk(Ylevel, candidate, baseline, dims, B=1000):
    """样本为重采样单位，所有目标一起保留；不是独立外部验证。"""
    selected = np.array([d.startswith(('A_', 'F_')) for d in dims])
    rng = np.random.default_rng(SEED + 31)
    y, c, b = Ylevel[:, selected], candidate[:, selected], baseline[:, selected]
    def fast_qwk(truth, pred):
        n, d = truth.shape
        observed = ((truth - pred) ** 2).sum(0)
        expected = np.zeros(d)
        for k in range(7):
            for l in range(7):
                expected += (k-l)**2 * (truth == k).sum(0) * (pred == l).sum(0) / n
        return np.mean(1 - np.divide(observed, expected, out=np.ones(d), where=expected > 0))
    delta = []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        delta.append(fast_qwk(y[idx], c[idx]) - fast_qwk(y[idx], b[idx]))
    return dict(mean_delta=float(np.mean(delta)), ci95=np.quantile(delta, [.025, .975]).tolist(),
                B=B, unit='beer', scope='Aroma/Flavour30')

def run_comparison(args, a, X, Y, feats, dims, audit):
    out = Path(args.output_dir)
    styles = a.tasting_category_fine.to_numpy()
    dev, test = train_test_split(np.arange(len(X)), test_size=.2, stratify=styles, random_state=SEED)
    dev, test = np.sort(dev), np.sort(test)
    folds = make_folds(styles[dev], n_splits=4)
    manifest = a[IDS].copy()
    manifest['split'] = 'locked_test'
    manifest.loc[dev, 'split'] = 'development'
    manifest['development_fold'] = -1
    for k, (_, va) in enumerate(folds):
        manifest.loc[dev[va], 'development_fold'] = k
    manifest.to_csv(out / 'split_manifest.csv', index=False, encoding='utf-8-sig')
    protocol = dict(seed=SEED, n_development=len(dev), n_locked_test=len(test),
        development_folds=4, calibration_inner_folds=2,
        selection_primary='development mean-fold Aroma/Flavour30 QWK',
        selection_tie_rule='within 0.01 QWK: lowest ordinal MAE; then highest pm1; then lexical method name',
        locked_test_policy='selected method and prespecified original ensemble evaluated once; no reselection',
        candidates=CANDIDATES, readouts=['dm', 'direct', 'ordinal median/rounded_mean'],
        candidate_hyperparameters='fixed in source; no test tuning',
        grades='training quantile >= convention; tied values not split',
        source_hashes=audit['hashes'], code_sha256=file_hash(__file__))
    save_json(out / 'protocol_before_comparison.json', protocol)
    rows, grade_arrays, pred_arrays, truth = [], {}, {}, np.zeros_like(Y[dev], dtype=np.int8)
    salt = json.dumps(audit['hashes'], sort_keys=True)
    for k, (tr, va) in enumerate(folds):
        print(f'[compare] dev fold {k+1}/4 train={len(tr)} valid={len(va)}', flush=True)
        results, true_grade = evaluate_fold(X, Y, styles, dev[tr], dev[va], dims, out/'cache', args.jobs, salt)
        truth[va] = true_grade
        for name, value in results.items():
            grade_arrays.setdefault(name, np.zeros_like(Y[dev], dtype=np.int8))[va] = value['grade']
            if value['pred'] is not None:
                pred_arrays.setdefault(name, np.full_like(Y[dev], np.nan))[va] = value['pred']
            for scope, metrics in value['metrics'].items():
                rows.append(dict(method=name, fold=k, scope=scope, **metrics))
        pd.DataFrame(rows).to_csv(out/'development_fold_metrics.csv', index=False, encoding='utf-8-sig')
    fold_table = pd.DataFrame(rows)
    summary = fold_table.groupby(['method', 'scope']).mean(numeric_only=True).drop(columns='fold').reset_index()
    summary.to_csv(out/'development_comparison.csv', index=False, encoding='utf-8-sig')
    primary = summary[(summary.scope == 'aroma_flavour30') & (summary.method != 'median_baseline')].copy()
    near_best = primary[primary.qwk >= primary.qwk.max() - .01].copy()
    chosen = near_best.sort_values(['ordinal_mae', 'pm1', 'method'], ascending=[True, False, True]).iloc[0].method
    # 锁定选择后才访问留出结果，完成后禁止根据该结果更换选择。
    selection = dict(selected_method=chosen, chosen_on='development only',
        primary_qwk=float(primary.loc[primary.method == chosen, 'qwk'].iloc[0]),
        best_qwk=float(primary.qwk.max()), tie_candidates=near_best.method.tolist())
    save_json(out/'selected_method.json', selection)
    np.savez_compressed(out/'development_oof.npz', indices=dev, truth=truth,
        **{f'grade_{k}':v for k,v in grade_arrays.items()}, **{f'continuous_{k}':v for k,v in pred_arrays.items()})
    print(f'[selection locked] {chosen}', flush=True)
    test_results = {}
    for method in dict.fromkeys([chosen, 'original_ensemble__dm']):
        bundle = train_selected(method, X[dev], Y[dev], styles[dev], args.jobs, dims)
        prediction, grade = predict_selected(bundle, X[test])
        ygrade = levels(Y[test], thresholds(Y[dev]))
        metrics = summarize(metric_rows(Y[test], prediction, ygrade, grade, dims))
        test_results[method] = dict(metrics=metrics)
        export_predictions(out/f'locked_test_{method}.csv', a.iloc[test], dims, prediction, grade, Y[test], ygrade)
        np.savez_compressed(out/f'locked_test_{method}.npz', grade=grade, truth=ygrade,
                            continuous=prediction if prediction is not None else np.empty((0,)))
    selected_data = np.load(out/f'locked_test_{chosen}.npz')
    base_data = np.load(out/'locked_test_original_ensemble__dm.npz')
    test_results['paired_qwk_difference'] = paired_bootstrap_qwk(selected_data['truth'], selected_data['grade'], base_data['grade'], dims)
    save_json(out/'locked_test_results.json', test_results)
    # 全量折外结果用于250个已知样本的交付；最终模型留作新样本调用。
    return selection

def train_selected(method, X, Y, styles, jobs, dims):
    kind, readout = method.split('__')
    cut = thresholds(Y)
    if kind == 'ordinal_hgb':
        return dict(method=method, ordinal=fit_ordinal(X, levels(Y, cut), jobs), target_thresholds=cut, dims=dims)
    parts = ['lgb_original', 'hgb_original'] if kind == 'original_ensemble' else [kind]
    calibration = None
    if readout == 'dm':
        inner = make_folds(styles, n_splits=2, seed=SEED+17)
        inner_pred = np.zeros_like(Y)
        for tr, va in inner:
            predictions = []
            for part in parts:
                fitted = fit_regression(part, X[tr], Y[tr], jobs)
                predictions.append(predict_regression(fitted, X[va]))
            inner_pred[va] = np.mean(predictions, axis=0)
        calibration = distribution_cuts(inner_pred, levels(Y, cut))
    models = [fit_regression(part, X, Y, jobs) for part in parts]
    return dict(method=method, regressors=models, target_thresholds=cut,
                readout_thresholds=calibration if readout == 'dm' else cut, dims=dims)

def predict_selected(bundle, X):
    kind, readout = bundle['method'].split('__')
    if kind == 'ordinal_hgb':
        _, grade = predict_ordinal(bundle['ordinal'], X, readout)
        return None, grade
    pred = np.mean([predict_regression(m, X) for m in bundle['regressors']], axis=0)
    return pred, levels(pred, bundle['readout_thresholds'])

def export_predictions(path, ids, dims, pred, grade, truth=None, true_grade=None):
    frame = ids[IDS].reset_index(drop=True).copy()
    columns = {}
    for j, d in enumerate(dims):
        columns[f'grade__{d}'] = grade[:, j]
        if pred is not None:
            columns[f'continuous__{d}'] = pred[:, j]
        if truth is not None:
            columns[f'true_continuous__{d}'] = truth[:, j]
        if true_grade is not None:
            columns[f'true_grade__{d}'] = true_grade[:, j]
    pd.concat([frame, pd.DataFrame(columns)], axis=1).to_csv(path, index=False, encoding='utf-8-sig')

def finalize(args, selection, a, X, Y, feats, dims):
    out = Path(args.output_dir)
    method = selection['selected_method']
    styles = a.tasting_category_fine.to_numpy()
    folds = make_folds(styles, n_splits=5, seed=SEED+101)
    oof_grade = np.zeros_like(Y, dtype=np.int8)
    oof_cont = None if method.startswith('ordinal_hgb') else np.full_like(Y, np.nan)
    true_grade = np.zeros_like(oof_grade)
    fold_id = np.full(len(X), -1)
    robustness = []
    for k, (tr, va) in enumerate(folds):
        print(f'[final OOF] {k+1}/5 {method}', flush=True)
        # Always refit official OOF; never silently reuse a previous run.
        bundle = train_selected(method, X[tr], Y[tr], styles[tr], args.jobs, dims)
        pred, grade = predict_selected(bundle, X[va])
        oof_grade[va] = grade
        true_grade[va] = levels(Y[va], thresholds(Y[tr]))
        fold_id[va] = k
        if pred is not None:
            oof_cont[va] = pred
        # 同一均匀随机矩阵产生嵌套遮蔽，模型之间也可复用同种子。
        uniform = np.random.default_rng(SEED+k).random(X[va].shape)
        for rho in [0., .0013, .01, .1, .2, .3]:
            Z = X[va].copy()
            Z[uniform < rho] = np.nan
            pc, pg = predict_selected(bundle, Z)
            metrics = summarize(metric_rows(Y[va], pc, true_grade[va], pg, dims))
            robustness.append(dict(fold=k, extra_mask_fraction=rho, n_samples=len(va),
                                   **metrics['aroma_flavour30']))
    export_predictions(out/'problem1_oof_predictions.csv', a, dims, oof_cont, oof_grade, Y, true_grade)
    for group, mask in [('all50', np.ones(len(dims), bool)),
                        ('aroma_flavour30', np.array([d.startswith(('A_', 'F_')) for d in dims]))]:
        frame = a[IDS].copy()
        frame['fold'] = fold_id
        frame = pd.concat([frame, pd.DataFrame(oof_grade[:, mask], columns=np.array(dims)[mask])], axis=1)
        frame.to_csv(out/f'problem1_scores_oof_{group}.csv', index=False, encoding='utf-8-sig')
    per_dim = metric_rows(Y, oof_cont, true_grade, oof_grade, dims)
    per_dim.to_csv(out/'final_oof_per_target_metrics.csv', index=False, encoding='utf-8-sig')
    save_json(out/'final_oof_metrics_post_selection.json', dict(metrics=summarize(per_dim),
        warning='全数据OOF在选模之后生成，不能视为独立确认；此前开发与留出比较见随包参考实验；本次固定方法复现不重新选模',
        grade_meaning='training-fold relative quantile grades', method=method))
    pd.DataFrame(robustness).to_csv(out/'missingness_stress_test.csv', index=False, encoding='utf-8-sig')
    print('[final fit] training model for new samples', flush=True)
    bundle = train_selected(method, X, Y, styles, args.jobs, dims)
    bundle.update(features=feats, dims=dims, code_version=CODE_VERSION,
        score_meaning='relative_quantile_grade_not_original_intensity',
        input_scale='1.csv native mixed transformed features; do not log all columns again',
        versions=versions())
    (out/'problem1_final_model.pkl').write_bytes(pickle.dumps(bundle, protocol=5))
    pred_full, grade_full = predict_selected(bundle, X)
    export_predictions(out/'problem1_fullfit_diagnostic_NOT_VALIDATION.csv', a, dims, pred_full, grade_full)
    checks = dict(n_rows=len(a), n_targets=len(dims), integer_grades=bool(np.issubdtype(oof_grade.dtype, np.integer)),
        in_range=bool(oof_grade.min() >= 0 and oof_grade.max() <= 6), unique_beer_ids=bool(a.beer_id.is_unique),
        all_samples_have_fold=bool((fold_id >= 0).all()), model_roundtrip_checked=False)
    restored = pickle.loads((out/'problem1_final_model.pkl').read_bytes())
    pc, pg = predict_selected(restored, X[:8])
    checks['model_roundtrip_checked'] = bool(np.array_equal(pg, grade_full[:8]) and
        (pc is None or np.allclose(pc, pred_full[:8])))
    if not all(checks[k] for k in ['integer_grades','in_range','unique_beer_ids','all_samples_have_fold','model_roundtrip_checked']):
        raise AssertionError(checks)
    save_json(out/'final_output_checks.json', checks)
    save_json(out/'environment_versions.json', versions())

def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scikit_learn=sklearn.__version__, scipy=scipy.__version__, lightgbm=lgb.__version__)

def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=root/'data')
    ap.add_argument('--output-dir', type=Path, default=root/'结果'/'q1')
    ap.add_argument('--stage', choices=['audit','compare','finalize','all'], default='finalize')
    ap.add_argument('--jobs', type=int, default=8)
    args = ap.parse_args()
    a, X, Y, feats, dims, audit = load_data(args.data_dir, args.output_dir)
    if args.stage == 'audit':
        print(json.dumps(audit, ensure_ascii=False, indent=2)); return
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if args.stage in ['compare','all']:
            selection = run_comparison(args, a, X, Y, feats, dims, audit)
        else:
            selection = {'selected_method': 'extra_trees__dm'}
            save_json(args.output_dir/'selected_method.json', selection)
        if args.stage in ['finalize','all']:
            finalize(args, selection, a, X, Y, feats, dims)
    print('[done] outputs:', args.output_dir, flush=True)

if __name__ == '__main__':
    main()
