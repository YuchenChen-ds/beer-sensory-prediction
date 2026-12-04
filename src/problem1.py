"""第一问最终提交模型：训练侧中位数、多输出ExtraTrees、内层OOF分布匹配。"""
from __future__ import annotations
import argparse, hashlib, json, os, pickle, platform
from decimal import Decimal
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score
SEED=20261026
CODE_VERSION='q1-final-submission-20261028'
IDS=['beer','beer_id','tasting_category_fine']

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

def train_selected(method, X, Y, styles, jobs, dims):
    if method != 'extra_trees__dm':
        raise ValueError('提交版只训练固定的extra_trees__dm；历史方法比较见结果/方法对比。')
    kind, readout = method.split('__')
    cut = thresholds(Y)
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


def fit_regression(kind, X, Y, jobs=4):
    if kind!='extra_trees': raise ValueError(kind)
    imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(X)
    model=ExtraTreesRegressor(n_estimators=400,min_samples_leaf=3,max_features=.7,
        random_state=42,n_jobs=jobs).fit(imputer.transform(X),Y)
    return dict(kind=kind,imputer=imputer,joint=model)

def predict_regression(bundle, X):
    bundle['joint'].n_jobs=1  # 固定树累加顺序，避免等级切点处的浮点归约差异。
    return bundle['joint'].predict(bundle['imputer'].transform(X))

def versions():
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        scikit_learn=sklearn.__version__,scipy=scipy.__version__)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent.parent/'data')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent.parent/'结果'/'q1')
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    a,x,y,features,dims,_=load_data(args.data_dir,args.output_dir)
    finalize(args,{'selected_method':'extra_trees__dm'},a,x,y,features,dims)
