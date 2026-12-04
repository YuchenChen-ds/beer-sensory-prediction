
import argparse
from pathlib import Path
import pickle
import tempfile
import numpy as np
import pandas as pd
from predict_q1 import predict_file
from utils import read_csv, load_prediction, save_json
from problem1 import predict_selected

ROOT = Path(__file__).resolve().parent.parent


def verify(results, data_dir, reference=None):
    results, data_dir = Path(results), Path(data_dir)
    model_path = results/'q1'/'problem1_final_model.pkl'
    with model_path.open('rb') as stream:
        model = pickle.load(stream)
    scores = read_csv(results/'problem1_sensory_scores.csv')
    compounds = read_csv(data_dir/'1.csv')
    dims, features = model['dims'], model['features']
    grade = scores[dims].to_numpy(float)
    assert len(scores) == len(compounds) and scores.beer_id.tolist() == compounds.beer_id.tolist()
    assert np.isin(grade, np.arange(7)).all()
    q2 = pd.read_csv(results/'q2'/'problem2_top3_key_compounds.csv')
    assert q2.sensory_dimension.tolist() == dims
    for row in q2.itertuples():
        top = [getattr(row, f'top{k}_compound') for k in range(1,4)]
        assert len(set(top)) == 3 and set(top).issubset(features)
    checks = dict(score_shape=list(grade.shape), all_grades_in_0_to_6=True,
                  q2_each_dimension_has_3_distinct_features=True)
    test_root = results/'verification'
    test_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='input_contract_', dir=test_root) as temp:
        temp = Path(temp)
        # 仿新数据：变更ID、不提供感官标签、不提供风格和beer；注入缺失、保留负值。
        new = compounds[['beer_id']+features].iloc[:9].copy()
        new['beer_id'] = [f'90000000000000000{i}' for i in range(len(new))]
        new.loc[new.index[0], features[:4]] = np.nan
        p = temp/'unlabelled.csv'
        new.to_csv(p, index=False, encoding='utf-8-sig')
        pc, pg = predict_file(model_path, p, temp/'base')
        # 乱序列、额外标签列均不进入预测；与其他样本一起预测不改变逐条结果。
        shuffled = new[list(reversed(new.columns))].copy()
        shuffled[dims[0]] = 1e9
        sp = temp/'shuffled.csv'
        shuffled.to_csv(sp, index=False, encoding='utf-8-sig')
        sc, sg = predict_file(model_path, sp, temp/'shuffled')
        assert np.allclose(pc, sc, atol=1e-12) and np.array_equal(pg, sg)
        _, x = load_prediction(p, features)
        single = [predict_selected(model, x[i:i+1]) for i in range(len(x))]
        assert np.allclose(pc, np.vstack([v[0] for v in single]), atol=1e-12)
        assert np.array_equal(pg, np.vstack([v[1] for v in single]))
        exported = read_csv(temp/'base'/'problem1_sensory_scores.csv')
        assert exported.beer_id.tolist() == new.beer_id.tolist()
        assert list(exported) == ['beer_id']+dims
        rejection = []
        cases = {
            'missing_feature': new.drop(columns=features[0]),
            'duplicate_id': pd.concat([new.iloc[:1], new.iloc[:1]], ignore_index=True),
            'infinite_feature': new.assign(**{features[0]:np.inf}),
            'nonnumeric_feature': new.assign(**{features[0]:'invalid'}),
        }
        for label, bad in cases.items():
            path = temp/(label+'.csv')
            bad.to_csv(path, index=False, encoding='utf-8-sig')
            try:
                load_prediction(path, features)
            except ValueError:
                rejection.append(label)
            else:
                raise AssertionError(f'{label} should have been rejected')
        checks.update(unlabelled_prediction=True, optional_style_and_beer=True,
            feature_order_invariance=True, ignores_extra_target_column=True,
            batch_single_invariance=True, long_id_text_roundtrip=True,
            invalid_inputs_rejected=rejection, model_reloaded=True)
    if reference:
        reference = Path(reference)
        old = read_csv(reference/'第一问'/'problem1_sensory_scores_oof.csv')
        assert old.beer_id.tolist() == scores.beer_id.tolist()
        assert np.array_equal(old[dims].to_numpy(), grade)
        checks['q1_matches_confirmed_grades_exactly'] = int(grade.size)
        for pool in ('all231','analytes219'):
            old_folder = reference/'第二问' if pool == 'all231' else reference/'第二问'/'单项因素补充_219项'
            new_folder = results/'q2' if pool == 'all231' else results/'q2'/'analytes219'
            old_table = pd.read_csv(old_folder/'problem2_top3_key_compounds.csv')
            new_table = pd.read_csv(new_folder/'problem2_top3_key_compounds.csv')
            names = ['sensory_dimension']+[f'top{k}_compound' for k in range(1,4)]
            assert old_table[names].equals(new_table[names])
            assert np.allclose(old_table.stability_freq_top3, new_table.stability_freq_top3, atol=1e-12)
            old_e = pd.read_csv(old_folder/'top3_evidence.csv')
            new_e = pd.read_csv(new_folder/'top3_evidence.csv')
            assert old_e[['dimension','rank','compound']].equals(new_e[['dimension','rank','compound']])
            assert np.allclose(old_e['pearson_signed'], new_e['pearson_signed'], atol=1e-12)
            assert np.allclose(old_e['frequency'], new_e['bootstrap_selection_frequency'], atol=1e-12)
            old_stability = pd.read_csv(old_folder/'stability_per_dimension.csv').set_index('dimension')
            new_jaccard = new_e.groupby('dimension', sort=False).bootstrap_jaccard_with_full_top3.first()
            assert np.allclose(old_stability.loc[dims, 'jaccard_full_top3'], new_jaccard.loc[dims], atol=1e-12)
            checks[f'q2_{pool}_matches_confirmed_top3_and_bootstrap'] = True
    checks['passed'] = True
    checks['scope'] = '接口测试与已确认结果复现；不代表老师隐藏集得分'
    save_json(test_root/'verification_report.json', checks)
    print(checks, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=ROOT/'结果')
    ap.add_argument('--data-dir', type=Path, default=ROOT/'data')
    ap.add_argument('--reference', type=Path)
    args = ap.parse_args()
    verify(args.results, args.data_dir, args.reference)
