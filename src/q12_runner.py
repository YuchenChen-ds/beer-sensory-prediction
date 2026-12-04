"""前两问统一提交入口。默认复现；指定--input则预测新数据。第三问由main.py统一调度。"""
from pathlib import Path
import argparse
import os
import pickle
import shutil
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key, '1')

import pandas as pd
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
import problem1 as q1
from predict_q1 import predict_file
from utils import load_training, save_json, sha256

ROOT = Path(__file__).resolve().parent.parent


def train_only(data_dir, model_path, jobs):
    a, x, y, features, dims = load_training(data_dir)
    bundle = q1.train_selected('extra_trees__dm', x, y, a.tasting_category_fine.to_numpy(), jobs, dims)
    bundle.update(features=features, dims=dims, code_version=q1.CODE_VERSION,
        score_meaning='relative_quantile_grade_not_original_intensity', versions=q1.versions(),
        source_hashes={p:sha256(Path(data_dir)/p) for p in ['1.csv','4.csv']})
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(pickle.dumps(bundle, protocol=5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=ROOT/'data', help='训练数据目录，默认随包数据目录')
    ap.add_argument('--output-dir', type=Path, default=None)
    ap.add_argument('--mode', choices=['reproduce','train','predict'], default=None)
    ap.add_argument('--task', choices=['all','q1','q2'], default='all')
    ap.add_argument('--input', type=Path, help='老师的新化学CSV；不需要感官标签')
    ap.add_argument('--model', type=Path, help='已有本项目Q1模型；predict时可指定')
    ap.add_argument('--q2-result', type=Path, help='predict时复用的训练集Top-3表')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--bootstrap', type=int, default=500)
    args = ap.parse_args()
    mode = args.mode or ('predict' if args.input else 'reproduce')
    if args.jobs < 1 or args.bootstrap < 1:
        ap.error('--jobs和--bootstrap须为正整数。')
    if (mode == 'predict') != bool(args.input):
        ap.error('predict模式须指定--input；--input仅供predict模式。')
    if mode != 'predict' and (args.model or args.q2_result):
        ap.error('--model与--q2-result仅用于predict模式。')
    out = (args.output_dir or ROOT/'结果'/('new_data' if mode == 'predict' else '')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    outputs = []
    with threadpool_limits(limits=1, user_api='blas'):
        if mode == 'predict':
            if args.task in ('all','q1'):
                model = args.model or ROOT/'结果'/'q1'/'problem1_final_model.pkl'
                if not model.exists():
                    if args.model:
                        raise FileNotFoundError(f'指定模型不存在: {model}')
                    print('[Q1] 未发现默认模型，先用随包训练数据训练；不使用新数据标签。', flush=True)
                    train_only(args.data_dir, model, args.jobs)
                predict_file(model, args.input, out)
                outputs.append('problem1_sensory_scores.csv')
            if args.task in ('all','q2'):
                source = args.q2_result or ROOT/'结果'/'q2'/'problem2_top3_key_compounds.csv'
                if not source.exists():
                    if args.q2_result:
                        raise FileNotFoundError(f'指定Top-3表不存在: {source}')
                    import problem2
                    source = problem2.run(args.data_dir, ROOT/'结果'/'q2', args.bootstrap)
                dest = out/'problem2_top3_key_compounds.csv'
                if source.resolve() != dest.resolve():
                    shutil.copy2(source, dest)
                outputs.append(dest.name)
        else:
            if args.task in ('all','q1'):
                print(f'[Q1] {mode}: 已确认ExtraTrees+DM', flush=True)
                if mode == 'reproduce':
                    a, x, y, features, dims, audit = q1.load_data(args.data_dir, out/'q1')
                    q1.save_json(out/'q1'/'selected_method.json', {'selected_method':'extra_trees__dm', 'status':'fixed before this reproduction'})
                    q1.finalize(SimpleNamespace(output_dir=out/'q1', data_dir=args.data_dir, jobs=args.jobs),
                                {'selected_method':'extra_trees__dm'}, a, x, y, features, dims)
                    scores = pd.read_csv(out/'q1'/'problem1_scores_oof_all50.csv', dtype={'beer_id':str})
                    scores[['beer_id']+dims].to_csv(out/'problem1_sensory_scores.csv', index=False, encoding='utf-8-sig')
                    outputs.append('problem1_sensory_scores.csv')
                else:
                    train_only(args.data_dir, out/'q1'/'problem1_final_model.pkl', args.jobs)
            if args.task in ('all','q2'):
                import problem2
                source = problem2.run(args.data_dir, out/'q2', args.bootstrap)
                shutil.copy2(source, out/source.name)
                outputs.append(source.name)
    save_json(out/'run_manifest.json', dict(mode=mode, task=args.task, seconds=time.monotonic()-started,
        outputs=outputs, grades='training-defined relative 0–6 grades',
        q2_in_predict='training-derived fixed associations; no test pseudo-labels used',
        versions=q1.versions(), source_sha256=sha256(__file__)))
    print(f'[完成] {time.monotonic()-started:.1f}秒；输出: {out}', flush=True)


if __name__ == '__main__':
    main()
