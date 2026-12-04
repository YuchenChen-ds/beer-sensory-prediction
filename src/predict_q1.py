import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from problem1 import predict_selected
from utils import IDS, load_prediction, save_json, sha256

ROOT = Path(__file__).resolve().parent.parent


def predict_file(model_path, input_path, output_dir):
    # 模型由本项目训练；只加载来源可信的本项目pickle文件。
    with Path(model_path).open('rb') as stream:
        model = pickle.load(stream)
    if model.get('method') != 'extra_trees__dm':
        raise ValueError('提交版预测入口要求已确认的extra_trees__dm模型。')
    frame, x = load_prediction(input_path, model['features'])
    pred, grade = predict_selected(model, x)
    if not np.isfinite(pred).all() or not np.isin(grade, np.arange(7)).all():
        raise AssertionError('模型输出含无穷或非法等级。')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dims = model['dims']
    # 标准提交格式与旧代码保持一致：beer_id + 感官维度。
    ids = frame[['beer_id']].reset_index(drop=True)
    scores = pd.concat([ids, pd.DataFrame(grade, columns=dims)], axis=1)
    for filename in ('problem1_sensory_scores.csv', 'problem1_new_scores.csv'):
        scores.to_csv(out/filename, index=False, encoding='utf-8-sig')
    mask = [d for d in dims if d.startswith(('A_', 'F_'))]
    scores[['beer_id']+mask].to_csv(out/'problem1_scores_aroma_flavour30.csv', index=False, encoding='utf-8-sig')
    metadata = frame[[c for c in IDS if c in frame]].reset_index(drop=True)
    pd.concat([metadata, pd.DataFrame(pred, columns=[f'continuous__{d}' for d in dims]),
               pd.DataFrame(grade, columns=[f'grade__{d}' for d in dims])], axis=1).to_csv(
                   out/'problem1_new_predictions.csv', index=False, encoding='utf-8-sig')
    save_json(out/'prediction_manifest.json', dict(
        rows=len(frame), features=len(model['features']), targets=len(dims),
        input_sha256=sha256(input_path), model_sha256=sha256(model_path),
        method=model['method'], preserves_row_order=True,
        fit_on_test_data=False, grades='训练集定义的0–6相对等级，不是原始绝对强度'))
    return pred, grade


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, default=ROOT/'结果'/'q1'/'problem1_final_model.pkl')
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, default=ROOT/'结果'/'new_data')
    args = ap.parse_args()
    predict_file(args.model, args.input, args.output_dir)
    print('预测完成:', args.output_dir, flush=True)


if __name__ == '__main__':
    main()
