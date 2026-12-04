"""数据接口：按名称对齐，保留长条码、负值与缺失；不从测试数据拟合统计量。"""
from pathlib import Path
import csv
from decimal import Decimal
import hashlib
import json
import numpy as np
import pandas as pd

IDS = ['beer', 'beer_id', 'tasting_category_fine']


def read_csv(path):
    path = Path(path)
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            with path.open(encoding=encoding, newline='') as stream:
                header = next(csv.reader(stream), [])
            if len(header) != len(set(header)):
                raise ValueError(f'{path.name}: duplicate column names / 列名重复')
            return pd.read_csv(path, encoding=encoding,
                               dtype={c: str for c in IDS})
        except UnicodeDecodeError:
            continue
    raise ValueError(f'{path.name}: expected UTF-8 or GB18030 CSV')


def numeric(frame, columns, *, labels=False):
    values = frame[list(columns)].apply(pd.to_numeric, errors='raise').to_numpy(float)
    if np.isinf(values).any() or (labels and not np.isfinite(values).all()):
        raise ValueError('特征不能含正负无穷；训练标签不能缺失或为无穷。')
    return values


def load_training(data_dir):
    """1.csv/4.csv one-to-one by beer; 4.csv rounded IDs checked, never used as key."""
    data_dir = Path(data_dir)
    a, b = read_csv(data_dir/'1.csv'), read_csv(data_dir/'4.csv')
    for frame in (a, b):
        if any(c not in frame for c in IDS):
            raise ValueError(f'训练文件须含 {IDS}')
        if frame.empty or frame[IDS].isna().any().any() or not frame.beer.is_unique:
            raise ValueError('训练数据为空，或样本标识/风格缺失、beer重复。')
    if not a.beer_id.is_unique or set(a.beer) != set(b.beer):
        raise ValueError('化学数据条码重复，或化学/感官样本集合不一致。')
    b = b.set_index('beer').loc[a.beer].reset_index()
    if not a.tasting_category_fine.equals(b.tasting_category_fine):
        raise ValueError('按beer连接后风格不一致。')
    for exact, rounded in zip(a.beer_id, b.beer_id):
        x, z = Decimal(exact), Decimal(rounded)
        if not x.is_finite() or not z.is_finite():
            raise ValueError('训练条码格式错误。')
        if abs(x-z) > Decimal(10) ** z.as_tuple().exponent / 2:
            raise ValueError('训练条码差异超出4.csv的记录精度。')
    features = [c for c in a if c not in IDS]
    dims = [c for c in b if c not in IDS]
    x, y = numeric(a, features), numeric(b, dims, labels=True)
    if len(a) < 10 or not dims or not features or np.isnan(x).all(0).any():
        raise ValueError('训练样本过少、无特征/标签，或存在整列缺失特征。')
    return a, x, y, features, dims


def load_prediction(input_path, features):
    """ID required; beer/style optional metadata. No fit, fill or quantile estimation here."""
    frame = read_csv(input_path)
    if frame.empty:
        raise ValueError('预测文件为空。')
    if 'beer_id' not in frame or frame.beer_id.isna().any() or not frame.beer_id.is_unique:
        raise ValueError('预测文件须含非空、唯一的beer_id列（以文本保存长条码）。')
    missing = [c for c in features if c not in frame]
    if missing:
        raise ValueError(f'缺少模型要求的特征列 / missing feature columns: {missing}。允许单元缺失，不允许静默补造整列。')
    return frame, numeric(frame, features)


def load_official_graph(matrix_path, mapping_path, features):
    mapping = pd.read_csv(mapping_path, encoding='utf-8-sig')
    if not mapping.feature_column.is_unique:
        raise ValueError('特征映射表重复。')
    verified = mapping.name_verified.astype(str).str.lower().isin(['true', '1'])
    if not verified.all() or not set(features).issubset(mapping.feature_column):
        raise ValueError('存在未核实的特征与矩阵名称映射。')
    labels = mapping.set_index('feature_column').loc[features, 'matrix_label'].tolist()
    rframe = pd.read_csv(matrix_path, index_col=0)
    if not rframe.index.is_unique or not rframe.columns.is_unique or len(set(labels)) != len(labels):
        raise ValueError('相关矩阵或映射标签重复。')
    r = rframe.loc[labels, labels].to_numpy(float)
    if (not np.isfinite(r).all() or not np.allclose(r, r.T, atol=1e-10)
            or not np.allclose(np.diag(r), 1) or np.max(np.abs(r)) > 1.000001):
        raise ValueError('相关矩阵不满足有限、对称、单位对角线条件。')
    return r


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
