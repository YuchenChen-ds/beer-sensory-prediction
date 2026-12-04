"""第二问正式方案：官方共表达图 + |Pearson| Top-3 + 完整筛选器bootstrap。"""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import networkx as nx
from utils import load_training, load_official_graph, sha256, save_json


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

SEED=20261026
EXCLUDED={'color.EBC.','pH','kcalperc','protein.g.L.','betaglucan.mg.L.','bitterness',
    'GFS','unfermentables','esters_sum','aroma_hops_sum','acids_sum','sulfur_sum'}

def score_matrices(xraw,y,methods):
    if methods!=['pearson']: raise ValueError('提交版采用固定Pearson筛选器。')
    xc,_=fill_fit(xraw)
    xz=(xc-xc.mean(0))/(xc.std(0)+1e-12)
    yz=(y-y.mean(0))/(y.std(0)+1e-12)
    return {'pearson':np.abs(xz.T@yz)/len(xc)},{},{}

def selection(scores,method,pool,r,modules):
    if method!='pearson': raise ValueError(method)
    importance=scores['pearson'][pool]
    return np.array([pool[np.argsort(-importance[:,j],kind='stable')[:3]]
        for j in range(importance.shape[1])])

def run(data_dir, output_dir, bootstrap=500):
    if bootstrap < 1:
        raise ValueError('bootstrap须为正整数。')
    data_dir, out = Path(data_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame, x, y, feats, dims = load_training(data_dir)
    official = load_official_graph(data_dir/'2.csv', data_dir/'feature_mapping.csv', feats)
    pools = {'all231': np.arange(len(feats)),
             'analytes219': np.array([i for i, f in enumerate(feats) if f not in EXCLUDED])}
    if min(map(len, pools.values())) < 3:
        raise ValueError('候选因素不足3项。')
    with threadpool_limits(limits=1, user_api='blas'):
        scores, _, _ = score_matrices(x, y, ['pearson'])
        filled, medians = fill_fit(x)
        signed = correlations(filled, y)
        modules, edges, communities = graph_info(official)
        refs = {p: selection(scores, 'pearson', universe, official, modules) for p, universe in pools.items()}
        counts = {p: np.zeros((len(dims), len(feats)), dtype=int) for p in pools}
        jaccards = {p: np.zeros(len(dims)) for p in pools}
        module_recall={p:np.zeros(len(dims)) for p in pools}
        module_jaccard={p:np.zeros(len(dims)) for p in pools}
        for b in range(bootstrap):
            idx = np.random.default_rng(SEED+10000+b).integers(0, len(x), size=len(x))
            # 每次重新估计填补中位数、相关系数、Top-3；不是只重采样固定的重要性。
            bs, _, _ = score_matrices(x[idx], y[idx], ['pearson'])
            for pool, universe in pools.items():
                selected = selection(bs, 'pearson', universe, official, modules)
                for j in range(len(dims)):
                    counts[pool][j, selected[j]] += 1
                    a, z = set(refs[pool][j]), set(selected[j])
                    jaccards[pool][j] += len(a & z)/len(a | z)/bootstrap
                    am,zm=set(modules[list(a)]),set(modules[list(z)])
                    module_recall[pool][j]+=len(am&zm)/len(am)/bootstrap
                    module_jaccard[pool][j]+=len(am&zm)/len(am|zm)/bootstrap
            if (b+1) % 100 == 0:
                print(f'[Q2] bootstrap {b+1}/{bootstrap}', flush=True)
    summary = {}
    for pool, universe in pools.items():
        folder = out if pool == 'all231' else out/'analytes219'
        folder.mkdir(exist_ok=True)
        rows, detail, alternatives = [], [], []
        if not np.all(counts[pool].sum(1) == 3*bootstrap):
            raise AssertionError('bootstrap计数错误。')
        for j, dim in enumerate(dims):
            top = refs[pool][j]
            freq = counts[pool][j, top]/bootstrap
            rows.append({'sensory_dimension': dim,
                **{f'top{k+1}_compound': feats[f] for k, f in enumerate(top)},
                'stability_freq_top3': float(freq.mean())})
            for k, f in enumerate(top):
                detail.append({'dimension': dim, 'rank': k+1, 'compound': feats[f],
                    'pearson_signed': float(signed[f, j]),
                    'bootstrap_selection_frequency': float(freq[k]),
                    'monte_carlo_se': float(np.sqrt(freq[k]*(1-freq[k])/bootstrap)),
                    'bootstrap_jaccard_with_full_top3': float(jaccards[pool][j]),
                    'official_2csv_module': int(modules[f]),
                    'bootstrap_module_recall':float(module_recall[pool][j]),
                    'bootstrap_module_jaccard':float(module_jaccard[pool][j])})
            for k, f in enumerate(universe[np.argsort(-counts[pool][j, universe], kind='stable')[:10]]):
                alternatives.append({'dimension': dim, 'frequency_rank': k+1, 'compound': feats[f],
                    'frequency': float(counts[pool][j, f]/bootstrap), 'in_full_top3': bool(f in top),
                    'official_2csv_module':int(modules[f])})
        pd.DataFrame(rows).to_csv(folder/'problem2_top3_key_compounds.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(detail).to_csv(folder/'top3_evidence.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(alternatives).to_csv(folder/'top10_bootstrap_alternatives.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame([dict(dimension=d,factor_frequency=float(np.mean(counts[pool][j,refs[pool][j]]/bootstrap)),
            factor_jaccard=float(jaccards[pool][j]),module_recall=float(module_recall[pool][j]),
            module_jaccard=float(module_jaccard[pool][j]),n_reference_modules=len(set(modules[refs[pool][j]])))
            for j,d in enumerate(dims)]).to_csv(folder/'factor_vs_module_stability.csv',index=False,encoding='utf-8-sig')
        summary[pool] = dict(n_candidates=len(universe), mean_selected_frequency=float(np.mean([r['stability_freq_top3'] for r in rows])),
                             mean_jaccard=float(jaccards[pool].mean()),
                             mean_module_recall=float(module_recall[pool].mean()),
                             mean_module_jaccard=float(module_jaccard[pool].mean()))
    pd.DataFrame({'feature': feats, 'module': modules, 'training_median': medians}).to_csv(
        out/'graph_nodes.csv', index=False, encoding='utf-8-sig')
    edge_rows = [{'source': feats[a], 'target': feats[b], 'correlation': float(official[a,b]),
                  'weight': float(abs(official[a,b]))}
                 for a,b in zip(*np.where(np.triu(np.abs(official)>=.6, 1)))]
    pd.DataFrame(edge_rows, columns=['source','target','correlation','weight']).to_csv(
        out/'graph_edges.csv', index=False, encoding='utf-8-sig')
    save_json(out/'verification.json', dict(method='pearson', bootstrap_B=bootstrap, seed=SEED,
        n_samples=len(x), n_features=len(feats), n_targets=len(dims), summaries=summary,
        official_graph=dict(nodes=len(feats), edges=edges, modules=communities),
        graph_role='interpretation only; Pearson selector does not deduplicate by graph',
        not_independent_validation=True, scope='association, not causation; bootstrap conditional on fixed method',
        source_hashes={p: sha256(data_dir/p) for p in ['1.csv','2.csv','4.csv','feature_mapping.csv']}))
    return out/'problem2_top3_key_compounds.csv'

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent.parent/'data')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent.parent/'结果'/'q2')
    parser.add_argument('--bootstrap',type=int,default=500)
    args=parser.parse_args();run(args.data_dir,args.output_dir,args.bootstrap)
