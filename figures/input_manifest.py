"""Record the actual in-appendix inputs used for this rendering."""
from pathlib import Path
import json,hashlib
LOGICAL=['raw/1.csv', 'raw/4.csv', 'q1/problem1_oof_predictions.csv', 'q1/final_oof_per_target_metrics.csv', 'q1/final_oof_metrics_post_selection.json', 'q1/missingness_stress_test.csv', 'q2/graph_nodes.csv', 'q2/graph_edges.csv', 'q2/top3_evidence.csv', 'q2/top10_bootstrap_alternatives.csv', 'q2/factor_vs_module_stability.csv', 'q2/analytes219/factor_vs_module_stability.csv', 'q3/final/generated_individual_spectra.csv', 'q3/final/generated_individual_portraits.csv', 'q3/final/style_portrait_mean.csv', 'q3/final/transfer_selected_spectra.csv', 'q3/final/transfer_selected_portraits.csv', 'q3/final/transfer_all_methods_per_source.csv', 'q3/final/transfer_constraint_details.csv', 'q3/final/generation_per_style_distance_audit.csv', 'q3/final/generation_fullfit_diagnostics_NOT_HOLDOUT.csv', 'comparison/q1_development.csv', 'comparison/q2_methods.csv', 'comparison/q1_holdout.json', 'comparison/q3_generation_development.csv', 'comparison/q3_generation_holdout.csv', 'comparison/q3_generation_interval.json']
def capture():
    from plot_common import ROOT,source
    rows=[dict(logical=k,file=str(source(k).relative_to(ROOT.parent)).replace('\\','/'),sha256=hashlib.sha256(source(k).read_bytes()).hexdigest()) for k in LOGICAL]
    (ROOT/'data_sources.json').write_text(json.dumps(dict(inputs=rows),ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':capture()
