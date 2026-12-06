"""Recalculate selection statistics at the original operating points without refitting."""
import numpy as np
import pandas as pd
from data import matrix, pool, read_json
from external import check_freeze, load_xgb
from operating import apply, rank_key, robustness


def audit_selection(out, seeds):
    lock = check_freeze(out, seeds)
    data, arrays = pool(out)
    rows = []
    for seed in seeds:
        indices = np.load(out/'results'/f'partition-{seed}.npz')['select']
        part = data.iloc[indices]
        rules = read_json(out/'thresholds'/f'rules-{seed}.json')
        archived = pd.read_csv(out/'thresholds'/f'selection-{seed}.csv', float_precision='round_trip')
        by_rule = archived.set_index(['model','policy','budget'])
        for name, rule in rules.items():
            model = load_xgb(out/'artifacts'/f'{name}-{seed}.ubj')
            raw = model.predict_proba(matrix(arrays,rule['rep'])[indices])[:,1]
            method = rule['chosen_calibration']
            scores = apply(raw,method,rule['calibrators'][method])
            for cutoff in rule['cutoffs']:
                budget, policy, threshold = cutoff['budget'], cutoff['policy'], cutoff['t']
                old = by_rule.loc[name,policy,budget]
                if old.t != threshold:
                    raise ValueError('Selection audit found a cutoff different from the freeze')
                metrics = robustness(part,scores,threshold,budget)
                rows.append(dict(seed=seed, model=name, policy=policy, budget=budget, t=threshold,
                                 bytes=int(old.bytes), archived_worst_recall=old.worst_recall, **metrics))
    table = pd.DataFrame(rows)
    for _, group in table.groupby(['seed','budget']):
        original = group.assign(worst_recall=group.archived_worst_recall)
        for column, values in [('original_rank', original), ('corrected_rank', group)]:
            order = sorted(values.index, key=lambda i: rank_key(values.loc[i]))
            table.loc[order,column] = np.arange(1,len(order)+1)
    primary = table.query("seed == 42 and budget == 0.05 and corrected_rank == 1").iloc[0]
    if (primary.model, primary.policy) != (lock['model'], lock['policy']):
        raise ValueError('Corrected validation ranking disagrees with the registered candidate')
    table[['original_rank','corrected_rank']] = table[['original_rank','corrected_rank']].astype(int)
    table.to_csv(out/'thresholds/selection_audit.csv', index=False)
