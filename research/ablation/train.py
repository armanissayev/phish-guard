import time
import resource

import numpy as np
from xgboost import XGBClassifier

from common import (BUDGETS, EXTENDED, LEGACY, ROOT, ablation_split, digest, indices_digest,
                    isolation_groups, load_data, read_json, write_json)
from models import freeze


def train(out, seeds, smoke=False):
    cfg = read_json(ROOT/'research/configs/ablation.json')
    manifest = read_json(out/'reproducibility/manifest.json')
    meta, x = load_data(out, 'pool')
    recorded = meta.domain.to_numpy()
    canonical = isolation_groups(meta.url, recorded)
    y = meta.y.to_numpy(dtype='int8')
    for seed in seeds:
        tr, va, groups = ablation_split(recorded, canonical, seed)
        _, inv, counts = np.unique(groups[tr], return_inverse=True, return_counts=True)
        weights = (1 / np.sqrt(counts[inv])).astype('float32')
        weights /= weights.mean()
        for name in 'ABCDE':
            spec = cfg[name]
            cols = {'original': LEGACY, 'extended': EXTENDED,
                    'without_is_https': [c for c in EXTENDED if c != 'is_https']}[spec['features']]
            path = out/'artifacts'/f'{name}-{seed}.ubj'
            info = path.with_suffix('.json')
            params = dict(cfg['parameters'])
            if smoke:
                params['n_estimators'] = 8
            run = dict(config=name, split_seed=seed, columns=cols, parameters=params, weighted=spec['weighted'],
                       pool_sha256=manifest['cohorts']['pool']['ordered_membership_sha256'])
            if seed != 42:
                run.update(domain_grouping='canonical web authority v1', train_indices_sha256=indices_digest(tr),
                           validation_indices_sha256=indices_digest(va))
            if info.exists() and path.exists():
                saved = read_json(info)
                if saved['run'] == run and digest(path) == saved['sha256']:
                    continue
                raise ValueError(f'Existing different run at {path}. Choose another output directory.')
            print('Fitting', name, seed, flush=True)
            train_x = x[cols].iloc[tr]
            val_x = x[cols].iloc[va]
            model = XGBClassifier(**params)
            start = time.perf_counter()
            model.fit(train_x, y[tr], sample_weight=weights if spec['weighted'] else None,
                      eval_set=[(val_x, y[va])], verbose=False)
            elapsed = time.perf_counter() - start
            scores = model.predict_proba(val_x)[:, 1]
            thresholds = {str(b): freeze(y[va], scores, b) for b in BUDGETS}
            model.get_booster().set_attr(phishguard_threshold=repr(thresholds['0.05']))
            path.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(path)
            write_json(info, {'run': run, 'thresholds': thresholds, 'fit_seconds': elapsed,
                       'process_maxrss_native': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       'trees': model.get_booster().num_boosted_rounds(), 'best_iteration': model.best_iteration,
                       'validation_aucpr_best': float(model.best_score), 'bytes': path.stat().st_size, 'sha256': digest(path)})
            del train_x, val_x, model
