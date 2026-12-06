"""Run from the repository root. Every dataset is inert stored text."""
import argparse
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
STAGES = ['prepare', 'audit', 'distributions', 'train', 'evaluate', 'interpret', 'protocol', 'qa', 'report']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stages', nargs='*', metavar='STAGE', help=', '.join(['all', *STAGES]))
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2026])
    p.add_argument('--snapshot', action='store_true', help='use the compact archived 2026 cohorts and captures')
    p.add_argument('--inputs', type=Path, default=BASE/'inputs')
    p.add_argument('--out', type=Path)
    p.add_argument('--smoke', action='store_true', help='small training and benchmark samples; isolated outputs')
    args = p.parse_args()
    args.stages = args.stages or ['all']
    if not set(args.stages) <= {'all', *STAGES}:
        p.error('Unknown experiment stage')
    out = (args.out or (BASE/'smoke' if args.smoke else BASE)).resolve()
    if args.smoke and out == BASE:
        p.error('Use a separate output directory for smoke results')
    if out in (BASE.parent, BASE.parent/'backend') or (BASE.parent/'backend') in out.parents:
        p.error('Choose a research output directory')
    if os.environ.get('PYTHONHASHSEED') != '42':
        os.environ['PYTHONHASHSEED'] = '42'
        os.execv(sys.executable, [sys.executable, '-B', *sys.argv])
    os.environ.setdefault('XDG_CACHE_HOME', str(out/'cache'))
    os.environ.setdefault('MPLCONFIGDIR', str(out/'cache'/'matplotlib'))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from common import read_json
    existing = out/'reproducibility'/'manifest.json'
    if existing.exists() and read_json(existing)['smoke'] != args.smoke:
        p.error('Smoke and full experiments require separate output directories')
    seeds = list(dict.fromkeys([42, *args.seeds]))
    if args.smoke and args.seeds == [42, 123, 2026]:
        seeds = [42]
    for directory in ('reproducibility', 'cache', 'results', 'artifacts', 'interpretability',
                      'protocol_sensitivity', 'ablation'):
        (out/directory).mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        if 'all' not in args.stages and stage not in args.stages:
            continue
        print(f'Running {stage}', flush=True)
        if stage == 'prepare':
            from prepare import prepare
            prepare(out, args.inputs, args.smoke, seeds, args.snapshot)
        elif stage == 'audit':
            from audit import audit
            audit(out)
            from reproducibility.detail import details
            details(out, args.inputs)
        elif stage == 'distributions':
            from distributions import distributions
            distributions(out, args.smoke)
        elif stage == 'train':
            from ablation.train import train
            train(out, seeds, args.smoke)
        elif stage == 'evaluate':
            from evaluation import evaluate
            evaluate(out, seeds, args.smoke)
        elif stage == 'interpret':
            from explanations import interpret
            interpret(out, args.smoke)
        elif stage == 'protocol':
            from protocol import protocol, protocol_probe
            protocol(out, args.inputs, args.smoke, args.snapshot)
            protocol_probe(out, args.smoke)
        elif stage == 'qa':
            from quality import verify
            verify(out)
        else:
            from reports import report
            report(out)


if __name__ == '__main__':
    main()
