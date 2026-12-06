"""Staged, resumable Phase 3 runner. Outputs are restricted to research/phase3."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
STAGES=['prepare','migration','diagnostics','lodo','train','freeze','evaluate','supplement','transfer','selection-audit','qa','report']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stages',nargs='*',default=STAGES)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args(); out=HERE/'smoke' if args.smoke else HERE
    if args.stages==['all']: args.stages=STAGES
    if not set(args.stages)<=set(STAGES): p.error('Unknown stage')
    os.environ.setdefault('XDG_CACHE_HOME',str(out/'work'))
    os.environ.setdefault('MPLCONFIGDIR',str(out/'work/matplotlib'))
    os.environ.setdefault('MPLBACKEND','Agg')
    for d in ('results','figures','work','artifacts','source_bias','lodo','protocol_invariant','data_interventions','calibration','thresholds','configs'):
        (out/d).mkdir(parents=True,exist_ok=True)
    from data import prepare
    from integrity import cached_inputs
    for stage in args.stages:
        start=time.time();print('Starting',stage,flush=True)
        if stage not in ('prepare','report'): cached_inputs(out)
        if stage=='prepare':
            if args.smoke:
                from smoke_data import prepare_smoke
                prepare_smoke(out)
            else:
                prepare(out)
            cached_inputs(out,record=True)
        elif stage=='migration':
            from migration import migrate
            migrate(out,args.smoke)
        elif stage=='diagnostics':
            from diagnostics import diagnostics
            diagnostics(out,args.smoke)
        elif stage in ('train','freeze','lodo'):
            import experiments
            getattr(experiments,stage)(out,args.seeds,args.smoke)
        elif stage=='evaluate':
            from external import evaluate
            evaluate(out,args.seeds,args.smoke)
        elif stage=='supplement':
            from supplement import supplement
            supplement(out,args.seeds,args.smoke)
        elif stage=='transfer':
            from transfer import transfer
            transfer(out,args.seeds,args.smoke)
        elif stage=='selection-audit':
            from selection_audit import audit_selection
            audit_selection(out,args.seeds)
        elif stage=='qa':
            from verify import verify
            verify(out)
        else:
            from publication import publish
            publish(out,args.smoke)
        with (out/'results/stages.jsonl').open('a') as f:
            f.write(json.dumps(dict(stage=stage,seeds=args.seeds,smoke=args.smoke,seconds=time.time()-start))+'\n')
if __name__=='__main__': main()
