"""Staged, resumable Phase 3 runner. Outputs are restricted to research/phase3."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
STAGES=['prepare','diagnostics','lodo','migration','train','freeze','evaluate','report']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stages',nargs='*',default=STAGES)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args(); out=HERE/'smoke' if args.smoke else HERE
    if not set(args.stages)<=set(STAGES): p.error('Unknown stage')
    os.environ.setdefault('MPLCONFIGDIR',str(out/'work/matplotlib'))
    os.environ.setdefault('MPLBACKEND','Agg')
    for d in ('results','figures','work','artifacts','source_bias','lodo','protocol_invariant','data_interventions','calibration','thresholds','configs'):
        (out/d).mkdir(parents=True,exist_ok=True)
    from data import prepare
    from integrity import cached_inputs
    for stage in args.stages:
        start=time.time();print('Starting',stage,flush=True)
        if stage!='prepare': cached_inputs(out)
        if stage=='prepare':
            prepare(out,args.smoke)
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
        else:
            from publication import publish
            publish(out,args.smoke)
        with (out/'results/stages.jsonl').open('a') as f:
            f.write(json.dumps(dict(stage=stage,seeds=args.seeds,smoke=args.smoke,seconds=time.time()-start))+'\n')
if __name__=='__main__': main()
