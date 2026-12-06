"""Release aggregates from a separately authorized, sealed offline evaluation packet."""
import argparse
import json
import platform
import re
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from handoff import HERE, read_handoff
from frozen import load, predict, verify_files
from common import digest, read_json
from data import invariant
from statistics4 import compare, targets, metrics, interval, paired_rates
from statistics4 import SPEC, hash_order


def protocol_pairs(frame,bundle,cutoff):
    seen={}
    original=[]
    for r in frame.itertuples():
        if r.scheme not in ('http','https'): continue
        # Only an explicit outer scheme can be replaced. Keep the entire original
        # authority (including ports), path, query and fragment for exact pairing.
        match = re.match(r'^(https?)://([^/?#\\]+)(.*)$', r.url, flags=re.IGNORECASE)
        if not match or match[1].lower() != r.scheme:
            continue
        other = match[2] + match[3]
        seen.setdefault((r.utc_month, other), {})[r.scheme] = r.url
        original.append((r.url,('https' if r.scheme=='http' else 'http')+'://'+other))
    captured=[(v['http'],v['https']) for v in seen.values() if len(v)==2]
    def measure(pairs):
        if not pairs: return dict(pairs=0,measurement=None)
        left,right=zip(*pairs)
        p,a,d,_,_=predict(left,bundle)
        q,b,e,_,_=predict(right,bundle)
        return dict(pairs=len(pairs),equal_candidate_vectors=sum(invariant(u)==invariant(v) for u,v in pairs),
                    candidate_flips=int(((p>=cutoff)!=(q>=cutoff)).sum()),ensemble_flips=int((d!=e).sum()),
                    candidate_mean_abs_score_delta=float(np.abs(q-p).mean()),ensemble_mean_abs_score_delta=float(np.abs(b-a).mean()))
    return dict(observed_http_to_https=measure(captured),synthetic_switch_no_label_inference=measure(original))


def sensitivity(frame,prob,native_score,dec,threshold):
    output={}
    first=frame.assign(order=frame.key.map(hash_order)).sort_values('order').drop_duplicates('domain').index
    for name,ids,y in [('one_per_domain',first,frame.loc[first,'y'].to_numpy())]+[
            (col,frame.index[frame[col].isin(['adjudicated_benign','verified_phishing'])],
             (frame.loc[frame[col].isin(['adjudicated_benign','verified_phishing']),col]=='verified_phishing').to_numpy(int))
            for col in ('first_label','second_label')]:
        if len(ids)==0:
            output[name]=dict(rows=0);continue
        a=metrics(y,native_score[ids],dec[ids])
        b=metrics(y,prob[ids],prob[ids]>=threshold)
        draws=paired_rates(frame.domain.iloc[ids],y,dec[ids],prob[ids]>=threshold)
        output[name]=dict(rows=len(ids),ensemble=a,candidate=b,delta_recall_ci=interval(draws[:,4]),delta_fpr_ci=interval(draws[:,5]))
    return output


def evaluate_seal(directory, seal_sha, plan_sha, registry_sha, now, signers, custodian):
    start = time.perf_counter()
    frame, seal = read_handoff(directory, seal_sha, plan_sha, registry_sha, now, signers, custodian)
    config=verify_files(read_json(HERE/'FROZEN_MODEL_MANIFEST.json'))
    bundle=load()
    prob,score,dec,_,timing=predict(frame.url,bundle)
    outputs={}
    for rule in config['cutoffs']:
        primary=rule['budget']==SPEC['primary_budget']
        result=compare(frame,prob,score,dec,rule['t'],primary)
        if primary:
            result['decision']=targets(result['groups'])
            result['sensitivity']=sensitivity(frame,prob,score,dec,rule['t'])
            result['protocol_pairs']=protocol_pairs(frame,bundle,rule['t'])
        outputs[str(rule['budget'])]=dict(cutoff=rule['t'],**result)
    return dict(study='independent_case_control',version=seal['version'],seal_sha256=seal_sha,qa=seal['summary'],
                results=outputs,seconds=time.perf_counter()-start,language=platform.python_version(),
                platform=platform.platform(),peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                timing=dict(rows=len(frame),**timing))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    for name in ('plan','registry','seal'): p.add_argument('--'+name+'-sha256',required=True)
    p.add_argument('--log',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allowed-signers', type=Path, required=True)
    p.add_argument('--custodian', required=True)
    args=p.parse_args()
    now=datetime.now(timezone.utc)
    event=dict(invoked_at=now.isoformat(),seal_sha256=args.seal_sha256,plan_sha256=args.plan_sha256,
               registry_sha256=args.registry_sha256,model_manifest_sha256=digest(HERE/'FROZEN_MODEL_MANIFEST.json'))
    def log(status,**extra):
        with args.log.open('a') as stream: stream.write(json.dumps(dict(event,status=status,**extra))+'\n')
    log('started')
    try:
        result=evaluate_seal(args.directory,args.seal_sha256,args.plan_sha256,args.registry_sha256,now,args.allowed_signers,args.custodian)
        encoded=json.dumps(result,indent=2,allow_nan=False)
        with args.output.open('x') as stream: stream.write(encoded+'\n')
    except Exception as exc:
        log('failed',error_type=type(exc).__name__)
        raise
    log('completed',output_sha256=digest(args.output))

if __name__=='__main__': main()
