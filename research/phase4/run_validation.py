"""Release aggregates from a separately authorized, sealed offline evaluation packet."""
import argparse
import json
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from custody import HERE, PACKET, SPEC, instant, locked, packet_bytes, prepare, require
from frozen import load, predict, verify_files
from common import digest, read_json
from data import invariant, parse
from statistics4 import compare, targets, metrics, interval, paired_rates
from custody import hash_order


def protocol_pairs(frame,bundle,cutoff):
    seen={}
    original=[]
    for r in frame.itertuples():
        if r.scheme not in ('http','https'): continue
        # Preserve explicit port spelling, path, query and fragment in this comparison.
        if '://' not in r.url: continue
        other=r.url.split('://',1)[1]
        month=instant(r.observed_at).strftime('%Y-%m')
        seen.setdefault((month,other),{})[r.scheme]=r.url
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


def evaluate_seal(directory,seal_sha,plan_sha,registry_sha,now):
    start=time.perf_counter()
    seal=json.loads(locked(directory/'seal.json',seal_sha))
    require(seal['state']=='sealed' and instant(seal['sealed_at'])<=now,'Unsealed or future packet')
    names={'plan.json','registry.json','registry_receipt.json','reviews.csv','packet.csv'}
    require(set(seal['files'])==names and seal['files']['plan.json']==plan_sha and seal['files']['registry.json']==registry_sha,
            'Seal differs from externally registered plan or frames')
    for name in names: locked(directory/name,seal['files'][name])
    plan=read_json(directory/'plan.json')
    require(seal['version']==plan['version'] and digest(HERE/'FROZEN_MODEL_MANIFEST.json')==seal['model_manifest_sha256'],
            'Unregistered dataset or evaluation release')
    frame,receipt=prepare(directory,plan_sha,registry_sha,instant(seal['sealed_at']),True)
    require(packet_bytes(frame)==locked(directory/'packet.csv',seal['files']['packet.csv']) and receipt==seal['summary'],
            'Packet or custody receipt does not reproduce')
    for name in names: locked(directory/name,seal['files'][name])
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
    return dict(study='independent_case_control',version=plan['version'],seal_sha256=seal_sha,qa=receipt,
                results=outputs,seconds=time.perf_counter()-start,language=platform.python_version(),
                platform=platform.platform(),peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                timing=dict(rows=len(frame),**timing))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    for name in ('plan','registry','seal'): p.add_argument('--'+name+'-sha256',required=True)
    p.add_argument('--log',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    now=datetime.now(timezone.utc)
    event=dict(invoked_at=now.isoformat(),seal_sha256=args.seal_sha256,plan_sha256=args.plan_sha256,
               registry_sha256=args.registry_sha256,model_manifest_sha256=digest(HERE/'FROZEN_MODEL_MANIFEST.json'))
    def log(status,**extra):
        with args.log.open('a') as stream: stream.write(json.dumps(dict(event,status=status,**extra))+'\n')
    log('started')
    try:
        result=evaluate_seal(args.directory,args.seal_sha256,args.plan_sha256,args.registry_sha256,now)
        encoded=json.dumps(result,indent=2,allow_nan=False)
        with args.output.open('x') as stream: stream.write(encoded+'\n')
    except Exception as exc:
        log('failed',error_type=type(exc).__name__)
        raise
    log('completed',output_sha256=digest(args.output))

if __name__=='__main__': main()
