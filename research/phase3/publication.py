"""Generate Phase 3 results and reports from the sealed artifacts and measured tables."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import HERE,REPS,INV,read_json,write_json

T5_DEVIATION = ('T5 is exploratory. The preregistration specified cluster-resampling bands. '
                'The implementation used analytic cluster-sandwich and effective-sample-size Wilson bounds '
                'with a Bonferroni correction. The table reports the cutoffs actually frozen.')


def table(headers,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [headers,['---']*len(headers),*rows])
def pct(x):
    return f'{100*x:.2f}%' if pd.notna(x) else '—'
def num(x):
    return f'{x:.3f}' if pd.notna(x) else '—'
def save(path,title,body):
    path.write_text('# '+title+'\n\n'+body.strip()+'\n')

def publish(out,smoke):
    lock=read_json(out/'configs/freeze.json');name=lock['model'];pol=lock['policy']
    get=lambda path:pd.read_csv(out/(path+'.csv'))
    if smoke:
        m=get('results/development')
        save(out/'SMOKE.md','Phase 3 smoke verification',f'The reduced run produced {len(m):,} external metric rows using its own freeze. Full-data findings are reported separately.')
        return
    population=lock['population']; dev=get('results/development'); latency=get('results/latency').set_index('model')
    smoke_population=read_json(out/'lodo/smoke/population.json')
    internal=get('results/selection_environments');se=get('thresholds/selection_history');lodo=get('lodo/metrics')
    flips=get('protocol_invariant/pairs');ci=get('results/paired_intervals');diag=get('source_bias/classifier')
    mining=read_json(out/'data_interventions/mining.json');spl=read_json(out/'results/migration_split.json')
    timings=pd.read_json(out/'results/stages.jsonl',lines=True);qa=read_json(out/'results/qa.json')
    rules=read_json(out/'thresholds/rules-42.json');primary=dev[(dev.seed==42)&dev.cohort.isin(['phresh','expanded11'])]
    def metric(c,k,policy,group='all',seed=42):
        g=dev[(dev.seed==seed)&(dev.cohort==c)&(dev.model==k)&(dev.policy==policy)&(dev.group==group)]
        if policy!='native':g=g[g.budget==.05]
        return g.iloc[0]
    def interval(c,left,right,metric):
        r=ci[(ci.group=='all')&(ci.cohort==c)&(ci.left==left)&(ci.right==right)].iloc[0]
        return f"{100*r[metric+'_delta']:+.2f} [{100*r[metric+'_low']:+.2f}, {100*r[metric+'_high']:+.2f}]"
    def variant(k,policy,label):
        a,b=[metric(c,k,policy) for c in ('phresh','expanded11')]
        rc=rules.get(k,{})
        g=internal[(internal.seed==42)&(internal.model==k)&(internal.policy==policy)&internal.env.str.startswith('source')]
        w=g[g.tp+g.fn>=25].recall.min();wf=g[g.negative_domains>=25].fpr.max()
        hist=k.startswith('P2-')
        rep=rc.get('rep',({'A':'original','B':'extended','C':'original','D':'extended','E':'no_flag'}.get(k[-1],'original') if hist else 'original'))
        inter=k if k not in REPS else ('domain' if k in 'CDF' else 'uniform')
        if hist:inter='historical domain' if k[-1] in 'CDE' else 'historical uniform'
        if k in ('ensemble','XGBoost'):inter='historical unknown'
        ff=flips[(flips.model==k)&(flips.policy==policy)&(flips.kind=='crawl')].flip.item()
        return dict(identifier=label,model=k,representation=rep,intervention=inter,calibration=rc.get('chosen_calibration','raw'),
            policy=policy,phresh_recall=a.recall,phresh_fpr=a.fpr,nov_recall=b.recall,nov_fpr=b.fpr,
            phresh_http=metric('phresh',k,policy,'http').fpr,phresh_https=metric('phresh',k,policy,'https').fpr,
            nov_http=metric('expanded11',k,policy,'http').fpr,nov_https=metric('expanded11',k,policy,'https').fpr,
            worst_internal_source_recall=w,worst_internal_source_fpr=wf,flip=ff,phresh_ap=a.ap,nov_ap=b.ap,
            batch_us=latency.at[k,'batch_us'],end_to_end_us=latency.at[k,'end_to_end_us'],bytes=int(latency.at[k,'bytes']))
    variants=[(k,'T1','P3-'+k) for k in rules]
    variants += [(k,'native',k) for k in ('ensemble','XGBoost')]+[(f'P2-{k}','P2-T1','P2-'+k) for k in 'ABCDE']
    robust=se[se.policy.isin(['T3','T4','T5'])].iloc[0]
    for k,policy in [(name,pol),(robust.model,robust.policy),(name,'T5')]:
        if not any(v[:2]==(k,policy) for v in variants):variants.append((k,policy,'P3-'+k+' '+policy))
    comp=pd.DataFrame([variant(*v) for v in variants])
    held=lodo.query("design=='lodo' and cohort=='held_source' and group=='all' and budget==.05")[['model','recall','fpr']].copy()
    transfer=get('lodo/selected_transfer')
    selected_hold=transfer[transfer.budget==.05]
    held=pd.concat([held,selected_hold[['model','recall','fpr']]])
    for index,row in comp.iterrows():
        subset=held[held.model==row.model] if row.policy=='T1' else held.iloc[:0]
        comp.at[index,'worst_held_source_recall']=subset.recall.min()
        comp.at[index,'worst_held_source_fpr']=subset.fpr.max()
    comp.to_csv(out/'results/model_comparison.csv',index=False)
    header=['Model','Features / intervention','Calibration / rule','Phresh recall / FPR','Nov recall / FPR','Phresh HTTP / HTTPS FPR','Nov HTTP / HTTPS FPR','Worst internal source R / FPR','Worst held source R / FPR','Pair flips','AP Phresh / Nov','µs/row / KiB']
    def paired(a,b):return pct(a)+' / '+pct(b)
    compare=table(header,[[r.identifier,r.representation+' / '+r.intervention,r.calibration+' / '+r.policy,paired(r.phresh_recall,r.phresh_fpr),
        paired(r.nov_recall,r.nov_fpr),paired(r.phresh_http,r.phresh_https),paired(r.nov_http,r.nov_https),
        paired(r.worst_internal_source_recall,r.worst_internal_source_fpr),paired(r.worst_held_source_recall,r.worst_held_source_fpr),pct(r.flip),num(r.phresh_ap)+' / '+num(r.nov_ap),
        f'{r.batch_us:.1f} / {r.bytes/1024:.0f}'] for r in comp.itertuples()])
    # Separate single-source transfer from the worst internal source in the comparison table.
    l=lodo.query("group=='all' and budget==.05")
    ltable=table(['Held file','Fit rows','P3-F held-source recall / FPR','Ordinary recall / FPR','Same-source ordinary recall / FPR'],
        [[s,int(g.fit_rows.iloc[0]),*[paired(g[g.cohort==c].recall.item(),g[g.cohort==c].fpr.item()) for c in ('held_source','ordinary_selection','same_source_selection')]]
         for s,g in l[l.model=='F'].groupby('source')])
    p,n=[metric(c,name,pol) for c in ('phresh','expanded11')]
    pn,nn=[metric(c,'ensemble','native') for c in ('phresh','expanded11')]
    contrast=table(['Cohort','Native recall / FPR','Candidate recall / FPR','Δ recall, pp [95% CI]','Δ FPR, pp [95% CI]'],
         [[c,paired(b.recall,b.fpr),paired(a.recall,a.fpr),interval(c,'ensemble/native',name+'/'+pol,'recall'),interval(c,'ensemble/native',name+'/'+pol,'fpr')]
          for c,b,a in [('phresh',pn,p),('expanded11',nn,n)]])
    sizes=get('source_bias/sources');all_src=sizes[sizes.label=='all'];src_text=table(['Source','Unique retained rows','Domains','Phishing','HTTP','HTTPS','Schemeless'],
        [[r.source,f'{r.n:,}',f'{r.domains:,}',pct(r.prevalent_phishing),pct(r.http),pct(r.https),pct(r.schemeless)] for r in all_src.itertuples()])
    bias=table(['Target population','Feature set','Diagnostic','Macro-F1','Balanced accuracy'],[[r.task,r.rep,r.method,num(r.macro_f1),num(r.balanced_accuracy)] for r in diag.itertuples() if r.task=='all' or r.method in ('random','XGB') and r.rep in ('prior','extended','invariant')])
    normalize=f"""The four files contain {population['rows']:,} retained canonical keys from {population['domains']:,} groups. {population['multi_source']:,} keys occur in multiple files. {population['global_conflicts']} conflicting global keys were removed. A four-bit membership mask preserves all sources before conflicting labels are removed; the raw domain inventory still includes their domains.

Phase 2 kept historical seed-42 grouping and weights for its byte-identical candidate. For seeds 123 and 2026 it already merged backslash host aliases. On the original retained pool the corrected seed-42 grouping changed {spl['old_weight_groups']:,} groups to {spl['new_weight_groups']:,}. GroupShuffleSplit samples from sorted distinct groups, so eliminating one group moved {spl['moved_rows']:,} rows and changed validation size from {spl['old_validation']:,} to {spl['new_validation']:,}. All five historical configurations were refitted at the original full budget. The later Phase 3 experiments use the new four-source union and the same canonical policy at every seed.

Original score strings are retained. Identity strips surrounding whitespace, interprets backslashes as web separators, permits HTTP, HTTPS and schemeless authorities, lowercases and IDNA-encodes hosts, drops fragments and default ports, and standardizes empty paths. Absolute and schemeless keys remain distinct but share domain groups. Scoring excludes unsupported schemes, invalid ports and malformed authorities. The independent exclusion pass retains their recoverable domains and scans all raw rows in smoke and full mode. Across the four files it found {qa['raw_source_domains']:,} distinct domains. The bundled ICANN suffix list and hostname fallback match Phase 2. The local per-row membership cache and committed integer partition arrays are bound to the ordered-key and membership fingerprints.

[Population](results/population.json) · [Per-source cleaning](results/cleaning.csv) · [Migration split](results/migration_split.json) · [Corrected internal baselines](results/migration.csv) · [Corrected development baselines](results/migration_development.csv) · [Historical measurements](../results/ablation_metrics.csv)"""
    save(out/'NORMALIZATION_AUDIT.md','Canonical identity and baseline migration',normalize)
    save(out/'SOURCE_BIAS.md','Source identity in URL features',f"""Counts include each multi-source key in each contributing file. The diagnostic excludes those ambiguous keys. Each task uses a domain-held-out selection partition and a training-only scaler. Random predictions draw from training source frequencies. Dataset 3 has no benign class. Dataset 2 has very few exclusively attributable observations; its per-source precision and recall are correspondingly uncertain.

{src_text}

{bias}

Source classification remains possible within phishing and benign labels. This establishes an association between features and collection identity. Phishing-model reliance requires additional intervention evidence. Comparisons use training decile edges, two open-ended tail bins, base-two Jensen–Shannon divergence and Wasserstein distances in original feature units. URL-level sampling can overweight large domains.

![Source prediction](figures/source.png)

[Raw source counts](source_bias/raw_source_counts.csv) · [Confusion counts and per-source precision/recall](source_bias/confusion.csv) · [Coefficient magnitudes and tree gain](source_bias/importance.csv) · [Feature profiles](source_bias/profiles.csv) · [Per-source correlations](source_bias/correlations.csv) · [Character frequencies](source_bias/character_frequencies.csv) · [Source divergences](source_bias/divergence.csv) · [Development drift](source_bias/development_divergence.csv)""")
    audits = get('lodo/overlap').set_index('source')
    save(out/'LODO_EVALUATION.md','Transfer to a held-out collection',f"""All four corrected folds excluded the recoverable domains of every row in the raw held file from fitting, early stopping, calibration, threshold selection and model selection. The smoke fits use the same full-file exclusions. Both held-source and same-source reference scores use the first spelling recorded in that source for each canonical key. For source 4 this changed {audits.at[4,'held_spelling_changes']} held-out spellings and {audits.at[4,'reference_spelling_changes']} reference spellings. Shared records remain eligible for testing and lose all training routes. Fit sizes match the ordinary reference. The same-source ordinary column restricts that reference's independent selection partition to the named source. The held-source test and reference have different domain samples. The differences describe source transfer rather than an isolated causal effect of source identity.

The smoke preparation pass found {smoke_population['global_conflicts']} conflicting canonical URLs across all four raw files. Of these, {smoke_population['sampled_conflicts_excluded']} occurred at a smoke sampling position. After quarantine, {smoke_population['rows']:,} URLs entered the smoke pool. [Smoke population and input fingerprints](lodo/smoke/population.json)

{ltable}

Each fold used six controlled configurations, uncalibrated scores, three validation-only cutoffs and seed 42. An exploratory follow-up repeated the already frozen source-weighted recipe in all four folds with fold-local Platt fitting and threshold selection. Its worst held-source recall was {pct(selected_hold.recall.min())} and its highest estimable held-source FPR was {pct(selected_hold.fpr.max())}. These post-freeze results played no role in candidate selection. [Selected-recipe transfer](lodo/selected_transfer.csv) The source-4 purge left {audits.at[4,'retained_fit']:,} fitting rows. Its FPR was especially sensitive to source exclusion. Source 3 measures phishing recall. With positives only, AP is trivially one and precision is one whenever an alert is issued. FPR and ROC-AUC are undefined. Across-file ranges describe four collections, not a confidence interval over future sources.

![Transfer](figures/lodo.png)

[All configurations, subgroups and budgets](lodo/metrics.csv) · [Overlap removals](lodo/overlap.csv) · [Split receipts](lodo/splits.csv) · [Smoke overlap audit](lodo/smoke/overlap.csv) · [Smoke transfer results](lodo/smoke/metrics.csv)""")
    probe=get('protocol_invariant/probe')
    invprobe=probe[probe.rep=='invariant'].iloc[0]; flagprobe=probe[probe.rep=='no_flag'].iloc[0]
    save(out/'PROTOCOL_INVARIANT_FEATURES.md','Scheme-independent URL features',f"""The extractor parses the authority, path and query consistently for schemeless and explicit web URLs. It drops the scheme and fragment and preserves explicit port presence and numeric value, even for 80 and 443. Thus changing only the scheme keeps the entire vector fixed. Host, path, query, structural counts and string statistics retain legitimate correlations. Entropies are in bits; keyword and brand indicators use the fixed lists in the extractor. The digit ratio divides by at least one letter. Userinfo contributes a presence flag.

The {len(INV)} columns, in frozen order, are {', '.join(INV)}. Missing schemes use authority parsing. Invalid records follow the audited exclusion policy. Legacy representations retain their earlier parsing behavior.

A standardized logistic diagnostic predicted observed HTTPS on {int(invprobe.n):,} held-out explicitly schemed URLs with AUC {invprobe.auc:.3f} for invariant features and {flagprobe.auc:.3f} for the no-flag features. These correlations coexist with exact equality under paired scheme replacement. The property test exercises 1,200 seeded host/path/port/query/fragment combinations. Capture pairs can differ in served content. Synthetic flips measure classifier response to strings only.

[Protocol diagnostic](protocol_invariant/probe.csv) · [Synthetic and capture flip rates and score changes](protocol_invariant/pairs.csv) · [Feature extraction and inference times](results/latency.csv) · [Implementation](data.py)""")
    iq=comp[comp.model.isin(['E','F','source','joint','balance','subsample','size_control','mined','combined_source']) & (comp.policy=='T1')]
    its=table(['Fit','Phresh recall / FPR','November recall / FPR','Fit ESS'],[[r.model,paired(r.phresh_recall,r.phresh_fpr),paired(r.nov_recall,r.nov_fpr),f"{read_json(out/'artifacts'/f'{r.model}-42.json')['effective_sample_size']:,.0f}"] for r in iq.itertuples()])
    save(out/'DATA_INTERVENTIONS.md','Training-data interventions',f"""Source and domain weights use inverse square roots of the corresponding fit frequencies. Source mass is fractional for multi-source rows. The cell method uses source, class, scheme and homepage status, clips relative cell factors to [0.2, 5] and normalizes the fit weights to mean one. Balanced and uniform subsampling each retain half of the original fit rows. Combining source weighting with mining advanced at seed 42 only after each individual intervention ranked above the F reference.

{its}

The independently dated Debian 12.0 Homepage catalog yielded {mining['n']:,} additional presumed-benign keys on {mining['domains']:,} nonoverlapping domains. Metadata were parsed offline. A check removing the later full PhishTank feed from exclusion produced the identical selected-key digest. The reproducible mining stage uses only source and development-domain membership exclusions. Their status is supported by a maintainer reference; none was independently adjudicated benign. No verified-only mining estimate is available. Eligible modes include HTTP home/deep paths, authentication, long strings, query-heavy strings, security keywords and brand strings. Stratum counts can overlap. The ranked-crawl HTML-200 versus redirect slice is a sensitivity check on the quality of evidence that a page existed; either label can still be wrong.

[Catalog date, digest and selection counts](data_interventions/mining.json) · [Immutable selected key and domain hashes](data_interventions/mined_membership.csv) · [Effective distributions](data_interventions/composition-42.csv) · [Crawl evidence sensitivity](data_interventions/label_quality.csv) · [Debian release archive](https://snapshot.debian.org/archive/debian/20230612T000000Z/dists/bookworm/)""")
    calext=get('calibration/development'); calint=get('calibration/internal-42')
    ca=pd.concat([calint[(calint.model==name)&(calint.environment=='all')].assign(cohort='internal selection'),
                  calext[(calext.model==name)&(calext.group=='all')&calext.cohort.isin(['phresh','expanded11'])]])
    ct=table(['Cohort','Method','Prevalence','Brier','Log loss','ECE'],[[r.cohort,r.method,pct(r.prevalence),num(r.brier),num(r.log_loss),num(r.ece)] for r in ca.itertuples()])
    save(out/'CALIBRATION.md','Calibration under transfer',f"""All calibrators use a distinct internal calibration partition. Select the mapping with minimum log loss on the independent model-selection partition. Platt scaling fits a logistic function of clipped score log-odds. Isotonic regression clips out-of-range values. ECE weights the absolute event-rate gap in ten equal-width bins by the number of observations. Prevalence, source mixture and sparse bins affect these estimates.

{ct}

Platt improved the selected model's internal reliability measurements and worsened its two primary external log losses. A strictly monotonic mapping preserves ranking; thresholds can express the same decisions on another scale. Isotonic ties can change ranking and attainable operating points.

![Reliability diagrams](figures/calibration.png)

[Internal source and protocol slices](calibration/internal-42.csv) · [External intercepts, slopes and metrics](calibration/development.csv) · [Reliability bins](calibration/reliability_external.csv) · [Calibration parameters](thresholds/rules-42.json)""")
    threshold_tab=table(['Strategy','Phresh recall / FPR','November recall / FPR','Phresh overshoot','Nov overshoot'],[[policy,
        paired(metric('phresh',name,policy).recall,metric('phresh',name,policy).fpr),paired(metric('expanded11',name,policy).recall,metric('expanded11',name,policy).fpr),
        pct(metric('phresh',name,policy).overshoot),pct(metric('expanded11',name,policy).overshoot)] for policy in ('T1','T2','T3','T4','T5')])
    save(out/'ROBUST_THRESHOLDS.md','Threshold transfer and constraints',f"""The internal freeze precedes development scoring in Git history. T1 pools negatives. T2 assigns equal mass to supported source environments. T3 also constrains the pooled and each supported source FPR. T4 adds HTTP and HTTPS constraints. {T5_DEVIATION} At each of 41 grid points it takes the larger of the two upper bounds. The Wilson calculation uses the Kish effective number of negative domains. This is an approximate bound under clustered sampling. An environment requires at least 25 distinct negative domains; the absence of negative support for source 3 makes its FPR undefined. A cutoff above one denotes infeasibility or zero attainable recall.

{threshold_tab}

T5 reduced overshoot on the selected classifier at the cost of recall. The candidate and policy used for the primary comparison were chosen on the internal selection domains. The threshold and model-selection splits serve different purposes. Neither constrains unknown external source shifts.

![Recall versus false positives](figures/thresholds.png)

[Threshold partition constraints](thresholds/constraint_reports.csv) · [Independent selection environments](results/selection_environments.csv) · [Thresholds across seeds](thresholds/) · [Complete external outcomes](results/development.csv)""")
    generate_figures(out,diag,l,ca,get('calibration/reliability_external'),dev,name)
    write_main(out,lock,comp,compare,ltable,contrast,threshold_tab,qa,timings,diag,ca,ci,interval,metric)

def generate_figures(out,diag,l,ca,bins,dev,name):
    import matplotlib.pyplot as plt
    plt.style.use('seaborn-v0_8-whitegrid')
    def finish(fig,name):
        fig.tight_layout();fig.savefig(out/'figures'/f'{name}.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.4))
    df=diag[(diag.task=='all')&diag.method.isin(['LR','XGB'])]
    df.pivot(index='rep',columns='method',values='macro_f1').plot.bar(ax=ax,rot=0,color=['#358087','#294878'])
    ax.axhline(diag[(diag.task=='all')&(diag.method=='random')].macro_f1.item(),color='#aa552b',ls='--',label='random prior')
    ax.set(xlabel='URL representation',ylabel='Macro-F1',ylim=(0,1));ax.legend();finish(fig,'source')
    fig,ax=plt.subplots(figsize=(7,3.4))
    x=l[(l.model=='F')&l.cohort.isin(['held_source','same_source_selection'])]
    x.pivot(index='source',columns='cohort',values='fpr').rename(columns={'held_source':'held-out file','same_source_selection':'ordinary split, same file'}).plot.bar(ax=ax,rot=0,color=['#914625','#39878a'])
    ax.set(xlabel='Source file',ylabel='False-positive rate',ylim=(0,1));ax.text(2,.12,'no benign rows',ha='center',fontsize=8);finish(fig,'lodo')
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True)
    for ax,c in zip(axes,['phresh','expanded11']):
        ax.plot([0,1],[0,1],'--',color='gray',lw=1)
        for method,g in bins[bins.cohort==c].groupby('method'):
            ax.plot(g.predicted,g.observed,'o-',ms=3,label=method)
        ax.set(title={'phresh':'PhreshPhish','expanded11':'Expanded November'}[c],xlabel='Mean predicted risk',xlim=(0,1),ylim=(0,1))
    axes[0].set_ylabel('Observed phishing fraction');axes[-1].legend(fontsize=8);finish(fig,'calibration')
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharey=True)
    for ax,c in zip(axes,['phresh','expanded11']):
        g=dev[(dev.seed==42)&(dev.model==name)&(dev.group=='all')&(dev.cohort==c)]
        for policy,v in g.groupby('policy'):
            v=v.sort_values('budget');ax.plot(v.fpr*100,v.recall*100,'o-',ms=3,label=policy)
        ax.axvline(5,ls=':',color='gray');ax.set(title='PhreshPhish' if c=='phresh' else 'Expanded November',xlabel='False-positive rate (%)')
    axes[0].set_ylabel('Phishing recall (%)');axes[-1].legend(fontsize=7);finish(fig,'thresholds')

def write_main(out,lock,comp,compare,ltable,contrast,threshold_tab,qa,timings,diag,ca,ci,interval,metric):
    get=lambda path:pd.read_csv(out/(path+'.csv'))
    name,pol=lock['model'],lock['policy'];cmp=comp[comp.model==name].iloc[0];pop=lock['population']
    p,n=[metric(c,name,pol) for c in ('phresh','expanded11')];split=get('results/development')
    ranges=[]
    for c in ('phresh','expanded11'):
        g=split[(split.cohort==c)&(split.model==name)&(split.policy==pol)&(split.group=='all')&(split.budget==.05)]
        ranges.append([c,len(g),pct(g.recall.min())+'–'+pct(g.recall.max()),pct(g.fpr.min())+'–'+pct(g.fpr.max()),f'{g.threshold.min():.4f}–{g.threshold.max():.4f}'])
    sranges=table(['Cohort','Seeds','Recall','FPR','Mapped cutoff'],ranges)
    sizes=table(['Cohort','Group','TP','FP','TN','FN','Domains'],[[c,g,*[int(metric(c,name,pol,g)[k]) for k in ('tp','fp','tn','fn','domains')]]
        for c in ('phresh','expanded11') for g in ('all','http','https')])
    current = [p for p in (out/'artifacts').glob('*.json') if not p.stem.startswith(('lodo','size_reference'))]
    meta = [read_json(p) for p in [*current, *(out/'lodo/corrected_fits/artifacts').glob('*.json'),
                                   *(out/'lodo/selected_fits/artifacts').glob('*.json')]]
    fit=[m for m in meta if 'fit_seconds' in m];total=sum(m['fit_seconds'] for m in fit);peak=max(m['peak_rss_bytes'] for m in fit)/2**30
    st=get('results/stress');cm=read_json(out/'configs/freeze.json')
    role=get('results/splits-42');normalized=read_json(out/'results/migration_split.json')
    diag42=diag[(diag.task=='all')&(diag.rep=='extended')&(diag.method=='XGB')].iloc[0]
    d2=get('source_bias/confusion');u=d2[(d2.task=='all')&(d2.method=='XGB')&(d2.rep=='extended')&(d2.actual==2)].n.sum()
    q=read_json(out/'data_interventions/mining.json');cost=get('results/latency').set_index('model')
    lodo=get('lodo/metrics'); f4=lodo[(lodo.source==4)&(lodo.model=='F')&(lodo.budget==.05)&(lodo.group=='all')].set_index('cohort')
    probe=get('protocol_invariant/probe').set_index('rep');selected=get('thresholds/selection_history').iloc[0]
    audited = get('thresholds/selection_audit').query('seed==42 and budget==0.05')
    b5 = audited.query("model=='B' and policy=='T5'").iloc[0]
    winner = audited[audited.corrected_rank==1].iloc[0]
    rank_changes = int((audited.original_rank != audited.corrected_rank).sum())
    ni=ci[(ci.group=='all')&(ci.left=='ensemble/native')&(ci.right==name+'/'+pol)]
    assert len(ni)==2
    targets=[]
    for c in ('phresh','expanded11'):
        allr=metric(c,name,pol);h=metric(c,name,pol,'http');https=metric(c,name,pol,'https');base=metric(c,'ensemble','native','https')
        targets.append(dict(cohort=c,overall_fpr=allr.fpr<=.05,recall=allr.recall>=.7,http=h.fpr<=.1,
            https=https.fpr<=base.fpr+.02,noninferiority=ni[ni.cohort==c].recall_low.item()>-.02))
    tg=pd.DataFrame(targets);tg.to_csv(out/'results/target_checks.csv',index=False)
    gates=table(['Cohort','Overall FPR ≤5%','Recall ≥70%','HTTP FPR ≤10%','HTTPS change ≤+2 pp','Recall NI'],[[r.cohort,*['met' if v else 'missed' for v in r[1:]]] for r in tg.itertuples(index=False)])
    t=metric('expanded11',name,'T5');t0=metric('phresh',name,'T5')
    scope='research/phase3/'
    body=f"""## 1. Abstract

The internally selected source-weighted, scheme-invariant classifier detected {pct(p.recall)} of phishing URLs on PhreshPhish and {pct(n.recall)} on expanded November. Its false-positive rates were {pct(p.fpr)} and {pct(n.fpr)} against a 5% target. It improved paired recall over the production ensemble in both cohorts and reduced November false alarms. Neither cohort met all operating targets. No production change follows. [Primary measurements]({scope}results/model_comparison.csv) · [Target checks]({scope}results/target_checks.csv)

## 2. Research motivation

A cutoff can satisfy its training-domain validation budget and still flag too many legitimate URLs from another collection. We studied the contributions of source identity, URL representation, training composition and the cutoff itself. A higher ranking score alone does not establish acceptable false-alarm workload. [Related work]({scope}RELATED_WORK.md)

## 3. Phase 2 evidence

All 18 historical confusion matrices matched and seed-42 D reproduced the archived candidate. On the same 580 November crawl pairs, the matched Phase 2 D–E ablation reduced verdict flips from {pct(comp.loc[comp.model=='P2-D','flip'].item())} to {pct(comp.loc[comp.model=='P2-E','flip'].item())} when the explicit scheme feature was removed. The production ensemble flipped on {pct(comp.loc[comp.model=='ensemble','flip'].item())} of pairs. The remaining features still predicted scheme with AUC 0.942. These observations motivated measuring both exact invariance and external operating performance. [Phase 2 study](REPORT_PHASE_2.md) · [Replay verification](research/reproducibility/replay_verification.json)

## 4. Research questions and hypotheses

RQ7 predicts detectable source identity after conditioning on class. RQ8 predicts a transfer penalty when a source is held out. RQ9 predicts scheme invariance and retained discrimination. RQ10 tests whether weighting, balancing and new negatives improve robustness. RQ11 predicts transferable gains from calibration. RQ12 predicts less external budget overshoot with heterogeneous constraints. RQ13 predicts satisfaction of all targets and recall noninferiority over the native ensemble. Each conclusion below is limited to the specified observations. [Registered hypotheses]({scope}EXPERIMENTAL_PROTOCOL.md)

## 5. Preregistered experimental protocol

The protocol was committed before training at 37b25a8. At seed 42 the fit, stopping, calibration, threshold and selection partitions contained {', '.join(f'{v:,}' for v in role.n)} sampled rows respectively. Domain assignment preceded sampling. XGBoost fit at most 100 trees with depth 5, patience 12 and fixed estimator randomness. The primary 5% budget and the 1% and 10% secondary budgets were locked at commit 387e50d before external scoring. The five prior benchmarks remained development data. [Protocol]({scope}EXPERIMENTAL_PROTOCOL.md) · [Partition fingerprints]({scope}results/splits-42.csv) · [Freeze]({scope}configs/freeze.json)

## 6. Normalization audit

Combining sources retained {pop['rows']:,} keys, including {pop['multi_source']:,} with multiple memberships. {pop['global_conflicts']} contradictory keys were discarded. On the historical population, changing the grouping policy at seed 42 moved {normalized['moved_rows']:,} rows between sets. All five historical recipes were rerun separately at their original budget. The new experiments use one canonical split and weighting rule across seeds. [Migration results]({scope}NORMALIZATION_AUDIT.md)

## 7. Dataset-source bias

**RQ7 supported.** On domain-held-out, exclusively attributable URLs, the extended-feature XGBoost source diagnostic achieved macro-F1 {diag42.macro_f1:.3f} and balanced accuracy {diag42.balanced_accuracy:.3f}. The training-frequency random baseline had macro-F1 {diag.query("task=='all' and method=='random'").macro_f1.item():.3f}. Conditional experiments also detected collection identity among phishing and benign rows. Only {u} exclusive source-2 examples entered the pooled diagnostic test. Source prediction is evidence of collection fingerprints; this experiment does not identify their causal contribution to phishing scores. [Profiles, classification and divergence]({scope}SOURCE_BIAS.md)

## 8. Leave-one-dataset-out evaluation

**RQ8 partially supported.** The invariant weighted model's FPR was {pct(f4.at['same_source_selection','fpr'])} in the matched-size reference and {pct(f4.at['held_source','fpr'])} when tested on held-out source 4. Recall sometimes increased. Performance loss therefore depends on the source and error measure. Only four file collections and one leave-one-source-out seed were examined.

{ltable}

[All six configurations, overlap audits and reference fits]({scope}LODO_EVALUATION.md)

## 9. Protocol-invariant representations

**RQ9 partially supported.** All constructed HTTP/HTTPS pairs with the same remaining components have identical invariant features. The frozen model flipped on {pct(cmp.flip)} of the 580 observed November pairs. Other URL components still predicted the original scheme (AUC {probe.at['invariant','auc']:.3f}). With the same domain weighting, F minus C changed recall by {interval('expanded11','C/T1','F/T1','recall')} pp on November. Exact invariance reduced scheme sensitivity but did not preserve recall in every comparison. [Definitions and probe]({scope}PROTOCOL_INVARIANT_FEATURES.md) · [Paired intervals]({scope}results/paired_intervals.csv)

## 10. Training-data interventions

**RQ10 inconclusive for a uniform gain.** The independent June 2023 Debian archive provided {q['n']:,} presumed-benign keys on {q['domains']:,} eligible domains. The source-weighted recipe won the internal ranking. The domain-weighted F reference attained November FPR {pct(metric('expanded11','F','T1').fpr)}, versus {pct(metric('expanded11','mined','T1').fpr)} after mining and {pct(n.fpr)} under the selected policy. These shifts did not give a single improvement across recall, budgets and sources. The catalog supplies no independently verified benign subset. [Matched-size, weighted and combined interventions]({scope}DATA_INTERVENTIONS.md)

## 11. Probability calibration

**RQ11 partially supported internally; external improvement contradicted for the frozen model.** Calibration and cutoff selection used separate domains. Platt scaling reduced selection log loss from {ca.query("cohort=='internal selection' and method=='raw'").log_loss.item():.3f} to {ca.query("cohort=='internal selection' and method=='platt'").log_loss.item():.3f}. On PhreshPhish it changed log loss from {ca.query("cohort=='phresh' and method=='raw'").log_loss.item():.3f} to {ca.query("cohort=='phresh' and method=='platt'").log_loss.item():.3f}. November also worsened. The ranking can survive a strictly monotone transformation while absolute probabilities become less reliable under a new prevalence or source mix. [Reliability diagrams and subgroup estimates]({scope}CALIBRATION.md)

## 12. Robust threshold selection

**RQ12 partially supported.** T2, T3 and T4 reduced the overshoot on both primary cohorts but exceeded the 5% budget. {T5_DEVIATION} The conservative cutoff brought this model below 5% external FPR on both primary cohorts. Recall fell to {pct(t0.recall)} and {pct(t.recall)}. T3 and T4 did not contain the external overshoot. T5 uses an approximate simultaneous cluster bound; sparse environments and unobserved source shifts limit its interpretation.

{threshold_tab}

[Threshold design and constraint reports]({scope}ROBUST_THRESHOLDS.md)

## 13. Model comparison

**RQ13 contradicted for the joint operating target.** Across the seed-42 primary-budget model and policy combinations, {len(split[(split.seed==42)&(split.group=='all')&(split.budget==.05)&split.cohort.isin(['phresh','expanded11'])&(split.fpr<=.05)&(split.recall>=.70)])} cohort results met both the 5% FPR and 70% recall targets. No candidate qualified for deployment. The native ensemble is compared at its deployed rule; Phase 2 configurations use their original validation-only cutoffs. Each new classifier below uses T1 at 5% unless another policy is named. The two worst-source columns distinguish internal selection environments from refits with a file held out. Held-source summaries use raw T1 for A–F and fold-local Platt/T1 for the selected recipe. Missing held-source values identify recipes without those refits. Each paired cell orders recall then FPR, or HTTP then HTTPS as labeled. AP is unthresholded. Latency is warm batched prediction on pre-extracted rows. A dash means the relevant training/source or denominator is unavailable.

{compare}

{gates}

[Machine-readable model comparison]({scope}results/model_comparison.csv) · [All five development cohorts, three budgets and subgroups]({scope}results/development.csv)

## 14. Statistical analysis

{contrast}

{sizes}

{sranges}

The intervals resample whole canonical domains with paired predictions 10,000 times. They condition on fitted models and cutoffs and retain mixed-label domains. Both lower bounds for the primary recall difference exceeded −2 pp. The intersection rule requires both cohorts to pass; the absolute targets failed. Between-seed ranges describe observed partition sensitivity. They do not quantify the distribution of future training runs. Exploratory source, representation and calibration comparisons carry no family-wide discovery claim. The stress tests hold within-stratum rates fixed while changing benign HTTP/HTTPS composition, phishing prevalence and source-1/source-4 mixture. Those estimates describe hypothetical populations. [Paired intervals]({scope}results/paired_intervals.csv) · [Prevalence scenarios]({scope}results/stress.csv) · [Source-mixture scenarios]({scope}results/source_mixture.csv)

## 15. Computational efficiency

On this Apple Silicon host, {len(fit)} controlled, intervention and source-transfer fit receipts account for {total:.1f} cumulative fit-seconds, excluding extraction, diagnostics and the five full historical migration fits. Maximum recorded fit-process RSS was {peak:.2f} GiB. For the selected model, extraction, calibrated batch prediction and end-to-end time were {cost.at[name,'extract_us']:.2f}, {cost.at[name,'batch_us']:.2f} and {cost.at[name,'end_to_end_us']:.2f} µs/row at batch size 512, with five warm measured calls. The ensemble end-to-end time was {cost.at['ensemble','end_to_end_us']:.2f} µs/row. OS scheduling and separate timings can change their sum. The frozen binary has {cmp.bytes:,} bytes. [Latency and sizes]({scope}results/latency.csv) · [Stage wall times]({scope}results/stages.jsonl) · [Model fit evidence]({scope}artifacts/) · [Corrected transfer fits]({scope}lodo/corrected_fits/artifacts/)

## 16. Threats to validity

The four source files overlap heavily and lack complete upstream sampling histories and per-record timestamps. Source 3 lacks negatives. Historical shipped-model membership remains unknown. Ranked sites and Debian references give presumed-benign labels. For November, separate HTML-200 and redirect analyses estimate sensitivity to evidence type. Temporal cohorts and development labels had been examined in earlier phases. [Benign-label sensitivity]({scope}data_interventions/label_quality.csv) · [Historical provenance](research/reproducibility/SOURCES.md)

## 17. Limitations

The bounded training and diagnostic samples, one seed per LODO fold, a fixed feature family, internal reuse for candidate selection, and sparse source-specific diagnostic classes limit interpretation. Class-conditional source prediction and calibration differences are exploratory; their reported values are point estimates. Interval widths in Section 14 refer to evaluation composition, not label error, source construction or threshold-search uncertainty. The original collections cannot establish time-isolated model training. The existing backend prediction check passed alongside {qa['historical_tests']} historical and {qa['phase3_tests']} Phase 3 tests. [QA evidence]({scope}results/qa.json)

## 18. Selected candidate and justification

The frozen identifier is **{name}-42**, using source-frequency weights, invariant features, Platt scaling and {pol}. Its cutoff was {selected.t:.8f}, with {pct(selected.fpr)} pooled selection FPR, {pct(selected.recall)} selection recall and {pct(selected.worst_recall)} worst supported source recall. The frozen selection history used the minimum supported source recall. The corrected internal ranking also includes supported HTTP and HTTPS recall. P3-B/T5 changed from {pct(b5.archived_worst_recall)} to {pct(b5.worst_recall)}. Among {len(audited)} options at the primary budget, {rank_changes} rank positions changed. The corrected winner is {winner.model}-42/{winner.policy} with worst-environment recall {pct(winner.worst_recall)}. This candidate is registered for independent evaluation. [Corrected selection audit]({scope}thresholds/selection_audit.csv) · [Original selection history]({scope}thresholds/selection_history.csv) · [Frozen artifact and parameters](research/phase4/candidate.json)

## 19. Independent Phase 4 protocol

A separate custodian must register new acquisition sources, dates, labels and sampling frames after review, exclude every previous source domain, and seal the packet before evaluation. The cluster-adjusted design calls for 1,038 adjudicated benign HTTP, 2,190 benign HTTPS and 4,710 phishing observations. The latter supports a paired −2 pp recall margin under the stated discordance assumption. The independent cohort is unavailable; Phase 3 neither received nor scored its observations. [Registered collection, power and execution protocol](research/phase4/EVALUATION_PROTOCOL.md)

## 20. Conclusions

Source identity remained detectable after conditioning on class. Scheme-independent features prevented flips while source shift still moved both FPR and calibration. Raising the threshold reduced false alarms at a measurable recall cost. The selected model improved recall over the ensemble on both development cohorts, but the fixed 5% budget did not transfer. The archived candidate and protocol are ready for independent review. Production continues to use the historical ensemble."""
    save(HERE.parents[1]/'REPORT_PHASE_3.md','PhishGuard Phase 3 — Robust learning under distribution shift',body)
