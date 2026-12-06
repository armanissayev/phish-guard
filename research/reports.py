"""Render the reported tables from saved measurements. Percentages use URL denominators."""
import os

import numpy as np
import pandas as pd

from audit import REFERENCE
from common import ROOT, SHIPPED, read_json
from evaluation import COMPARISONS


def table(head, rows):
    return '\n'.join(' | '.join(['', *map(str,r), '']).strip() for r in [head,['---']*len(head),*rows])


def pct(x):
    return '—' if pd.isna(x) else f'{x*100:.2f}%'


def points(x):
    return f'{x*100:+.2f}'


def save(out, name, title, body):
    (out/name).write_text(f'# {title}\n\n{body.strip()}\n')


def replay_evidence(audit, retrained_sha, archived_sha):
    counts_match = {key: [audit.get(key, {}).get(k) for k in ('tp','fp','tn','fn')] == expected
                    for key, expected in REFERENCE.items()}
    count_result = f'{sum(counts_match.values())} of {len(REFERENCE)} historical confusion matrices matched exactly.'
    same_model = retrained_sha == archived_sha
    model_result = ('Seed-42 D is byte-identical to the archived candidate.' if same_model else
                    'Seed-42 D has a different SHA-256 from the archived candidate.')
    if all(counts_match.values()) and same_model:
        verdict = 'RQ1 was supported for historical scoring and candidate reconstruction.'
    elif any(counts_match.values()) or same_model:
        verdict = 'RQ1 was only partially supported.'
    else:
        verdict = 'RQ1 was unsupported on this run.'
    return counts_match, count_result, model_result, verdict


def report(out):
    results=out/'results'
    audit=read_json(results/'baseline_metrics.json')
    manifest=read_json(out/'reproducibility/manifest.json')
    stats=pd.read_csv(results/'dataset_statistics.csv')
    scheme=pd.read_csv(results/'scheme_distribution.csv')
    imp=pd.read_csv(results/'feature_importance.csv')
    paired=pd.read_csv(out/'protocol_sensitivity/sensitivity.csv')
    measures=pd.read_csv(results/'ablation_metrics.csv')
    allrows=measures.query("group=='all'")
    main=allrows.query("seed==42 and policy=='validation_frozen' and validation_fpr_budget==.05")
    matched=allrows.query("seed==42 and policy=='external_matched_to_native_ensemble'")
    ci=pd.read_csv(results/'paired_intervals.csv')
    if 'policy' in ci:
        ci=ci[ci.policy=='validation_frozen']
    d=read_json(out/'artifacts/D-42.json')
    matches, count_result, model_result, verdict = replay_evidence(
        audit, d['sha256'], manifest['models']['domain_split_xgboost.ubj'])
    if manifest['smoke']:
        save(out,'REPORT_PHASE_2.md','Phase 2 smoke run',
             f"The pipeline produced {len(measures):,} stratified metric rows, {len(imp):,} importance estimates and {len(paired):,} paired summary rows using sampled training data and a reduced training budget. {count_result} The full research conclusions use the full-data run.")
        return
    def row(frame,cohort,model):
        return frame[(frame.cohort==cohort)&(frame.model==model)].iloc[0]
    def interval(cohort,left,right,key,group='all'):
        r=ci[(ci.cohort==cohort)&(ci.left==left)&(ci.right==right)&(ci.group==group)].iloc[0]
        return f"{points(r[key+'_delta'])} [{points(r[key+'_low'])}, {points(r[key+'_high'])}]"
    def scheme_rate(cohort,y,s):
        g=scheme[(scheme.cohort==cohort)&(scheme.y==y)]
        return g[g.scheme==s].fraction.sum() if g.n.sum() else np.nan
    def top(name,method,n):
        r=imp[(imp.group=='all')&(imp.model==name)&(imp.method==method)]
        return ', '.join(f'{v.feature} ({v.value:.3f})' for v in r.nlargest(n,'value').itertuples())
    def pair(kind,name,cohort='expanded11'):
        return paired[(paired.kind==kind)&(paired.model==name)&(paired.cohort==cohort)&(paired.group=='all')].iloc[0]
    fit=[read_json(out/'artifacts'/f'{name}-{int(seed)}.json') for seed in measures.seed.unique() for name in 'ABCDE']
    nseeds=measures.seed.nunique()
    cohort=manifest['cohorts']
    november_ci=read_json(out/'reproducibility/phase1_details.json')['november_ci_pp']
    mt=table(['Cohort / classifier / cutoff','TP','FP','TN','FN','Precision','Recall','FPR','Counts match'],
             [[key,*[v[k] for k in ('tp','fp','tn','fn')],*[pct(v[k]) for k in ('precision','recall','fpr')],
               'yes' if matches.get(key) else 'no'] for key,v in audit.items()])
    audit_text=f"""{count_result} The table gives the measured rates for each available operating point. Four reconstructed October/November cohort hashes match the earlier run. The expanded November paired intervals for XGBoost minus the ensemble, using the October-selected XGBoost cutoff, were [{november_ci[0][0]:.2f}, {november_ci[1][0]:+.2f}] points for precision, [{november_ci[0][1]:.2f}, {november_ci[1][1]:+.2f}] for recall and [{november_ci[0][2]:.2f}, {november_ci[1][2]:+.2f}] for FPR.

{mt}

The input manifest distinguishes all {manifest['reference_domains']:,} extractable source domains from {cohort['pool']['domains']:,} retained domains after cleaning. The former count governs external exclusion. Phase 1's validation split held out 20% of domain groups. The source fingerprint and ordered split-index fingerprints identify membership and ordering. [Manifest](reproducibility/manifest.json) · [Per-source counts](reproducibility/training_sources.json)

{model_result} The archived candidate cutoff is {audit['validation/candidate/saved']['threshold']:.8f}. Phase 1 used a validation ROC sweep for this cutoff and an integer false-alarm cap for external matched comparisons. In the retrospective monthly replay, each design selected its XGBoost cutoff using October labels and applied it unchanged to November. Benign-domain exclusion used the full feed snapshot, including domains verified after October. The expanded design matched scheme/path quotas across both months. The 2026 datasets are development benchmarks in Phase 2. [Measured baseline metrics](results/baseline_metrics.json)

Tables 3–6 and 9 of the historical report can be inspected in the paired error counts, votes, scheme/path slices and November strata. Original fitting rows, hyperparameters and fit times for the three shipped model binaries remain unavailable. The table records the replay of those archived binaries. Reconstructing their original fits remains unresolved. [Ancillary counts and intervals](reproducibility/phase1_details.json) · [PhreshPhish slices](reproducibility/phase1_strata.csv) · [Source revisions and filtering](reproducibility/SOURCES.md)"""
    save(out,'REPRODUCIBILITY.md','Reproducibility audit',audit_text)
    scheme_table=table(['Cohort','HTTP among benign','HTTP among phishing','Schemeless among benign','Schemeless among phishing'],
           [[name,*[pct(scheme_rate(name,y,s)) for s in ('http','schemeless') for y in (0,1)]] for name in scheme.cohort.unique()])
    feature_list=['url_length','hostname_length','path_length','entropy','num_subdomains','has_suspicious_keywords',
                  'domain_frequency','num_parameters','host_label_count','longest_path_segment']
    def summary(f,y):
        r=stats[(stats.cohort=='train')&(stats.feature==f)&(stats.y==y)].iloc[0]
        return f'{r["mean"]:.2f} / {r["median"]:.2f}'
    dist_text=f"""Explicit HTTP occurred in {pct(scheme_rate('train',1,'http'))} of phishing training rows and {pct(scheme_rate('train',0,'http'))} of benign training rows. In dataset1 all retained benign rows used HTTPS. Dataset3 contributed phishing rows only. Source formatting is therefore a plausible contributor to the observed class association. Causality and upstream sampling fractions are unknown.

{scheme_table}

A dash indicates an absent class. Each individual file was independently cleaned before profiling. The pool was cleaned after concatenation in filename order, so the four retained source counts cannot be added. URL-level proportions overweight frequent domains by design. The historical is_https feature tests a literal lowercase prefix and can be zero for a schemeless string.

{table(['Training characteristic','Benign mean / median','Phishing mean / median'],[[f,summary(f,0),summary(f,1)] for f in feature_list])}

Domain frequency counts retained URLs on the same registrable domain within each analysis cohort. The weighting experiment uses training counts only. Hostname length uses parsed host characters. The original num_subdomains counts dots in the production authority string and is sensitive to schemeless parsing. The feature table also includes percentiles, character entropy, keyword indicators, ports and query structure. Pearson correlations with binary phishing labels are point-biserial. Constant features or absent classes have undefined correlations and standardized differences. [Class-conditional statistics](results/dataset_statistics.csv) · [Standardized differences](results/class_differences.csv) · [Label correlations](results/label_correlations.csv) · [Pooled feature correlations](results/feature_correlations.csv)

![Class-conditional protocol and URL-length distributions](results/distributions.png)"""
    save(out,'DATA_ANALYSIS.md','Training and benchmark distributions',dist_text)
    methods=['normalized_gain','mean_absolute_tree_shap','permutation_drop_ap']
    ranks=table(['Model','Method','Highest two features (values)'],
                [[name,m,top(name,m,2)] for name in ['XGBoost','SVM','LR','candidate','ensemble']
                 for m in methods if top(name,m,2)])
    disagreement=pd.read_csv(out/'interpretability/disagreement.csv')
    chosen=disagreement.query("group=='all' and a=='ensemble' and b=='candidate'").iloc[0]
    overlaps=pd.read_csv(out/'interpretability/sample_overlap.csv')
    shared=int(overlaps.query("first=='http' and second=='phishing'").shared_rows.item())
    interpret_text=f"""The global sample comprised {int(chosen.n):,} randomly selected PhreshPhish URLs (seed 42). Production ensemble and saved candidate decisions disagreed on {pct(chosen.disagree)}. The explicit scheme flag had the largest mean absolute TreeSHAP contribution for the shipped XGBoost. The longest path segment led for the candidate. Keyword presence led by normalized tree gain for both. These quantities answer different questions.

{ranks}

TreeSHAP uses the fitted tree-path distribution and expresses contributions in phishing log odds. The shipped model's class orientation was reversed for this purpose. Gain is normalized average split gain. Permutation uses three seeded shuffles of one column and measures the drop in average precision. Single-class subsets use the drop in the mean score for the true class. Each HTTP, HTTPS, phishing and benign view was sampled separately using seed 42. Views can overlap. The HTTP and phishing samples shared {shared} rows. [Sample intersections](interpretability/sample_overlap.csv) Correlated columns can share attribution, and permutation can produce implausible feature combinations. [All five models and subgroup estimates](results/feature_importance.csv)

The logistic estimator consumes raw columns. Its coefficients were oriented toward phishing and multiplied by each feature's sample standard deviation to compare units. Local tree explanations use the median-scoring sampled false positive and false negative per model. One-feature-at-the-median score changes describe individual errors across all five decision rules. They need not add to the total score. The ensemble chooses the most confident component, including its original tie order. [Local TreeSHAP contributions](interpretability/local_errors.csv) · [Local score changes](interpretability/local_feature_checks.csv) · [Component selection](interpretability/ensemble_selection.csv) · [Paired disagreements](interpretability/disagreement.csv)

![Global permutation importance](interpretability/importance.png)

[Shipped SHAP summary](interpretability/shap-summary-XGBoost.png) · [Candidate SHAP summary](interpretability/shap-summary-candidate.png) · [Shipped dependence plots](interpretability/shap-dependence-XGBoost.png) · [Candidate dependence plots](interpretability/shap-dependence-candidate.png)"""
    save(out,'INTERPRETABILITY.md','Model interpretability',interpret_text)
    probe=read_json(out/'protocol_sensitivity/scheme_probe.json')
    ptable=table(['Model','Synthetic mean Δ','Synthetic flips','Crawl mean Δ','Crawl flips','Crawl direct / residual Δ'],
              [[name,f"{pair('synthetic',name)['mean']:+.3f}",pct(pair('synthetic',name).flip),
                f"{pair('crawl',name)['mean']:+.3f}",pct(pair('crawl',name).flip),
                f"{pair('crawl',name).mean_direct:+.3f} / {pair('crawl',name).mean_remaining:+.3f}"]
               for name in ['XGBoost','SVM','LR','ensemble','candidate',*'ABCDE']])
    protocol_text=f"""For {int(pair('synthetic','ensemble').n):,} sampled expanded November URLs, changing only the scheme changed the production decision on {pct(pair('synthetic','ensemble').flip)}. On {int(pair('crawl','ensemble').n):,} same-month November crawl pairs, it changed on {pct(pair('crawl','ensemble').flip)}. The first sample includes originally phishing and presumed-benign records. The second covers presumed-benign resources on eligible ranked domains with both spellings captured.

{ptable}

Δ is HTTPS phishing score minus HTTP phishing score. A source label describes the original observation only. Synthetic spellings were never requested from a server. Crawl pairs require an identical suffix after the scheme and two capture records in the same month. A redirect and HTML response may differ in content or destination. Pairs are correlated within domains. The paired export records hashes, dates, source labels, scores, alerts and capture types. [Summaries by class, path and scheme, including medians and directional flips](protocol_sensitivity/sensitivity.csv) · [Local paired predictions](protocol_sensitivity/paired_predictions.csv.gz)

The direct column first changes only is_https on the HTTP feature vector. The residual then changes all remaining features to their HTTPS values. The order assigns interactions to the second step. URL length, entropy and the digit-to-letter ratio also changed. A standardized logistic diagnostic recovered observed HTTPS from the other 24 columns on {probe['validation_rows']:,} domain-held-out explicit-scheme rows (ROC-AUC {probe['roc_auc']:.3f}, AP {probe['ap']:.3f}, HTTPS prevalence {pct(probe['https_validation_fraction'])}). This association can reflect source format. [Changed feature counts](protocol_sensitivity/changed_features.csv) · [Protocol diagnostic](protocol_sensitivity/scheme_probe.json)

![Empirical paired score differences](protocol_sensitivity/score-differences.png)"""
    save(out,'PROTOCOL_SENSITIVITY.md','Sensitivity to HTTP and HTTPS',protocol_text)
    labels={'A':'13, unweighted','B':'25, unweighted','C':'13, weighted','D':'25, weighted','E':'24, weighted, no is_https'}
    comps=[]
    for name in [*'ABCDE','candidate',*SHIPPED,'ensemble','ensemble (production)']:
        if name.endswith('(production)'):
            f=allrows.query("seed==42 and policy=='production'")
            key='ensemble'
        else:
            f=main
            key=name
        one,two=[row(f,c,key) for c in ('phresh','expanded11')]
        comps.append([name,labels.get(name,'historical'),*[pct(r[q]) for r in (one,two) for q in ('precision','recall','fpr')]])
    comparison=table(['Model','Configuration','Phresh P','Phresh R','Phresh FPR','Nov P','Nov R','Nov FPR'],comps)
    effects=table(['Comparison','Cohort','Δ recall [95% CI], pp','Δ FPR [95% CI], pp'],
          [[f'{b} − {a}',c,interval(c,a,b,'recall'),interval(c,a,b,'fpr')] for a,b in COMPARISONS for c in ('phresh','expanded11')])
    seedrows=allrows.query("policy=='validation_frozen' and validation_fpr_budget==.05 and model in ['A','B','C','D','E']")
    seedrange=table(['Model','Cohort','Recall min–max','FPR min–max'],
          [[name,c,f'{pct(g.recall.min())}–{pct(g.recall.max())}',f'{pct(g.fpr.min())}–{pct(g.fpr.max())}']
           for (name,c),g in seedrows[seedrows.cohort.isin(['phresh','expanded11'])].groupby(['model','cohort'])])
    secondary=table(['Model','Phresh matched recall / FPR','November matched recall / FPR'],
          [[name,*[f"{pct(row(matched,c,name).recall)} / {pct(row(matched,c,name).fpr)}" for c in ('phresh','expanded11')]]
           for name in [*'ABCDE',*SHIPPED,'candidate','ensemble']])
    total=sum(v['fit_seconds'] for v in fit)
    maxrss=max(v['process_maxrss_native'] for v in fit)
    strata_errors=measures.query("seed==42 and policy=='validation_frozen' and validation_fpr_budget==.05")
    def error_counts(c,m,scheme):
        g=strata_errors[(strata_errors.cohort==c)&(strata_errors.model==m)&(strata_errors.group==scheme+'_all')].iloc[0]
        return f'{g.fp:,} / {g.fp+g.tn:,}'
    errors=table(['Benchmark','Benign scheme','D false alerts / URLs','E false alerts / URLs'],
        [[c,s,error_counts(c,'D',s),error_counts(c,'E',s)] for c in ('phresh','expanded11') for s in ('http','https')])
    ablation_text=f"""Seed 42 is the primary split. Each row below uses its own frozen 5% internal-validation FPR cutoff, except the explicitly identified production ensemble. The binary phishing score of the winning component permits an additional research cutoff for the ensemble. The shipped XGBoost and the newly fitted A baseline are distinct estimators. P is precision and R is phishing recall.

{comparison}

### Paired changes at the primary operating point

{effects}

The follow-up excludes the explicit flag in E while retaining the remaining 24 production-candidate features. Benign HTTP FPR changed by {interval('phresh','D','E','fpr','http_benign')} points on PhreshPhish and {interval('expanded11','D','E','fpr','http_benign')} on expanded November. These denominators differ substantially from the overall benign populations.

{errors}

### Variation across domain splits

Seed 42 retains its historical grouping and weights. For seeds 123 and 2026, backslashes in web URLs are treated as path separators when assigning domains and computing training weights. All three splits were checked for overlap using these canonical domains.

{seedrange}

### Secondary comparison using external labels

{secondary}

Tied scores can leave fewer false positives than the native ensemble budget. The secondary cutoffs are specific to each benchmark. Each primary cutoff used only internal validation labels and scores and was applied unchanged to all five external cohorts. The historical audit had already scored these benchmarks. Full results include confusion matrices, F1, FNR, AP, ROC-AUC and length and path slices for each budget. The membership column identifies internal validation domains held out from each research fit and the saved candidate fit. Internal membership is unknown for the three shipped classifiers and their ensemble. External domains were excluded against all four available source files. [Full metric table](results/ablation_metrics.csv) · [Paired intervals](results/paired_intervals.csv)

### Computation

{len(fit)} fits used {total:.1f} cumulative fit-seconds. The training process recorded a high-water resident set of {maxrss/2**30:.2f} GiB on macOS. Timings include model fitting and validation monitoring. They exclude extraction and separate analysis processes. Some analysis ran concurrently. Historical fit times are unavailable. Inference latency is the median of seven warm calls on batches of 1,024 pre-extracted rows. It excludes URL parsing, network and API overhead. [Training and inference costs](results/costs.csv) · [Full recipes](configs/ablation.json) · [Per-fit measurements](artifacts/)"""
    save(out,'ABLATION_STUDY.md','Controlled XGBoost ablation study',ablation_text)
    main_report(out,comparison,effects,seedrange,interval,scheme_rate,probe,top,pair,count_result,model_result,verdict,
                len(fit),total,maxrss,main,nseeds,audit,strata_errors)


def main_report(out,comparison,effects,seedrange,interval,scheme_rate,probe,top,pair,count_result,model_result,verdict,
                fits,seconds,maxrss,main,nseeds,audit,strata_errors):
    dest = ROOT if out == ROOT/'research' else out
    def source(path,label):
        target = out/path if (out/path).exists() else ROOT/'research'/path
        return f'[{label}]({os.path.relpath(target,dest)})'
    link_eval=source('results/ablation_metrics.csv','Full performance table')
    link_ci=source('results/paired_intervals.csv','Paired domain intervals')
    link_ab=source('ABLATION_STUDY.md','Ablation results, matched comparisons and split ranges')
    status=read_json(out/'reproducibility/qa.json') if (out/'reproducibility/qa.json').exists() else {}
    verify = status.get('summary','Run the documented unit and integration checks in this checkout.')
    def r(c,name):
        return main[(main.cohort==c)&(main.model==name)].iloc[0]
    e_n,d_n=r('expanded11','E'),r('expanded11','D')
    e_p,d_p=r('phresh','E'),r('phresh','D')
    def fp_change(c,scheme):
        a=strata_errors[(strata_errors.cohort==c)&(strata_errors.group==scheme+'_all')].set_index('model')
        return int(a.at['E','fp']-a.at['D','fp'])
    body=f"""## 1. Abstract

Removing the explicit HTTPS indicator lowered the false-positive rate on benign HTTP URLs by {abs(float(interval('phresh','D','E','fpr','http_benign').split()[0])):.2f} percentage points on PhreshPhish and {abs(float(interval('expanded11','D','E','fpr','http_benign').split()[0])):.2f} points on expanded November. The overall FPR fell from {pct(d_n.fpr)} to {pct(e_n.fpr)} in November and rose from {pct(d_p.fpr)} to {pct(e_p.fpr)} on PhreshPhish. The cohorts give different answers about the cost of addressing HTTP false alarms. {count_result} {model_result} {link_eval} · {link_ci}

## 2. Research motivation

A detector that flags nearly every benign HTTP homepage can appear acceptable on a benchmark containing very few such URLs. The earlier study also changed URL features and domain weights together. Separating those changes makes the observed trade-offs measurable. {source('REPRODUCIBILITY.md','Historical results')}

## 3. Research questions

We tested whether historical measurements reproduce (RQ1), whether protocol dominates model decisions (RQ2), and whether changing just the scheme changes the verdict (RQ3). The controlled training experiment tested whether additional structure improves external generalization (RQ4), whether domain-frequency weighting improves it (RQ5), and whether removing the explicit flag lowers systematic false alarms while preserving recall (RQ6).

## 4. Experimental methodology

The four bundled files were cleaned in their original order. Normalized keys standardize hostnames, default ports and empty paths and ignore fragments. Conflicting keys were removed. The lexical features use the retained original URL string. Candidate labels encode phishing as 1. The shipped models encode phishing as 0. The production ensemble takes the highest-confidence component verdict, breaking ties in XGBoost, SVM and logistic order.

Seed 42 held out 20% of registrable domain groups. Seed 42 retains the original grouping and training weights. Splits 123 and 2026 grouped and weighted backslash URL spellings under their canonical host, with estimator randomness held fixed. Each split was checked for canonical domain overlap. A–E use the same XGBoost parameters, validation monitoring and training budget. Each model's cutoff maximizes recall within 1%, 5% or 10% validation FPR, retaining the highest threshold among equal-recall choices. Each primary cutoff uses internal validation labels and scores only and is applied unchanged to each external cohort. Phase 1 and the historical replay had already examined those cohorts. Descriptive matched comparisons separately cap the number of external false positives at the native ensemble's count, respecting score ties. AP is the stepwise sum of precision weighted by increments in recall. XGBoost's validation aucpr is its separate training-monitor metric. {source('configs/ablation.json','Training configuration')} · {source('reproducibility/manifest.json','Cohort and split manifest')}

## 5. Reproducibility audit

**{verdict}** {count_result} {model_result} The original ensemble and standalone XGBoost had expanded November recalls of {pct(audit['expanded11/ensemble/native']['recall'])} and {pct(audit['expanded11/XGBoost/october']['recall'])} when XGBoost used the cutoff selected from October labels. This was a retrospective comparison. The expanded quotas used both months, and the benign-domain exclusions used the full feed snapshot. Their paired recall difference included zero. The original shipped fitting datasets and configurations could only be traced to the available files and binaries. {source('REPRODUCIBILITY.md','Full replay and provenance')}

## 6. Dataset distribution analysis

Explicit HTTP occurred in {pct(scheme_rate('train',1,'http'))} of phishing training rows and {pct(scheme_rate('train',0,'http'))} of benign training rows. Schemeless strings accounted for {pct(scheme_rate('train',0,'schemeless'))} of benign training data. Only {pct(scheme_rate('phresh',0,'http'))} of benign PhreshPhish URLs used HTTP, compared with {pct(scheme_rate('expanded11',0,'http'))} in expanded November. Source and label conventions plausibly contribute to the association. {source('DATA_ANALYSIS.md','Source-by-source and class-conditional distributions')}

## 7. Model interpretability

**RQ2 was supported for the shipped tree's global SHAP ranking and contradicted as a universal ranking.** The leading mean absolute phishing-log-odds contributions were {top('XGBoost','mean_absolute_tree_shap',2)} for shipped XGBoost and {top('candidate','mean_absolute_tree_shap',2)} for the candidate. In the ensemble's seeded permutation experiment the leaders were {top('ensemble','permutation_drop_ap',2)}. Different scores, reference distributions and correlated features change the attribution. These measurements describe model decisions. {source('INTERPRETABILITY.md','Global, subgroup and local explanations')}

## 8. Protocol sensitivity analysis

**RQ3 was supported.** The native ensemble changed decisions on {pct(pair('synthetic','ensemble').flip)} of {int(pair('synthetic','ensemble').n):,} sampled November strings and {pct(pair('crawl','ensemble').flip)} of {int(pair('crawl','ensemble').n):,} observed November capture pairs. The mean HTTPS-minus-HTTP phishing-score change in captured pairs was {pair('crawl','ensemble')['mean']:+.3f}. E changed decisions on {pct(pair('crawl','E').flip)} of those same pairs. A held-out diagnostic could still predict protocol from the remaining columns (ROC-AUC {probe['roc_auc']:.3f}). Synthetic pairs measure score sensitivity. Captures establish that both strings appeared during the same month, with no guarantee of label or content equivalence. {source('PROTOCOL_SENSITIVITY.md','Paired predictions, interventions and flip rates')}

## 9. Ablation study

Each row uses the cutoff frozen at 5% internal-validation FPR, except the labeled production rule. P and R denote precision and recall. November denotes the expanded cohort. The historical XGBoost operating point selected using October labels is reported separately in Section 5.

{comparison}

**RQ4 received partial support.** Adding 12 structural features increased recall at both weighting settings on both primary external cohorts in seed 42. Without weighting, the recall change was {interval('phresh','A','B','recall')} points on PhreshPhish and {interval('expanded11','A','B','recall')} points in November. FPR improved on PhreshPhish and worsened in November. Generalization depends on the operating point and URL mix.

**RQ5 remained inconclusive as a general improvement.** With extended features, weighting changed PhreshPhish recall by {interval('phresh','B','D','recall')} points. Expanded November FPR changed by {interval('expanded11','B','D','fpr')} points. The weighting benefit for November false alarms did not establish a consistent improvement in recall and FPR across sources.

**RQ6 was supported for HTTP false alarms. Overall benefit and recall noninferiority remain inconclusive.** Removing the explicit flag changed expanded November recall by {interval('expanded11','D','E','recall')} points and overall FPR by {interval('expanded11','D','E','fpr')} points. PhreshPhish recall changed by {interval('phresh','D','E','recall')} points and overall FPR by {interval('phresh','D','E','fpr')} points. No recall noninferiority margin was prespecified. {link_ab}

## 10. Statistical analysis

The table gives seed-42 percentage-point changes and percentile 95% intervals. Each of 10,000 replicates samples whole domains with replacement and keeps both models' URLs and predictions together. Mixed-label domains stay intact. Identical vectors of paired domain counts can be sampled using their empirical multinomial frequencies. Intervals condition on fitted models and frozen thresholds. Secondary matched intervals also condition on the benchmark-selected cutoffs. The historical November replay separately uses its original within-class domain bootstrap. {link_ci}

{effects}

The following ranges describe {nseeds} evaluated domain splits per configuration. A population interval for future splits would require more independent runs. {link_eval}

{seedrange}

## 11. Discussion

Eliminating the explicit protocol flag greatly reduced changes caused by rewriting the scheme. A threshold calibrated to the same internal FPR still produced different external false-alarm burdens. On PhreshPhish, E cleared {-fp_change("phresh","http"):,} more benign HTTP URLs than D and flagged {fp_change("phresh","https"):,} more benign HTTPS URLs. In expanded November, it cleared {-fp_change("expanded11","http"):,} more HTTP URLs and flagged {fp_change("expanded11","https"):,} more HTTPS URLs. The scheme composition and the within-scheme error rates together determine the overall result. The existing data support investigating which groups bear the errors when a model changes.

## 12. Threats to validity

The external cohorts were examined in Phase 1. Ranked crawl domains supply presumed-benign labels, and the phishing feed selects records still online at snapshot time. Pilot and expanded samples share positives. Validation controls both stopping and the internal cutoff. External domains were excluded against the four available source files. Original fitting membership on internal validation is unknown for the shipped classifiers and their ensemble. Multiplicity across models, slices and metrics makes individual intervals exploratory. Subgroup composition, source formatting and sampling dates vary together.

## 13. Limitations

Original shipped training times and full fitting manifests remain unavailable. Batched inference excludes parsing and server overhead. SHAP and permutation results depend on samples and feature dependencies. The indirect score effect is conditional on changing the flag first. Fit timing and peak resident memory describe this host and the measured training process. {fits} fits took {seconds:.1f} cumulative fit-seconds and reached {maxrss/2**30:.2f} GiB process high-water RSS. {source('results/costs.csv','Cost measurements')}

{verify} {source('reproducibility/qa.json','Quality checks')}

## 14. Conclusions

{count_result} {model_result} Model dependence on the HTTPS flag is observable in both paired strings and saved crawl metadata. Additional structural features improved recall in the primary comparisons. Neither domain weighting nor removing the explicit protocol feature delivered uniform external gains. The shipped ensemble remains in production.

## 15. Proposed next experiments

Before another model decision, define the acceptable HTTP false-alarm rate and recall noninferiority margin, freeze thresholds, and register an independent temporal cohort with adequate benign HTTP and HTTPS strata. Record immutable training memberships and the crawl selection procedure. Evaluate the reviewed operating points on that cohort with paired domain intervals."""
    save(dest,'REPORT_PHASE_2.md','PhishGuard Phase 2 — Model interpretability and ablation study',body)
