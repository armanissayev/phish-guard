# PhishGuard performance on previously unseen domains

## Methods

### Classifiers and prediction rule

We tested whether a single model could detect more phishing URLs than the shipped PhishGuard ensemble at a comparable false-positive rate. We scored stored URL strings offline. All models received lexical features calculated from the URL itself. The shipped models used 13 features, including scheme, URL and path length, character frequencies, entropy, and indicators of brand or keyword use.

The shipped ensemble consists of XGBoost, a support vector machine (SVM), and logistic regression. Each model predicts a class and assigns a score to that prediction. The ensemble returns the class from the model with the highest score. Ties follow the model order above. We also tested the original XGBoost model alone by applying a cutoff to its phishing-class score.[^1]

We trained a separate XGBoost candidate using the same 13 features and 12 additional measures of hostname, path, query, fragment, encoding, and port structure. Each training URL received a weight proportional to the inverse square root of its domain’s frequency. Training used up to 400 trees, maximum depth 6, learning rate 0.06, and an early-stopping window of 35 rounds on validation precision–recall area.

### Training data and domain separation

We pooled the four bundled CSV files. To identify duplicate URLs, we normalized hostnames, default ports, and empty paths, and removed fragments from the comparison key. We retained one original URL for scoring and dropped keys with conflicting labels. Training accepted HTTP, HTTPS, and schemeless URLs. A domain group comprised a registrable domain under the bundled ICANN Public Suffix List, with the exact hostname as a fallback.

We assigned 20% of domain groups to internal validation using a grouped random split with seed 42. Training and validation shared no domain groups. The candidate used the same feature extraction code for training and inference. We selected the cutoff that gave the highest validation recall at or below 5% FPR.

We report URL-level precision (the fraction of alerts that were phishing), recall (the fraction of phishing URLs detected), and false-positive rate (FPR, the fraction of benign URLs flagged). TP and FN count detected and missed phishing URLs. FP and TN count flagged and cleared benign URLs.

For the expanded November comparison at the frozen October cutoff, we estimated 95% percentile intervals for paired differences. We resampled domains with replacement within each class, kept each domain’s URLs and model predictions together, and used 10,000 bootstrap replicates (seed 42). The intervals condition on the selected cutoff.

### Evaluation cohorts and threshold selection

For the 2025 external evaluation, we used the URL metadata from the PhreshPhish test split. The source records span September 8 through December 16, 2025. We required an explicit HTTP or HTTPS scheme and removed any URL whose domain occurred in the four bundled training files. Historical training manifests for the shipped models were unavailable, so the overlap check covers the available files.[^2]

We applied the same eligibility rules to every model. At the ensemble’s observed FPR, we compared the newly trained candidate and each shipped component using deterministic cutoffs. A tied score could leave a component below the false-positive limit.[^3]

For the 2026 evaluation, October supplied threshold-validation data and November supplied test data. Phishing URLs came from PhishTank entries marked verified and online in the downloaded snapshot. We required verification by the end of the submission month and selected the earliest eligible submission per domain, breaking ties by URL hash.[^4]

We drew presumed-benign URLs from Common Crawl captures on Tranco-ranked domains. We excluded domains in the phishing feed and 403,518 groups from the training files or earlier evaluation source. October and November shared zero domains. The crawl indexes were CC-MAIN-2026-43 and CC-MAIN-2026-47.[^5] The Tranco lists were Y8JGG and JZWZY.[^6]

The pilot sampled one URL per benign domain from the top 250,000 Tranco ranks. The expanded study sampled the top 260,000 ranks and took up to four URLs per domain, matching the October and November counts for each scheme and path category. A homepage had an empty or root path and no query. A deep path had at least two nonempty segments. We accepted HTML captures with status 200 and HTTP redirects with a corresponding same-month HTTPS HTML capture at the same host, path, and query.

For each October cohort, we set the standalone XGBoost cutoff to allow as many false alarms as possible within the ensemble’s count and froze it before November scoring. We also used the November labels to choose a cutoff at matched FPR. This second comparison describes performance at equal false-alarm counts on that test set.

## Results

### Study population

The four training files contained 1,876,339 rows. Cleaning removed 1,998 invalid rows and 577,086 repeat observations. Fifteen normalized URL keys had conflicting labels. After those keys and their records were removed, 1,297,225 distinct URLs remained across 344,142 domains.

**Table 1. URL counts, phishing prevalence, and unique domain groups**

| Cohort | Phishing | Benign | Total URLs | Phishing % | Domains |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate training | 425,721 | 630,642 | 1,056,363 | 40.30% | 275,313 |
| Internal validation | 99,254 | 141,608 | 240,862 | 41.21% | 68,829 |
| PhreshPhish test | 43,511 | 52,458 | 95,969 | 45.34% | 58,952 |
| Pilot, October | 325 | 74 | 399 | 81.45% | 399 |
| Pilot, November | 1,265 | 60 | 1,325 | 95.47% | 1,325 |
| Expanded, October | 325 | 2,105 | 2,430 | 13.37% | 1,001 |
| Expanded, November | 1,265 | 2,105 | 3,370 | 37.54% | 1,920 |

The 2026 cohorts reused the monthly phishing samples. Counts across rows should not be added. Benign status in 2026 was inferred from crawl and ranking records.

Of 168,060 external PhreshPhish records, 1,552 lacked a valid HTTP(S) URL and 23 repeated an eligible URL. No eligible key had conflicting labels. Excluding 70,516 records on domains found in the training files left 95,969 URLs for evaluation.

### Candidate validation and external performance

The candidate completed 400 rounds. Its final validation area under the precision–recall curve was 0.96180. At its validation cutoff of 0.56279343, it caught 83,710 phishing URLs, missed 15,544, and flagged 7,078 benign URLs while clearing 134,530. Precision was 92.20%, recall was 84.34%, and FPR was 4.9983%.

**Table 2. PhreshPhish performance at the fixed and test-selected cutoffs**

| Classifier or cutoff | TP | FP | TN | FN | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped ensemble | 26,690 | 5,021 | 47,437 | 16,821 | 84.17% | 61.34% | 9.57% |
| Candidate, fixed | 33,359 | 12,964 | 39,494 | 10,152 | 72.01% | 76.67% | 24.71% |
| Candidate, matched | 23,942 | 5,021 | 47,437 | 19,569 | 82.66% | 55.03% | 9.57% |
| XGBoost | 28,880 | 4,812 | 47,646 | 14,631 | 85.72% | 66.37% | 9.17% |
| SVM | 17,936 | 5,021 | 47,437 | 25,575 | 78.13% | 41.22% | 9.57% |
| Logistic Regression | 17,887 | 5,021 | 47,437 | 25,624 | 78.08% | 41.11% | 9.57% |

The last three rows are shipped components tested alone. Cutoffs for these rows and the matched candidate used PhreshPhish labels. Tied XGBoost scores kept its attainable FPR below 9.57%.

### Where the classifiers disagreed

At the fixed cutoff, the candidate caught 6,669 more phishing URLs than the ensemble and flagged 7,943 more benign URLs. At the matched cutoff of 0.90360129, both flagged 5,021 benign URLs. The candidate then caught 2,748 fewer phishing URLs. Its recall fell 6.32 percentage points below the ensemble’s, and precision fell 1.50 points.

**Table 3. Paired alerts at 9.57% FPR on PhreshPhish**

| Which classifier flagged the URL | Phishing URLs | Phishing domains | Benign URLs |
| --- | ---: | ---: | ---: |
| Both | 15,897 | 8,769 | 1,576 |
| Ensemble only | 10,793 | 7,992 | 3,445 |
| Candidate only | 8,045 | 5,222 | 3,445 |
| Neither | 8,776 | 3,540 | 43,992 |

A domain can contribute URLs to several rows. The two models raised the same number of false alarms and shared only 1,576 of them.

Among the 10,793 phishing URLs caught only by the ensemble, the shipped XGBoost voted phishing on 10,165 (94.18%) and supplied the winning verdict on 7,992. The candidate had scored 6,249 of those URLs above its original validation cutoff. The higher matched cutoff removed them from its alerts. The other 4,544 were already below its original cutoff.

**Table 4. Recall and false-positive rate by URL scheme and path**

| URL group | Phishing URLs | Recall, ens. | Recall, cand. | Benign URLs | FPR, ens. | FPR, cand. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HTTP, all | 10,130 | 93.81% | 59.61% | 381 | 95.28% | 20.21% |
| Root | 5,128 | 100.00% | 78.14% | 114 | 100.00% | 18.42% |
| With path | 5,002 | 87.47% | 40.60% | 267 | 93.26% | 20.97% |
| HTTPS, all | 33,381 | 51.49% | 53.64% | 52,077 | 8.94% | 9.49% |
| Root | 14,873 | 73.78% | 60.72% | 6,923 | 16.26% | 15.40% |
| With path | 18,508 | 33.57% | 47.94% | 45,154 | 7.82% | 8.59% |

The indented rows partition each scheme. A nonempty path here can have one segment. The 2026 deep-path group requires at least two. Ens. = shipped ensemble. Cand. = matched candidate.

Only 381 of 52,458 benign URLs used HTTP (0.73%), compared with 10,130 of 43,511 phishing URLs (23.28%). That imbalance helped keep the overall ensemble FPR at 9.57% even though it flagged 363 of the 381 benign HTTP URLs.

### PhreshPhish error counts by URL and model

The ensemble-only detections were concentrated on root paths. The ensemble alone detected 6,197 root-path phishing URLs, and the candidate alone detected 3,134. Short URLs appeared frequently on both sides of the disagreement. Table 5 gives counts by each characteristic separately.

**Table 5. Phishing URLs by alert outcome at matched FPR**

| Characteristic | Both | Ensemble only | Candidate only | Neither |
| --- | ---: | ---: | ---: | ---: |
| Length ≤64 characters | 12,062 | 7,417 | 7,490 | 4,485 |
| 65–128 characters | 1,357 | 2,011 | 386 | 3,705 |
| 129–256 characters | 1,095 | 721 | 154 | 559 |
| 257+ characters | 1,383 | 644 | 15 | 27 |
| Root path | 9,904 | 6,197 | 3,134 | 766 |
| 1–2 path segments | 4,841 | 3,544 | 4,175 | 5,389 |
| 3+ path segments | 1,152 | 1,052 | 736 | 2,621 |
| Query absent | 13,057 | 9,427 | 6,731 | 7,841 |
| Query present | 2,840 | 1,366 | 1,314 | 935 |
| IP address | 245 | 0 | 7 | 2 |
| Private suffix | 291 | 61 | 2 | 29 |
| Other hostname | 15,361 | 10,732 | 8,036 | 8,745 |
| September 2025 | 551 | 384 | 894 | 1,229 |
| October 2025 | 10,620 | 7,005 | 4,925 | 6,225 |
| November 2025 | 4,726 | 3,404 | 2,226 | 1,322 |

Each characteristic partitions the same 43,511 phishing URLs. The September–November counts reflect phishing observations in the retained set. The full source also contains December records.

**Table 6. Component decisions on the 10,793 ensemble-only detections**

| Shipped model | Voted phishing | Supplied final verdict |
| --- | ---: | ---: |
| XGBoost | 10,165 | 7,992 |
| SVM | 6,373 | 1,544 |
| Logistic Regression | 6,100 | 1,257 |

All three models voted phishing on 5,460 of these URLs, two voted phishing on 925, and one voted phishing on 4,408. Each URL had exactly one winning model.

### Validation in October and testing in November 2026

Increasing the benign sample from 74 to 2,105 October URLs changed the ensemble’s validation FPR from 12.16% to 33.49%. That changed the false-alarm budget used to select the standalone XGBoost cutoff. The expanded October set drew its benign URLs from 676 domains and the expanded November set from 655.

**Table 7. October validation performance during cutoff selection**

| Classifier or cutoff | TP | FP | TN | FN | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot ensemble | 181 | 9 | 65 | 144 | 95.26% | 55.69% | 12.16% |
| Pilot XGBoost | 177 | 9 | 65 | 148 | 95.16% | 54.46% | 12.16% |
| Expanded ensemble | 181 | 705 | 1,400 | 144 | 20.43% | 55.69% | 33.49% |
| Expanded XGBoost | 182 | 703 | 1,402 | 143 | 20.56% | 56.00% | 33.40% |

The pilot XGBoost cutoff was 0.61316973. The expanded cutoff was 0.56044471. In the expanded sample, tied scores allowed 703 false alarms under the ensemble’s budget of 705.

**Table 8. November test performance on the pilot and expanded samples**

| Classifier or cutoff | TP | FP | TN | FN | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot ensemble | 760 | 12 | 48 | 505 | 98.45% | 60.08% | 20.00% |
| Pilot XGB, frozen | 750 | 10 | 50 | 515 | 98.68% | 59.29% | 16.67% |
| Pilot XGB, matched | 879 | 12 | 48 | 386 | 98.65% | 69.49% | 20.00% |
| Expanded ensemble | 760 | 693 | 1,412 | 505 | 52.31% | 60.08% | 32.92% |
| XGB, pilot cutoff | 750 | 664 | 1,441 | 515 | 53.04% | 59.29% | 31.54% |
| XGB, expanded cutoff | 777 | 682 | 1,423 | 488 | 53.26% | 61.42% | 32.40% |
| XGB, matched | 779 | 693 | 1,412 | 486 | 52.92% | 61.58% | 32.92% |

The last four rows use the expanded sample. XGB = shipped XGBoost alone. The November-matched cutoffs were 0.38939288 in the pilot and 0.55516362 in the expanded sample.

In the pilot, the frozen XGBoost cutoff caught 10 fewer phishing URLs than the ensemble, with two fewer false alarms. Matching the ensemble’s 12 false alarms on the same 60 benign URLs produced a gain of 119 detections. On the expanded sample, matching 693 false alarms produced a gain of 19 detections, or 1.50 percentage points of recall.

The expanded October cutoff produced 17 more detections and 11 fewer false alarms in November. Precision rose by 0.95 percentage points, recall rose by 1.34 points, and FPR fell by 0.52 points. The denominator for recall was the same 1,265 phishing URLs in every November comparison.

### False alarms on homepages and deeper paths

**Table 9. False positives by URL type on the expanded November test**

| Benign URL type | URLs | Ensemble | XGB, frozen | XGB, matched |
| --- | ---: | ---: | ---: | ---: |
| HTTP homepage | 178 | 178 (100.00%) | 178 (100.00%) | 178 (100.00%) |
| HTTP deep path | 265 | 256 (96.60%) | 257 (96.98%) | 257 (96.98%) |
| HTTPS homepage | 590 | 158 (26.78%) | 169 (28.64%) | 180 (30.51%) |
| HTTPS deep path | 1,072 | 101 (9.42%) | 78 (7.28%) | 78 (7.28%) |

Each model column gives false alarms and the percentage of benign URLs flagged in that row. The expanded October cohort had identical stratum sizes. Its negatives included 143 HTTP redirects, compared with 101 in November.

At the frozen cutoff, XGBoost flagged 23 fewer deep HTTPS paths, 11 more HTTPS homepages, and one more deep HTTP path than the ensemble. Both models flagged all 178 presumed-benign HTTP homepages.

## Discussion

We retained the shipped ensemble. The newly trained candidate improved recall at its original cutoff, but its external false-positive rate rose to 24.71%. At the ensemble’s 9.57% FPR on the same URLs, the candidate lost 2,748 detections. Its internal 5% false-alarm target did not carry over to an external benchmark.

The original XGBoost model alone showed a smaller, more favorable trade-off in the expanded November test. For the frozen cutoff, paired 95% confidence intervals for the changes in precision, recall, and FPR were −0.12 to +2.05, −0.40 to +3.08, and −1.62 to +0.52 percentage points, respectively. Each interval includes zero. The sample therefore supports a modest observed gain, with uncertainty about its direction on other domains.

The most consistent error was the frequency of false alarms on HTTP homepages. HTTP URLs accounted for less than 1% of the PhreshPhish negatives, while HTTP URLs made up 443 of 2,105 expanded November negatives (21.05%). These benchmarks answer different questions. Their rates cannot isolate a time trend because the sources and the mix of URLs changed together.

Precision also depends on how common phishing is in the sample. Phishing accounted for 95.47% of the November pilot and 37.54% of the expanded test. The pilot’s high precision cannot be read as expected accuracy in live use. Ranked domains can host compromised pages, and the phishing feed favors reports still online at snapshot time. The cohort design and these label limitations constrain any estimate of real-world performance.

[^1]: Arman Issayev, [PhishGuard](https://github.com/armanissayev/phish-guard/tree/c964152b382d3521e0c941a4f5762809b1c79ec8), repository snapshot c964152, backend model artifacts and prediction rule.

[^2]: Thomas Dalton et al., [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish), test dataset, revision eca603e0.

[^3]: aI-area, [PhishDetecting](https://github.com/aI-area/PhishDetecting/tree/aedc3dd65fd92a187f5c174cd8a93a89588a98f6/dataset/PhreshPhish), PhreshPhish URL metadata export, revision aedc3dd6, test_url_metadata.csv.gz.

[^4]: PhishTank, [Developer Information](https://phishtank.org/developer_info.php), online-valid feed and CSV field definitions.

[^5]: Common Crawl, [Index Server](https://index.commoncrawl.org/), October and November 2026 URL indexes.

[^6]: Victor Le Pochat et al., [Tranco](https://tranco-list.eu/), domain rankings for October 15 and November 15, 2026.
