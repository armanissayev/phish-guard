# Training and benchmark distributions

Explicit HTTP occurred in 28.59% of phishing training rows and 2.57% of benign training rows. In dataset1 all retained benign rows used HTTPS. Dataset3 contributed phishing rows only. Source formatting is therefore a plausible contributor to the observed class association. Causality and upstream sampling fractions are unknown.

| Cohort | HTTP among benign | HTTP among phishing | Schemeless among benign | Schemeless among phishing |
| --- | --- | --- | --- | --- |
| dataset1 | 0.00% | 93.78% | 0.00% | 0.00% |
| dataset2 | 0.00% | 0.09% | 100.00% | 99.91% |
| dataset3 | — | 10.73% | — | 0.00% |
| dataset4 | 4.70% | 15.14% | 92.01% | 56.61% |
| pool | 2.60% | 28.51% | 50.88% | 40.86% |
| train | 2.57% | 28.59% | 50.97% | 40.87% |
| validation | 2.73% | 28.16% | 50.48% | 40.81% |
| phresh | 0.73% | 23.28% | 0.00% | 0.00% |
| pilot10 | 5.41% | 15.38% | 0.00% | 0.00% |
| pilot11 | 8.33% | 25.77% | 0.00% | 0.00% |
| expanded10 | 21.05% | 15.38% | 0.00% | 0.00% |
| expanded11 | 21.05% | 25.77% | 0.00% | 0.00% |

A dash indicates an absent class. Each individual file was independently cleaned before profiling. The pool was cleaned after concatenation in filename order, so the four retained source counts cannot be added. URL-level proportions overweight frequent domains by design. The historical is_https feature tests a literal lowercase prefix and can be zero for a schemeless string.

| Training characteristic | Benign mean / median | Phishing mean / median |
| --- | --- | --- |
| url_length | 51.59 / 46.00 | 52.22 / 36.00 |
| hostname_length | 17.66 / 16.00 | 21.87 / 19.00 |
| path_length | 35.10 / 31.00 | 24.88 / 17.00 |
| entropy | 4.22 / 4.23 | 4.10 / 4.09 |
| num_subdomains | 1.11 / 0.00 | 1.18 / 1.00 |
| has_suspicious_keywords | 0.00 / 0.00 | 0.13 / 0.00 |
| domain_frequency | 3513.57 / 109.00 | 902.68 / 4.00 |
| num_parameters | 0.19 / 0.00 | 0.29 / 0.00 |
| host_label_count | 2.82 / 3.00 | 2.91 / 3.00 |
| longest_path_segment | 17.93 / 13.00 | 8.60 / 5.00 |

Domain frequency counts retained URLs on the same registrable domain within each analysis cohort. The weighting experiment uses training counts only. Hostname length uses parsed host characters. The original num_subdomains counts dots in the production authority string and is sensitive to schemeless parsing. The feature table also includes percentiles, character entropy, keyword indicators, ports and query structure. Pearson correlations with binary phishing labels are point-biserial. Constant features or absent classes have undefined correlations and standardized differences. [Class-conditional statistics](results/dataset_statistics.csv) · [Standardized differences](results/class_differences.csv) · [Label correlations](results/label_correlations.csv) · [Pooled feature correlations](results/feature_correlations.csv)

![Class-conditional protocol and URL-length distributions](results/distributions.png)
