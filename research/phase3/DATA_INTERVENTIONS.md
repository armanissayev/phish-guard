# Training-data interventions

Source and domain weights use inverse square roots of the corresponding fit frequencies. Source mass is fractional for multi-source rows. The cell method uses source, class, scheme and homepage status, clips relative cell factors to [0.2, 5] and normalizes the fit weights to mean one. Balanced and uniform subsampling each retain half of the original fit rows. Combining source weighting with mining advanced at seed 42 only after each individual intervention ranked above the F reference.

| Fit | Phresh recall / FPR | November recall / FPR | Fit ESS |
| --- | --- | --- | --- |
| E | 64.93% / 10.15% | 68.38% / 17.48% | 100,000 |
| F | 65.55% / 10.66% | 69.57% / 16.06% | 60,899 |
| source | 63.67% / 9.74% | 67.11% / 18.00% | 89,522 |
| joint | 66.16% / 11.57% | 68.54% / 16.77% | 57,952 |
| balance | 66.26% / 10.42% | 69.88% / 15.58% | 70,523 |
| subsample | 65.75% / 10.10% | 69.64% / 15.87% | 50,000 |
| size_control | 63.84% / 10.13% | 69.17% / 17.62% | 50,000 |
| mined | 64.37% / 10.79% | 68.93% / 15.39% | 63,002 |
| combined_source | 64.88% / 9.67% | 67.51% / 17.10% | 91,917 |

The independently dated Debian 12.0 Homepage catalog yielded 2,421 additional presumed-benign keys on 1,779 nonoverlapping domains. Metadata were parsed offline. A check removing the later full PhishTank feed from exclusion produced the identical selected-key digest. The reproducible mining stage uses only source and development-domain membership exclusions. Their status is supported by a maintainer reference; none was independently adjudicated benign. No verified-only mining estimate is available. Eligible modes include HTTP home/deep paths, authentication, long strings, query-heavy strings, security keywords and brand strings. Stratum counts can overlap. The ranked-crawl HTML-200 versus redirect slice is a sensitivity check on the quality of evidence that a page existed; either label can still be wrong.

[Catalog date, digest and selection counts](data_interventions/mining.json) · [Immutable selected key and domain hashes](data_interventions/mined_membership.csv) · [Effective distributions](data_interventions/composition-42.csv) · [Crawl evidence sensitivity](data_interventions/label_quality.csv) · [Debian release archive](https://snapshot.debian.org/archive/debian/20230612T000000Z/dists/bookworm/)
