# Publication readiness and related-work audit

**Status.** A reproducible retrospective methods study and a prospectively specified replication protocol are available. The independent temporal comparison has no results. A paper claiming independent superiority, deployment readiness, first discovery of a shortcut or a ceiling on lexical detection would exceed the evidence.

| Work verified against author or publisher record | Relevance and boundary |
| --- | --- |
| Justin Ma, Lawrence K. Saul, Stefan Savage and Geoffrey M. Voelker. *Beyond Blacklists: Learning to Detect Malicious Web Sites from Suspicious URLs*. KDD 2009, DOI 10.1145/1557019.1557153. [Authors’ paper](https://cseweb.ucsd.edu/~savage/papers/KDD09.pdf) | URL and hostname characteristics for malicious-site classification predate this study. Their features and task differ. |
| Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard Zemel, Wieland Brendel, Matthias Bethge and Felix A. Wichmann. *Shortcut learning in deep neural networks*. Nature Machine Intelligence 2, 2020, DOI 10.1038/s42256-020-00257-z. [Authors’ record](https://arxiv.org/abs/2004.07780) | The general mechanism is established. Our paired URL measurements demonstrate classifier sensitivity in specified settings. |
| Thomas Dalton, Hemanth Gowda, Girish Rao, Sachin Pargi, Alireza Hadj Khodabakhshi, Joseph Rombs, Stephan Jou and Manish Marwah. *PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark*. arXiv:2507.10854v2, first submitted July 2025, revised February 2026. [Authors’ manuscript](https://arxiv.org/abs/2507.10854) | Quality, leakage and base rates were studied directly for phishing. This audit credits the versioned preprint. Replaying its previously examined test metadata supplies no fresh replication population. |
| Ishaan Gulrajani and David Lopez-Paz. *In Search of Lost Domain Generalization*. ICLR 2021, arXiv:2007.01434. [Conference paper](https://openreview.net/pdf?id=lQdXeXDoWtI) | Choice of environment and selection rule matters. Four overlapping collection folds in this repository have limited external scope. |
| Feargus Pendlebury, Fabio Pierazzi, Roberto Jordaney, Johannes Kinder and Lorenzo Cavallaro. *TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time*. USENIX Security 2019. [Conference record](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury) | Spatial and temporal evaluation bias is established in malware research. Our historical aligned replays show analogous concerns under a different sampling process. |
| Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Q. Weinberger. *On Calibration of Modern Neural Networks*. ICML 2017, PMLR 70, 1321–1330. [Proceedings](https://proceedings.mlr.press/v70/guo17a.html) | Post-hoc calibration has extensive precedent. Our transfer comparison concerns a particular tree and a changing case-control mix. |
| Yaniv Ovadia, Emily Fertig, Jie Ren, Zachary Nado, D. Sculley, Sebastian Nowozin, Joshua Dillon, Balaji Lakshminarayanan and Jasper Snoek. *Can You Trust Your Model’s Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*. NeurIPS 2019, proceedings 32. [Proceedings](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) | Reliability under shift is an established problem. Results on this classifier supply development evidence about calibration transfer. |
| Xin Tong, Yang Feng and Jingyi Jessica Li. *Neyman-Pearson classification algorithms and NP receiver operating characteristics*. Science Advances 4(2), 2018, eaao1659. DOI 10.1126/sciadv.aao1659. [Open article](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) | Class-conditional error control has formal precedents. The implemented T5 approximation differs from the project's own registered resampling method. Its empirical results establish no such guarantee. |

The possible incremental contribution is the auditable connection between a source-aware split, a strictly scheme-invariant frozen candidate, paired archived captures, subgroup false-alarm budgets and a genuinely new temporal assessment. Only the retrospective components are complete. Replication on additional independent upstream collections, reliable benign adjudication, an authorized external run, and comparisons situated against current phishing benchmarks are necessary for broader claims. This focused bibliographic check establishes provenance and overlap with prior work; systematic priority or acceptance prospects remain undetermined.

## Provisional paper outline

*Beyond Domain-Disjoint Validation: Dataset Bias, Protocol Invariance, and Distribution Shift in URL-Based Phishing Detection*

1. Introduction — operational false alarms as a constraint.
2. Related work — lexical classification, shortcuts, calibration and temporal evaluation.
3. Problem formulation — population, native comparator and frozen operating point.
4. Dataset construction — provenance, domain and time separation, adjudication.
5. Baseline models — historical artifacts and exact replay.
6. Dataset-source and shortcut analysis — conditional probes and paired evidence.
7. Protocol-invariant representation — formal property and empirical trade-offs.
8. Robust training and threshold selection — historical internal selection and deviations.
9. Independent temporal evaluation — registered methods; results await custody and collection.
10. Discussion — conditional estimates, prevalence and consequences.
11. Limitations — upstream uncertainty, labels, clustering and power.
12. Conclusion — distinguish reproduced measurements from independent generalization.
