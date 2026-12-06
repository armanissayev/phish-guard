# Model interpretability

The global sample comprised 2,048 randomly selected PhreshPhish URLs (seed 42). Production ensemble and saved candidate decisions disagreed on 25.98%. The explicit scheme flag had the largest mean absolute TreeSHAP contribution for the shipped XGBoost. The longest path segment led for the candidate. Keyword presence led by normalized tree gain for both. These quantities answer different questions.

| Model | Method | Highest two features (values) |
| --- | --- | --- |
| XGBoost | normalized_gain | has_suspicious_keywords (0.590), domain_length (0.068) |
| XGBoost | mean_absolute_tree_shap | is_https (1.447), domain_length (0.967) |
| XGBoost | permutation_drop_ap | num_special_chars (0.112), is_https (0.100) |
| SVM | permutation_drop_ap | url_length (0.147), num_special_chars (0.092) |
| LR | permutation_drop_ap | url_length (0.155), num_special_chars (0.110) |
| candidate | normalized_gain | has_suspicious_keywords (0.360), host_digit_count (0.080) |
| candidate | mean_absolute_tree_shap | longest_path_segment (0.922), is_https (0.714) |
| candidate | permutation_drop_ap | path_length (0.069), domain_length (0.061) |
| ensemble | permutation_drop_ap | url_length (0.194), num_special_chars (0.115) |

TreeSHAP uses the fitted tree-path distribution and expresses contributions in phishing log odds. The shipped model's class orientation was reversed for this purpose. Gain is normalized average split gain. Permutation uses three seeded shuffles of one column and measures the drop in average precision. Single-class subsets use the drop in the mean score for the true class. Each HTTP, HTTPS, phishing and benign view was sampled separately using seed 42. Views can overlap. The HTTP and phishing samples shared 28 rows. [Sample intersections](interpretability/sample_overlap.csv) Correlated columns can share attribution, and permutation can produce implausible feature combinations. [All five models and subgroup estimates](results/feature_importance.csv)

The logistic estimator consumes raw columns. Its coefficients were oriented toward phishing and multiplied by each feature's sample standard deviation to compare units. Local tree explanations use the median-scoring sampled false positive and false negative per model. One-feature-at-the-median score changes describe individual errors across all five decision rules. They need not add to the total score. The ensemble chooses the most confident component, including its original tie order. [Local TreeSHAP contributions](interpretability/local_errors.csv) · [Local score changes](interpretability/local_feature_checks.csv) · [Component selection](interpretability/ensemble_selection.csv) · [Paired disagreements](interpretability/disagreement.csv)

![Global permutation importance](interpretability/importance.png)

[Shipped SHAP summary](interpretability/shap-summary-XGBoost.png) · [Candidate SHAP summary](interpretability/shap-summary-candidate.png) · [Shipped dependence plots](interpretability/shap-dependence-XGBoost.png) · [Candidate dependence plots](interpretability/shap-dependence-candidate.png)
