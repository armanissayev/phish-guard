# Scheme-independent URL features

The extractor parses the authority, path and query consistently for schemeless and explicit web URLs. It drops the scheme and fragment and preserves explicit port presence and numeric value, even for 80 and 443. Thus changing only the scheme keeps the entire vector fixed. Host, path, query, structural counts and string statistics retain legitimate correlations. Entropies are in bits; keyword and brand indicators use the fixed lists in the extractor. The digit ratio divides by at least one letter. Userinfo contributes a presence flag.

The 23 columns, in frozen order, are host_length, path_length, query_length, host_entropy, path_entropy, query_entropy, host_digits, host_hyphens, host_labels, longest_label, path_segments, longest_segment, digit_letter_ratio, query_parameters, percent_escapes, keyword, brand, ip_literal, explicit_port, port_number, userinfo, special_fraction, digit_fraction. Missing schemes use authority parsing. Invalid records follow the audited exclusion policy. Legacy representations retain their earlier parsing behavior.

A standardized logistic diagnostic predicted observed HTTPS on 15,872 held-out explicitly schemed URLs with AUC 0.772 for invariant features and 0.921 for the no-flag features. These correlations coexist with exact equality under paired scheme replacement. The property test exercises 1,200 seeded host/path/port/query/fragment combinations. Capture pairs can differ in served content. Synthetic flips measure classifier response to strings only.

[Protocol diagnostic](protocol_invariant/probe.csv) · [Synthetic and capture flip rates and score changes](protocol_invariant/pairs.csv) · [Feature extraction and inference times](results/latency.csv) · [Implementation](data.py)
