import math
import re
from collections.abc import Iterable
from itertools import batched
from operator import itemgetter
from typing import Any, Dict
from urllib.parse import urlparse, urlsplit

import pandas as pd


FEATURE_COLUMNS = (
    'is_https', 'url_length', 'num_subdomains', 'has_at_symbol', 'num_special_chars',
    'has_suspicious_keywords', 'digit_letter_ratio', 'entropy', 'domain_length',
    'num_parameters', 'num_hyphens_in_domain', 'similar_to_brand', 'path_length',
)

CANDIDATE_FEATURE_COLUMNS = FEATURE_COLUMNS + (
    'host_label_count', 'longest_host_label', 'host_digit_count',
    'host_separator_count', 'path_segment_count', 'longest_path_segment',
    'path_digit_count', 'path_separator_count', 'query_length',
    'fragment_length', 'pct_encoded_count', 'explicit_port',
)
PCT_ENCODED = re.compile(r'%[0-9a-fA-F]{2}')
AUTHORITY = re.compile(r'^(?:[a-zA-Z][a-zA-Z0-9+.-]*:)?//')


def extract_url_features(url: str) -> Dict[str, Any]:
    features = {}

    # Raw URL
    features['raw_url'] = url

    # Parse the URL
    try:
        parsed_url = urlparse(url)
        domain = parsed_url.netloc
    except:
        parsed_url = None
        domain = ""

    # Raw domain
    features['raw_domain'] = domain

    # Check if HTTPS
    features['is_https'] = 1 if url.startswith('https://') else 0

    # URL Length
    features['url_length'] = len(url)

    # Number of Subdomains
    subdomains = domain.split('.')
    features['num_subdomains'] = len(subdomains) - 1 if len(subdomains) > 1 else 0

    # Presence of @ Symbol
    features['has_at_symbol'] = 1 if '@' in url else 0

    # Number of Special Characters
    special_chars = re.findall(r'[^a-zA-Z0-9.]', url)
    features['num_special_chars'] = len(special_chars)

    # Presence of Suspicious Keywords
    suspicious_keywords = ['login', 'secure', 'account', 'banking', 'confirm', 'verify', 'paypal', 'password']
    features['has_suspicious_keywords'] = 0
    for keyword in suspicious_keywords:
        if keyword in url.lower():
            features['has_suspicious_keywords'] = 1
            break

    # Ratio of Digits to Letters
    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)
    features['digit_letter_ratio'] = digits / letters if letters > 0 else 0

    # Entropy of URL String
    if url:
        prob = [float(url.count(c)) / len(url) for c in set(url)]
        features['entropy'] = -sum(p * math.log(p, 2) for p in prob)
    else:
        features['entropy'] = 0

    # Length of Domain Name
    features['domain_length'] = len(domain)

    # Count of URL Parameters
    features['num_parameters'] = url.count('&') + 1 if '?' in url else 0

    # Number of Hyphens in Domain
    features['num_hyphens_in_domain'] = domain.count('-')

    # Top-Level Domain (TLD)
    features['tld'] = domain.split('.')[-1] if domain and len(domain.split('.')) > 1 else ""

    # Is Domain Similar to Popular Brand
    popular_brands = ['google', 'facebook', 'amazon', 'apple', 'microsoft', 'paypal', 'yahoo', 'instagram']
    features['similar_to_brand'] = 0
    domain_without_tld = '.'.join(domain.split('.')[:-1]) if domain and len(domain.split('.')) > 1 else domain
    for brand in popular_brands:
        if brand in domain_without_tld.lower() and brand != domain_without_tld.lower():
            features['similar_to_brand'] = 1
            break

    # URL Path Length
    features['path_length'] = len(parsed_url.path) if parsed_url and parsed_url.path else 0

    return features

def feature_frame(urls: Iterable[str]) -> pd.DataFrame:
    numeric_features = itemgetter(*FEATURE_COLUMNS)
    rows = (numeric_features(extract_url_features(url)) for url in urls)
    return pd.DataFrame.from_records(rows, columns=FEATURE_COLUMNS)


def candidate_feature_frame(urls: Iterable[str]) -> pd.DataFrame:
    numeric_features = itemgetter(*FEATURE_COLUMNS)

    def extract(url: str) -> tuple:
        parsed = urlsplit(url if AUTHORITY.match(url) else '//' + url)
        host = (parsed.hostname or '').rstrip('.')
        host_labels = host.split('.') if host else []
        path_segments = [segment for segment in parsed.path.split('/') if segment]
        return numeric_features(extract_url_features(url)) + (
            len(host_labels),
            max(map(len, host_labels), default=0),
            sum(char.isdigit() for char in host),
            host.count('-') + host.count('_'),
            len(path_segments),
            max(map(len, path_segments), default=0),
            sum(char.isdigit() for char in parsed.path),
            parsed.path.count('-') + parsed.path.count('_') + parsed.path.count('.'),
            len(parsed.query),
            len(parsed.fragment),
            len(PCT_ENCODED.findall(url)),
            int(parsed.port is not None),
        )

    frames = [
        pd.DataFrame.from_records(map(extract, batch), columns=CANDIDATE_FEATURE_COLUMNS)
        .astype('float32')
        for batch in batched(urls, 8192)
    ]
    return pd.concat(frames, ignore_index=True)
