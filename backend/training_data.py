import csv
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
from urllib.parse import SplitResult, urlsplit, urlunsplit

from sklearn.model_selection import GroupShuffleSplit
from tldextract import TLDExtract


DATA_DIR = Path(__file__).resolve().parent / "data"
LABELS = {"phishing": 0, "legitimate": 1}
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
SUFFIXES = TLDExtract(cache_dir=None, suffix_list_urls=())


class Sample(NamedTuple):
    url: str
    label: str
    domain: str


def training_urls(directory: Path = DATA_DIR) -> Iterator[tuple[str, str]]:
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise ValueError(f"No training CSVs in {directory}")
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not {"url", "type"}.issubset(rows.fieldnames or ()):
                raise ValueError(f"{path.name} must have url and type columns")
            for row in rows:
                yield row["url"] or "", row["type"]


def url_parts(url: str) -> tuple[SplitResult, str]:
    url = url.strip()
    explicit_authority = url.startswith("//") or SCHEME.match(url)
    parsed = urlsplit(url if explicit_authority else "//" + url)
    hostname = (parsed.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
    if not hostname or any(char.isspace() for char in hostname):
        raise ValueError("URL has no valid hostname")
    return parsed, hostname


@lru_cache(maxsize=65536)
def registrable_domain(hostname: str) -> str:
    return SUFFIXES(hostname).top_domain_under_public_suffix or hostname


def training_domains(directory: Path) -> set[str]:
    domains = set()
    for url, _ in training_urls(directory):
        try:
            _, hostname = url_parts(url)
        except ValueError:
            continue
        domains.add(registrable_domain(hostname))
    return domains


def normalized_url(parsed: SplitResult, hostname: str) -> str:
    authority = f"[{hostname}]" if ":" in hostname else hostname
    port = parsed.port
    if port is not None and port != {"http": 80, "https": 443}.get(parsed.scheme):
        authority += f":{port}"
    user_info, separator, _ = parsed.netloc.rpartition("@")
    return urlunsplit((parsed.scheme, user_info + separator + authority,
                       parsed.path or "/", parsed.query, ""))


def deduplicate_urls(
    rows: Iterable[tuple[str, str]], *, require_scheme: bool = False
) -> tuple[list[Sample], Counter]:
    samples = {}
    conflicts = set()
    counts = Counter()
    schemes = {"http", "https"} if require_scheme else {"", "http", "https"}
    for url, label in rows:
        counts["input"] += 1
        if label not in LABELS:
            raise ValueError(f"Unsupported label: {label!r}")
        try:
            parsed, hostname = url_parts(url)
            if parsed.scheme not in schemes:
                raise ValueError("Unsupported URL scheme")
            key = normalized_url(parsed, hostname)
        except ValueError:
            counts["invalid"] += 1
            continue

        previous = samples.get(key)
        if key in conflicts:
            counts["duplicates"] += 1
        elif previous is None:
            samples[key] = Sample(url.strip(), label, registrable_domain(hostname))
        elif previous.label == label:
            counts["duplicates"] += 1
        else:
            del samples[key]
            conflicts.add(key)
            counts["conflicting_keys"] += 1
    return list(samples.values()), counts


def domain_split(groups: Sequence[str]):
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    return next(split.split(groups, groups=groups))
