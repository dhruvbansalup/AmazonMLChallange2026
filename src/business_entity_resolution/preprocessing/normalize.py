"""
Business Entity Resolution — Preprocessing and Normalization Pipeline
ML Challenge 2026

This module provides reusable, high-performance normalization utilities
for business names and addresses across US, India, and France.
It handles Unicode normalization, punctuation/separators, whitespace,
numeric/postal extraction, legal suffix normalization, tokenization,
and character n-gram generation without over-normalizing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple, Dict, Any


# ---------------------------------------------------------------------------
# Constants & Reference Mappings
# ---------------------------------------------------------------------------

# Common legal suffixes across US, India, France (lowercased)
LEGAL_SUFFIXES_US = {
    "inc", "incorporated", "llc", "l l c", "l.l.c.", "limited liability company",
    "corp", "corporation", "co", "company", "ltd", "limited", "lp", "l.p.",
    "llp", "l.l.p.", "pllc", "p.l.l.c.", "pa", "p.a.", "pc", "p.c."
}

LEGAL_SUFFIXES_INDIA = {
    "pvt ltd", "pvt. ltd.", "pvt limited", "private limited", "p. ltd",
    "pvt ltd.", "ltd", "limited", "llp", "l.l.p.", "opc", "enterprises",
    "services", "industries", "associates", "sons", "and sons", "& sons",
    "proprietorship", "firm", "solutions", "technologies", "infotech"
}

LEGAL_SUFFIXES_FRANCE = {
    "sarl", "s.a.r.l.", "sasu", "s.a.s.u.", "sas", "s.a.s.", "sa", "s.a.",
    "eurl", "e.u.r.l.", "snc", "s.n.c.", "sci", "s.c.i.", "ei", "sca", "gie"
}

ALL_LEGAL_SUFFIXES = (
    LEGAL_SUFFIXES_US | LEGAL_SUFFIXES_INDIA | LEGAL_SUFFIXES_FRANCE
)

# Common address abbreviations (token-level mapping)
ADDRESS_ABBREVIATIONS = {
    "st": "street",
    "str": "street",
    "rd": "road",
    "ave": "avenue",
    "av": "avenue",
    "blvd": "boulevard",
    "bd": "boulevard",
    "dr": "drive",
    "ln": "lane",
    "ct": "court",
    "pl": "place",
    "pkwy": "parkway",
    "hwy": "highway",
    "sq": "square",
    "terr": "terrace",
    "ter": "terrace",
    "apt": "apartment",
    "ste": "suite",
    "fl": "floor",
    "bldg": "building",
    "opp": "opposite",
    "nr": "near",
    "sect": "sector",
    "sec": "sector",
    "ph": "phase",
    "no": "number",
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
    "r": "rue",
}

# Regex patterns
RE_WHITESPACE = re.compile(r"[\s\u00a0\u2000-\u200b\u2028\u2029]+")
RE_AMPERSAND = re.compile(r"(?<=\S)&(?=\S)|&")
RE_SEPARATORS = re.compile(r"[|/\\_~;]")
RE_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
RE_STANDALONE_HYPHEN = re.compile(r"(?<=\s)-(?=\s)|^-|-$")
RE_NUMERIC_TOKENS = re.compile(r"\b\d+(?:[-/]\d+)?\b|\b[a-zA-Z]*\d+[a-zA-Z0-9]*\b")
RE_HOUSE_NUMBER = re.compile(
    r"^\s*([a-zA-Z0-9]+(?:\([a-zA-Z0-9]+\))?(?:[-/][a-zA-Z0-9]+)?(?:\s+(?:bis|ter))?)(?:[\s,.-]|$)"
)
RE_POSTAL_IN = re.compile(r"\b[1-9]\d{5}\b")
RE_POSTAL_US = re.compile(r"\b\d{5}(?:-\d{4})?\b")
RE_POSTAL_FR = re.compile(r"\b\d{5}\b")


# ---------------------------------------------------------------------------
# Core Text Normalization Functions
# ---------------------------------------------------------------------------

def normalize_unicode(text: str, strip_accents: bool = True) -> str:
    """
    Apply Unicode normalization (NFKD).
    If strip_accents is True, removes Latin/European combining diacritical marks
    (e.g., É -> E, ô -> o) while strictly preserving non-Latin scripts (Tamil,
    Devanagari, Kannada, etc. where combining marks represent essential vowels/matras).
    """
    if not text:
        return ""
    nfkd = unicodedata.normalize("NFKD", text)
    if strip_accents:
        # Only strip Latin/Greek/Cyrillic combining marks (< 0x0900)
        nfkd = "".join(
            c for c in nfkd
            if not (unicodedata.combining(c) and ord(c) < 0x0900)
        )
    return unicodedata.normalize("NFC", nfkd)


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace variants, tabs, and non-breaking spaces into single space."""
    if not text:
        return ""
    return RE_WHITESPACE.sub(" ", text).strip()


def normalize_separators(text: str) -> str:
    """
    Standardize common separators:
    - '&' -> ' and '
    - en-dash, em-dash -> standard hyphen '-'
    - slashes, pipes, semicolons -> spaces
    """
    if not text:
        return ""
    text = RE_AMPERSAND.sub(" and ", text)
    text = RE_DASHES.sub("-", text)
    text = RE_SEPARATORS.sub(" ", text)
    return text


def strip_punctuation(text: str, preserve_hyphen: bool = True) -> str:
    """
    Convert punctuation to spaces while preserving:
    - Letters in all languages (Latin, Indic, etc. - category L*)
    - Numbers (category N*)
    - Indic and other vowel signs / matras (category M*)
    - Connector punctuation / underscores (category Pc)
    - Hyphens when preserve_hyphen is True
    """
    out = []
    for c in text:
        if c.isspace():
            out.append(" ")
        elif preserve_hyphen and c == "-":
            out.append("-")
        else:
            cat = unicodedata.category(c)
            if cat[0] in ("L", "N", "M") or cat == "Pc":
                out.append(c)
            else:
                out.append(" ")
    return "".join(out)


def clean_text(
    text: str,
    lowercase: bool = True,
    strip_accents: bool = True,
    preserve_hyphen: bool = True
) -> str:
    """
    Standard cleaning routine:
    1. Unicode normalization (accents stripped for Latin, preserved for Indic)
    2. Lowercase conversion
    3. Separator standardization ('&' -> 'and')
    4. Punctuation removal (preserving alphanumeric and relevant hyphens)
    5. Whitespace normalization
    """
    if not text:
        return ""

    # Check for placeholder string 'null' or 'none'
    if text.strip().lower() in {"null", "none", "nan"}:
        return ""

    text = normalize_unicode(text, strip_accents=strip_accents)
    if lowercase:
        text = text.lower()

    text = normalize_separators(text)
    text = strip_punctuation(text, preserve_hyphen=preserve_hyphen)

    if preserve_hyphen:
        # Strip isolated/standalone hyphens surrounded by whitespace
        text = RE_STANDALONE_HYPHEN.sub(" ", text)

    return normalize_whitespace(text)


def tokenize(text: str) -> List[str]:
    """Tokenize cleaned text into word tokens."""
    if not text:
        return []
    return [t for t in text.split(" ") if t]


# ---------------------------------------------------------------------------
# Numeric & Address Token Extraction
# ---------------------------------------------------------------------------

def extract_numeric_tokens(text: str) -> List[str]:
    """Extract all standalone numbers and alphanumeric tokens containing digits."""
    if not text:
        return []
    matches = RE_NUMERIC_TOKENS.findall(text)
    return [m for m in matches if any(c.isdigit() for c in m)]


def extract_postal_code(text: str, country: Optional[str] = None) -> Optional[str]:
    """
    Extract postal / PIN code based on country context:
    - India: 6-digit PIN (e.g. 600004, 201001)
    - US: 5-digit ZIP or ZIP+4 (e.g. 61604, 61604-1234)
    - France: 5-digit code postal (e.g. 33000, 75001)
    """
    if not text:
        return None

    if country == "India":
        m = RE_POSTAL_IN.findall(text)
        return m[-1] if m else None
    elif country == "US":
        m = RE_POSTAL_US.findall(text)
        return m[-1] if m else None
    elif country == "France":
        m = RE_POSTAL_FR.findall(text)
        return m[-1] if m else None
    else:
        # Country unspecified: prefer 6-digit then 5-digit
        m6 = RE_POSTAL_IN.findall(text)
        if m6:
            return m6[-1]
        m5 = RE_POSTAL_US.findall(text)
        if m5:
            return m5[-1]
        return None


def extract_house_number(text: str) -> Optional[str]:
    """
    Extract building/house/plot number typically found at the beginning of an address.
    Matches formats like: '3315', '1056-1060', '6(29)', 'AF-684', 'E-3A', '5 bis'.
    """
    if not text:
        return None
    m = RE_HOUSE_NUMBER.match(text)
    if m:
        candidate = m.group(1).strip()
        # Ensure it contains at least one digit
        if any(c.isdigit() for c in candidate):
            return candidate.lower()
    return None


def standardize_address_tokens(tokens: List[str]) -> List[str]:
    """Map common street/address abbreviations to canonical forms."""
    return [ADDRESS_ABBREVIATIONS.get(t, t) for t in tokens]


# ---------------------------------------------------------------------------
# Business Name Legal Suffix Processing
# ---------------------------------------------------------------------------

def extract_legal_suffix(text: str) -> Tuple[str, Optional[str]]:
    """
    Extract legal entity suffix from business name.
    Returns (base_name, extracted_suffix).
    Example: 'Acme Logistics Pvt Ltd' -> ('Acme Logistics', 'pvt ltd')
    """
    if not text:
        return "", None

    cleaned = clean_text(text)
    words = cleaned.split()
    if not words:
        return "", None

    # Check multi-word suffixes first (e.g. 'private limited', 'pvt ltd', 'limited liability company')
    for n in (4, 3, 2):
        if len(words) > n:
            tail = " ".join(words[-n:])
            if tail in ALL_LEGAL_SUFFIXES:
                base = " ".join(words[:-n])
                return base, tail

    # Check single-word suffix
    if len(words) > 1 and words[-1] in ALL_LEGAL_SUFFIXES:
        return " ".join(words[:-1]), words[-1]

    return cleaned, None


# ---------------------------------------------------------------------------
# Character N-gram Utilities
# ---------------------------------------------------------------------------

def get_char_ngrams(
    text: str,
    n: int = 3,
    pad: bool = True,
    pad_char: str = " "
) -> List[str]:
    """
    Generate character n-grams from text.
    If pad is True, adds (n-1) padding characters at beginning and end.
    """
    if not text:
        return []
    s = text
    if pad:
        padding = pad_char * (n - 1)
        s = f"{padding}{text}{padding}"
    if len(s) < n:
        return [s]
    return [s[i : i + n] for i in range(len(s) - n + 1)]


def get_char_ngram_set(text: str, n: int = 3, pad: bool = True) -> Set[str]:
    """Return set of unique character n-grams."""
    return set(get_char_ngrams(text, n=n, pad=pad))


def get_char_ngram_string(text: str, n: int = 3, pad: bool = True) -> str:
    """Return space-separated string of character n-grams (compatible with CountVectorizer/TF-IDF)."""
    return " ".join(get_char_ngrams(text, n=n, pad=pad))


# ---------------------------------------------------------------------------
# Dataclasses & Unified Normalizer
# ---------------------------------------------------------------------------

@dataclass
class NormalizedName:
    raw: str
    clean: str
    base_name: str
    tokens: List[str]
    legal_suffix: Optional[str]
    char_3grams: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw": self.raw,
            "clean": self.clean,
            "base_name": self.base_name,
            "tokens": self.tokens,
            "legal_suffix": self.legal_suffix,
            "char_3grams_sample": self.char_3grams[:10],
        }


@dataclass
class NormalizedAddress:
    raw: str
    clean: str
    tokens: List[str]
    standardized_tokens: List[str]
    numeric_tokens: List[str]
    house_number: Optional[str]
    postal_code: Optional[str]
    country: Optional[str]
    char_3grams: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw": self.raw,
            "clean": self.clean,
            "tokens": self.tokens,
            "standardized_tokens": self.standardized_tokens,
            "numeric_tokens": self.numeric_tokens,
            "house_number": self.house_number,
            "postal_code": self.postal_code,
            "country": self.country,
            "char_3grams_sample": self.char_3grams[:10],
        }


@dataclass
class NormalizedRecord:
    entity_id: str
    name: NormalizedName
    address: NormalizedAddress
    country: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "country": self.country,
            "name": self.name.to_dict(),
            "address": self.address.to_dict(),
        }


class EntityNormalizer:
    """
    High-throughput reusable normalizer for business entity records.
    Provides methods to normalize business names, addresses, and full records.
    """

    def __init__(self, strip_accents: bool = True, ngram_size: int = 3):
        self.strip_accents = strip_accents
        self.ngram_size = ngram_size

    def normalize_name(self, name: str) -> NormalizedName:
        """Normalize a business name."""
        clean = clean_text(name, strip_accents=self.strip_accents)
        base, suffix = extract_legal_suffix(clean)
        toks = tokenize(clean)
        ngrams = get_char_ngrams(clean, n=self.ngram_size)
        return NormalizedName(
            raw=name,
            clean=clean,
            base_name=base,
            tokens=toks,
            legal_suffix=suffix,
            char_3grams=ngrams,
        )

    def normalize_address(self, address: str, country: Optional[str] = None) -> NormalizedAddress:
        """Normalize a business address with numeric, house number, and postal code extraction."""
        clean = clean_text(address, strip_accents=self.strip_accents)
        toks = tokenize(clean)
        std_toks = standardize_address_tokens(toks)
        nums = extract_numeric_tokens(clean)
        house = extract_house_number(address)
        postal = extract_postal_code(address, country=country)
        ngrams = get_char_ngrams(clean, n=self.ngram_size)

        return NormalizedAddress(
            raw=address,
            clean=clean,
            tokens=toks,
            standardized_tokens=std_toks,
            numeric_tokens=nums,
            house_number=house,
            postal_code=postal,
            country=country,
            char_3grams=ngrams,
        )

    def normalize_record(
        self,
        entity_id: str,
        name: str,
        address: str,
        country: str
    ) -> NormalizedRecord:
        """Normalize a complete business entity record."""
        norm_name = self.normalize_name(name)
        norm_addr = self.normalize_address(address, country=country)
        return NormalizedRecord(
            entity_id=entity_id,
            name=norm_name,
            address=norm_addr,
            country=country,
        )
