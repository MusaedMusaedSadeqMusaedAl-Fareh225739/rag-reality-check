"""Tokenisation shared by retrieval and leakage analysis (Dutch + English)."""
from __future__ import annotations

import re
import unicodedata

STOP_NL = set(
    """
    de het een en of maar als dan dat die dit deze er is zijn was waren wordt worden werd
    ben bent heb hebt heeft hebben had kan kunt kunnen kon mag moet moeten wil wilt willen
    zal zult zullen zou zouden ik je jij u hij zij ze we wij jullie mij me mijn jouw uw
    haar ons onze hun hen wat wie waar wanneer hoe waarom welke welk niet geen wel ook nog
    al aan bij in op uit voor van met naar over door om tot te tegen zonder onder tussen na
    sinds per dus want omdat zodat terwijl hier daar nu toen meer veel minder heel erg zo
    zoals iets niets alles iemand niemand elk elke ieder iedere andere ander krijg krijgt
    """.split()
)
STOP_EN = set(
    """
    a an the and or but if then that this these those is are was were be been being have
    has had do does did can could may might must shall should will would i you he she it
    we they me him her us them my your his its our their what who where when how why which
    not no yes also too very so such than there here of in on at by for with about to from
    into over under between after before as up down out get gets
    """.split()
)
STOPWORDS = STOP_NL | STOP_EN

_WORD = re.compile(r"[0-9a-zà-ÿ]+(?:[-'][0-9a-zà-ÿ]+)*")
_SUFFIXES = ("ingen", "heden", "heid", "ing", "en", "es", "s", "e")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str) -> list[str]:
    """All word tokens, lower-cased, stopwords kept."""
    return _WORD.findall(normalize(text))


def stem(token: str) -> str:
    """Very light suffix stripping. Good enough to match 'uitkering'/'uitkeringen'."""
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def content_terms(text: str) -> list[str]:
    """Stemmed tokens without stopwords or 1-char tokens: what retrieval and leakage compare."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]
