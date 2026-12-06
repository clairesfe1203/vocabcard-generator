"""Text cleaning, sentence splitting, lemmatization, and multi-layer word filtering."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import nltk
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

# Built-in fallback stopwords covering core functional words.
BUILTIN_STOPWORDS: frozenset[str] = frozenset({
    "the",
    "and",
    "to",
    "of",
    "a",
    "in",
    "is",
    "that",
    "for",
    "it",
    "as",
    "was",
    "with",
    "on",
    "are",
    "this",
    "by",
    "be",
    "or",
    "from",
    "at",
    "an",
    "have",
    "not",
    "but",
    "what",
    "all",
    "were",
    "we",
    "when",
    "your",
    "can",
    "said",
    "there",
    "use",
    "each",
    "which",
    "she",
    "do",
    "how",
    "their",
    "if",
    "will",
    "up",
    "other",
    "about",
    "out",
    "many",
    "then",
    "them",
    "these",
    "those",
    "would",
    "could",
    "should",
    "into",
    "more",
    "also",
    "such",
    "than",
    "very",
    "just",
    "only",
    "some",
    "over",
    "after",
    "before",
    "between",
    "through",
    "during",
    "because",
    "while",
    "where",
    "being",
    "having",
})

_ALPHA_WORD_RE = re.compile(r"^[a-zA-Z]+$")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9'-]+|[.,!?;:\"]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def load_text(path: Path) -> str:
    """Read UTF-8 text from the given input article path."""
    if not path.exists():
        raise FileNotFoundError(f"找不到輸入語料檔案：{path}")
    return path.read_text(encoding="utf-8")


def load_word_list(path: Path) -> set[str]:
    """Load newline-separated lowercase words from a file, ignoring comments and blanks."""
    if not path.exists():
        return set()

    words: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        words.add(line.lower())
    return words


def split_sentences(text: str) -> list[str]:
    """Split text into clean single-line sentences preserving original punctuation."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    sentences: list[str] = []

    for paragraph in paragraphs:
        normalized = re.sub(r"\s+", " ", paragraph).strip()
        if not normalized:
            continue
        for raw_sentence in _SENTENCE_SPLIT_RE.split(normalized):
            clean = raw_sentence.strip()
            if clean:
                sentences.append(clean)
    return sentences


def _penn_to_wordnet_pos(penn_tag: str) -> str:
    """Map Penn Treebank POS tags to WordNet POS constants."""
    if penn_tag.startswith("J"):
        return wordnet.ADJ
    if penn_tag.startswith("V"):
        return wordnet.VERB
    if penn_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def _has_nltk_resource(*resource_paths: str) -> bool:
    for resource_path in resource_paths:
        try:
            nltk.data.find(resource_path)
            return True
        except LookupError:
            continue
    return False


def _ensure_nltk_resources() -> tuple[bool, bool]:
    """Ensure WordNet and POS tagger resources are available if possible."""
    has_wordnet = _has_nltk_resource("corpora/wordnet", "corpora/wordnet.zip")
    if not has_wordnet:
        try:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            has_wordnet = _has_nltk_resource("corpora/wordnet", "corpora/wordnet.zip")
        except Exception:
            has_wordnet = False

    has_tagger = _has_nltk_resource(
        "taggers/averaged_perceptron_tagger_eng",
        "taggers/averaged_perceptron_tagger_eng.zip",
        "taggers/averaged_perceptron_tagger",
        "taggers/averaged_perceptron_tagger.zip",
    )
    if not has_tagger:
        try:
            nltk.download("averaged_perceptron_tagger_eng", quiet=True)
            has_tagger = _has_nltk_resource(
                "taggers/averaged_perceptron_tagger_eng",
                "taggers/averaged_perceptron_tagger_eng.zip",
            )
        except Exception:
            has_tagger = False

    return has_wordnet, has_tagger


class VocabularyCleaner:
    """Clean English corpus text, lemmatize tokens, and filter candidate words."""

    def __init__(self) -> None:
        self._has_wordnet, self._has_tagger = _ensure_nltk_resources()
        self._lemmatizer = WordNetLemmatizer() if self._has_wordnet else None

    def lemmatize_sentence_tokens(self, sentence: str) -> list[tuple[str, str]]:
        """Extract pure alphabetic words in a sentence as (original_word, lemma) pairs."""
        raw_tokens = _TOKEN_RE.findall(sentence)
        if not raw_tokens:
            return []

        if self._has_tagger:
            try:
                tagged_tokens = nltk.pos_tag(raw_tokens)
            except LookupError:
                tagged_tokens = [(tok, "NN") for tok in raw_tokens]
        else:
            tagged_tokens = [(tok, "NN") for tok in raw_tokens]

        results: list[tuple[str, str]] = []
        for token, penn_tag in tagged_tokens:
            if not _ALPHA_WORD_RE.fullmatch(token):
                continue
            lower_word = token.lower()
            lemma = self._lemmatize_word(lower_word, penn_tag)
            results.append((token, lemma))
        return results

    def _lemmatize_word(self, lower_word: str, penn_tag: str) -> str:
        if not self._lemmatizer:
            return lower_word
        try:
            wn_pos = _penn_to_wordnet_pos(penn_tag)
            lemma = self._lemmatizer.lemmatize(lower_word, pos=wn_pos)
            if (
                lemma == lower_word
                and wn_pos == wordnet.NOUN
                and not wordnet.synsets(lower_word, pos=wordnet.NOUN)
            ):
                verb_lemma = self._lemmatizer.lemmatize(lower_word, pos=wordnet.VERB)
                if verb_lemma != lower_word:
                    return verb_lemma
            return lemma
        except LookupError:
            return lower_word


def extract_candidates(
    text: str,
    min_length: int = 6,
    stopwords: Iterable[str] | None = None,
    learned_words: Iterable[str] | None = None,
    cleaner: VocabularyCleaner | None = None,
) -> list[dict[str, str]]:
    """Extract unique candidate lemmas with their first-seen sentence context.

    Filtering order (FR-04):
    1. Lemma character length < min_length
    2. Built-in or custom stopwords
    3. Historical learned words
    4. Deduplication within the current corpus (keep first appearance)
    """
    stopword_set = set(BUILTIN_STOPWORDS)
    if stopwords is not None:
        stopword_set.update(word.strip().lower() for word in stopwords if word.strip())

    learned_set = (
        {word.strip().lower() for word in learned_words if word.strip()}
        if learned_words is not None
        else set()
    )

    active_cleaner = cleaner or VocabularyCleaner()
    seen_lemmas: set[str] = set()
    candidates: list[dict[str, str]] = []

    for sentence in split_sentences(text):
        for original_word, lemma in active_cleaner.lemmatize_sentence_tokens(sentence):
            lower_original = original_word.lower()

            if len(lemma) < min_length:
                continue
            if lemma in stopword_set or lower_original in stopword_set:
                continue
            if lemma in learned_set:
                continue
            if lemma in seen_lemmas:
                continue

            seen_lemmas.add(lemma)
            candidates.append(
                {
                    "lemma": lemma,
                    "original_word": original_word,
                    "example": sentence,
                }
            )

    return candidates
