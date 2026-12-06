from pathlib import Path
import pytest

from cleaner import extract_candidates, load_text, load_word_list, split_sentences


def test_load_text_and_missing_file(tmp_path: Path) -> None:
    article = tmp_path / "article.txt"
    article.write_text("Hello world.", encoding="utf-8")
    assert load_text(article) == "Hello world."

    with pytest.raises(FileNotFoundError):
        load_text(tmp_path / "missing.txt")


def test_load_word_list_ignores_comments_and_blanks(tmp_path: Path) -> None:
    words_file = tmp_path / "stopwords.txt"
    words_file.write_text("# comment\n\n  About \nBECAUSE\n# another\n", encoding="utf-8")
    assert load_word_list(words_file) == {"about", "because"}
    assert load_word_list(tmp_path / "nonexistent.txt") == set()


def test_split_sentences_normalizes_whitespace_and_paragraphs() -> None:
    text = (
        "First line\ncontinues here. Second sentence!\n\n"
        "Third paragraph?\nFourth line."
    )
    assert split_sentences(text) == [
        "First line continues here.",
        "Second sentence!",
        "Third paragraph?",
        "Fourth line.",
    ]


def test_extract_candidates_lemmatizes_filters_and_binds_first_sentence() -> None:
    text = (
        "Time management is not about squeezing more tasks into your day. "
        "Instead, it is about intentionality and prioritizing what genuinely matters. "
        "Prioritizing tasks again should keep the first sentence. "
        "Ignore 123abc, high-speed, and couldn't."
    )
    candidates = extract_candidates(
        text,
        min_length=6,
        stopwords={"management"},
        learned_words={"genuinely"},
    )
    by_lemma = {item["lemma"]: item for item in candidates}

    assert "squeeze" in by_lemma
    assert by_lemma["squeeze"]["original_word"] == "squeezing"
    assert (
        by_lemma["squeeze"]["example"]
        == "Time management is not about squeezing more tasks into your day."
    )

    assert "prioritize" in by_lemma
    assert by_lemma["prioritize"]["original_word"] == "prioritizing"
    assert (
        by_lemma["prioritize"]["example"]
        == "Instead, it is about intentionality and prioritizing what genuinely matters."
    )

    # Filtered out by min_length (< 6), stopwords, learned_words, or non-alpha noise
    assert "task" not in by_lemma
    assert "management" not in by_lemma
    assert "genuinely" not in by_lemma
    assert "couldn" not in by_lemma
    assert "high" not in by_lemma
