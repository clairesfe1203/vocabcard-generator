from pathlib import Path
from unittest.mock import patch

from enricher import NOT_FOUND_DEFINITION
from main import run_pipeline


def test_pipeline_deduplication_and_partial_api_failure(tmp_path: Path) -> None:
    input_file = tmp_path / "input_article.txt"
    stopwords_file = tmp_path / "stopwords.txt"
    learned_file = tmp_path / "learned_words.txt"
    output_file = tmp_path / "flashcards.tsv"

    input_file.write_text(
        "Prioritizing tasks creates momentum. Unknownxyzword also appears here.",
        encoding="utf-8",
    )
    stopwords_file.write_text("creates\n", encoding="utf-8")

    def fake_dict_fetch(word: str, **_kwargs: object) -> dict[str, str]:
        if word == "unknownxyzword":
            return {"phonetic": "", "pos": "", "en_definition": NOT_FOUND_DEFINITION}
        return {
            "phonetic": f"/{word}/",
            "pos": "noun",
            "en_definition": f"Meaning of {word}.",
        }

    with (
        patch("enricher.fetch_dictionary_entry", side_effect=fake_dict_fetch),
        patch("enricher.translate_to_zh_tw", return_value="中文釋義"),
    ):
        first_run_cards = run_pipeline(
            input_path=input_file,
            stopwords_path=stopwords_file,
            learned_path=learned_file,
            output_path=output_file,
            delay=0.0,
        )

    assert [card["lemma"] for card in first_run_cards] == [
        "prioritize",
        "momentum",
        "unknownxyzword",
        "appear",
    ]
    tsv_lines = output_file.read_text(encoding="utf-8-sig").splitlines()
    assert len(tsv_lines) == 4
    assert any(NOT_FOUND_DEFINITION in line for line in tsv_lines)

    # Second run with identical input must yield 0 new cards (Acceptance Criterion 2)
    second_run_cards = run_pipeline(
        input_path=input_file,
        stopwords_path=stopwords_file,
        learned_path=learned_file,
        output_path=output_file,
        delay=0.0,
    )
    assert second_run_cards == []
    assert output_file.read_text(encoding="utf-8-sig") == ""
