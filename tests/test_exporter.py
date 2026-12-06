import codecs
from pathlib import Path

from exporter import append_learned_words, export_to_tsv, format_card_fields


def test_format_card_fields_matches_prd_spec_and_sanitizes() -> None:
    card = {
        "lemma": "prioritize",
        "original_word": "prioritizing",
        "phonetic": "/praɪˈɒrɪtaɪz/",
        "pos": "verb",
        "en_definition": "Designate or treat (something)\tas more important than other things.",
        "zh_definition": "優先處理",
        "example": "Instead, it is about\nintentionality and prioritizing what genuinely matters.",
    }
    front, back = format_card_fields(card)
    assert front == "prioritize /praɪˈɒrɪtaɪz/"
    assert back == (
        "(verb) 優先處理 — Designate or treat (something) as more important than other things. "
        "| 例句：Instead, it is about intentionality and prioritizing what genuinely matters."
    )
    assert "\t" not in front and "\n" not in front
    assert "\t" not in back and "\n" not in back


def test_export_to_tsv_uses_utf8_sig_tab_and_lf(tmp_path: Path) -> None:
    cards = [
        {
            "lemma": "prioritize",
            "original_word": "prioritizing",
            "phonetic": "/praɪˈɒrɪtaɪz/",
            "pos": "verb",
            "en_definition": "Designate or treat as more important.",
            "zh_definition": "優先處理",
            "example": "Prioritize what matters.",
        }
    ]
    out_file = tmp_path / "output" / "flashcards.tsv"
    export_to_tsv(cards, out_file)

    raw_bytes = out_file.read_bytes()
    assert raw_bytes.startswith(codecs.BOM_UTF8)
    assert b"\r\n" not in raw_bytes

    text = out_file.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    assert len(lines) == 1
    front, back = lines[0].split("\t")
    assert front == "prioritize /praɪˈɒrɪtaɪz/"
    assert "優先處理" in back


def test_append_learned_words_avoids_duplicates(tmp_path: Path) -> None:
    learned_file = tmp_path / "learned_words.txt"
    learned_file.write_text("prioritize", encoding="utf-8")

    cards = [
        {"lemma": "prioritize"},
        {"lemma": "squeeze"},
        {"lemma": "squeeze"},
        {"lemma": "resilient"},
    ]
    added = append_learned_words(cards, learned_file)
    assert added == 2
    assert learned_file.read_text(encoding="utf-8") == "prioritize\nsqueeze\nresilient\n"
