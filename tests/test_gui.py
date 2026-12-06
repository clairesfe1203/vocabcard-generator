from pathlib import Path
import tkinter as tk
from unittest.mock import patch

import pytest

from gui import VocabCardApp, format_detail_preview, parse_generation_options


def test_parse_generation_options_valid_and_invalid() -> None:
    opts = parse_generation_options(
        min_length_raw=" 6 ",
        delay_raw="0.3",
        timeout_raw="5.0",
        enable_translation=True,
        update_learned=False,
    )
    assert opts.min_length == 6
    assert opts.delay == 0.3
    assert opts.timeout == 5.0
    assert opts.enable_translation is True
    assert opts.update_learned is False

    with pytest.raises(ValueError, match="最小字長"):
        parse_generation_options(
            min_length_raw="0",
            delay_raw="0.3",
            timeout_raw="5.0",
            enable_translation=True,
            update_learned=True,
        )

    with pytest.raises(ValueError, match="超時秒數"):
        parse_generation_options(
            min_length_raw="6",
            delay_raw="0.3",
            timeout_raw="8.0",
            enable_translation=True,
            update_learned=True,
        )


def test_format_detail_preview_handles_candidate_and_enriched_card() -> None:
    candidate_preview = format_detail_preview(
        {"lemma": "momentum", "original_word": "momentum", "example": "Build momentum."}
    )
    assert "候選單字" in candidate_preview
    assert "Build momentum." in candidate_preview

    card_preview = format_detail_preview(
        {
            "lemma": "momentum",
            "original_word": "momentum",
            "phonetic": "/moʊˈmɛntəm/",
            "pos": "noun",
            "zh_definition": "動力",
            "en_definition": "Impetus gained by movement.",
            "example": "Build momentum.",
        }
    )
    assert "正面 (Front)：momentum /moʊˈmɛntəm/" in card_preview
    assert "背面 (Back) ：(noun) 動力 — Impetus gained by movement. | 例句：Build momentum." in card_preview


def test_vocab_card_app_preview_remove_and_generate_flow(tmp_path: Path) -> None:
    root = tk.Tk()
    root.withdraw()
    try:
        app = VocabCardApp(root)
        stopwords_file = tmp_path / "stopwords.txt"
        learned_file = tmp_path / "learned_words.txt"
        output_file = tmp_path / "flashcards.tsv"
        stopwords_file.write_text("", encoding="utf-8")
        learned_file.write_text("", encoding="utf-8")

        app.stopwords_path_var.set(str(stopwords_file))
        app.learned_path_var.set(str(learned_file))
        app.output_path_var.set(str(output_file))
        app.delay_var.set("0.0")
        app.input_text.delete("1.0", tk.END)
        app.input_text.insert("1.0", "Prioritizing tasks creates lasting momentum.")

        app._preview_candidates()
        lemmas = [row["lemma"] for row in app._rows]
        assert lemmas == ["prioritize", "create", "last", "momentum"] or "momentum" in lemmas
        assert app._preview_active is True

        # Remove the first row from preview before generation
        first_iid = app.tree.get_children()[0]
        app.tree.selection_set(first_iid)
        removed_lemma = app._rows[0]["lemma"]
        app._remove_selected_rows()
        assert all(row["lemma"] != removed_lemma for row in app._rows)
        expected_remaining = [row["lemma"] for row in app._rows]

        def fake_enrich(candidates, **_kwargs):
            return [
                {
                    "lemma": c["lemma"],
                    "original_word": c["original_word"],
                    "phonetic": f"/{c['lemma']}/",
                    "pos": "noun",
                    "en_definition": f"Definition of {c['lemma']}.",
                    "zh_definition": "中文",
                    "example": c["example"],
                }
                for c in candidates
            ]

        with (
            patch("gui.enrich_candidates", side_effect=fake_enrich),
            patch("gui.messagebox.showinfo"),
        ):
            app._start_generation()
            if app._worker_thread is not None:
                app._worker_thread.join(timeout=5.0)
            app._poll_queue()

        assert [row["lemma"] for row in app._rows] == expected_remaining
        assert output_file.exists()
        assert len(output_file.read_text(encoding="utf-8-sig").splitlines()) == len(expected_remaining)
        assert learned_file.read_text(encoding="utf-8").splitlines() == expected_remaining
    finally:
        root.destroy()
