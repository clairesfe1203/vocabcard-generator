"""TSV flashcard exporter and learned-word persistence."""

from __future__ import annotations

import csv
from pathlib import Path
import re

from cleaner import load_word_list

_WHITESPACE_CONTROL_RE = re.compile(r"[\t\r\n]+")


def sanitize_field(value: str) -> str:
    """Remove residual tabs and newlines so every card remains on a single TSV line."""
    cleaned = _WHITESPACE_CONTROL_RE.sub(" ", value)
    return re.sub(r" {2,}", " ", cleaned).strip()


def format_card_fields(card: dict[str, str]) -> tuple[str, str]:
    """Format a flashcard dictionary into (front, back) TSV columns."""
    lemma = sanitize_field(card.get("lemma", ""))
    phonetic = sanitize_field(card.get("phonetic", ""))
    pos = sanitize_field(card.get("pos", ""))
    zh_definition = sanitize_field(card.get("zh_definition", ""))
    en_definition = sanitize_field(card.get("en_definition", ""))
    example = sanitize_field(card.get("example", ""))

    front = f"{lemma} {phonetic}" if phonetic else lemma

    pos_prefix = f"({pos}) " if pos else ""
    if zh_definition and en_definition:
        meaning = f"{zh_definition} — {en_definition}"
    elif en_definition:
        meaning = en_definition
    elif zh_definition:
        meaning = zh_definition
    else:
        meaning = "[查無字典釋義]"

    back = f"{pos_prefix}{meaning} | 例句：{example}"
    return sanitize_field(front), sanitize_field(back)


def export_to_tsv(cards: list[dict[str, str]], output_path: Path) -> Path:
    """Export enriched cards to a UTF-8-SIG TSV file with LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(mode="w", encoding="utf-8-sig", newline="") as file_obj:
        writer = csv.writer(file_obj, delimiter="\t", lineterminator="\n")
        for card in cards:
            front, back = format_card_fields(card)
            writer.writerow([front, back])

    return output_path


def append_learned_words(cards: list[dict[str, str]], learned_path: Path) -> int:
    """Append newly exported card lemmas to learned_words.txt without duplicates."""
    if not cards:
        return 0

    learned_path.parent.mkdir(parents=True, exist_ok=True)
    existing_words = load_word_list(learned_path)

    new_lemmas: list[str] = []
    for card in cards:
        lemma = sanitize_field(card.get("lemma", "")).lower()
        if lemma and lemma not in existing_words and lemma not in new_lemmas:
            new_lemmas.append(lemma)

    if not new_lemmas:
        return 0

    needs_leading_newline = False
    if learned_path.exists():
        content = learned_path.read_text(encoding="utf-8")
        needs_leading_newline = bool(content) and not content.endswith("\n")

    with learned_path.open(mode="a", encoding="utf-8", newline="\n") as file_obj:
        if needs_leading_newline:
            file_obj.write("\n")
        for lemma in new_lemmas:
            file_obj.write(f"{lemma}\n")

    return len(new_lemmas)
