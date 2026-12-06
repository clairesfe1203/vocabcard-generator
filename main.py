"""CLI entry point for VocabCard Generator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from cleaner import extract_candidates, load_text, load_word_list
from enricher import DEFAULT_DELAY, DEFAULT_TIMEOUT, enrich_candidates
from exporter import append_learned_words, export_to_tsv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_PATH = BASE_DIR / "data" / "input_article.txt"
DEFAULT_STOPWORDS_PATH = BASE_DIR / "data" / "stopwords.txt"
DEFAULT_LEARNED_PATH = BASE_DIR / "data" / "learned_words.txt"
DEFAULT_OUTPUT_PATH = BASE_DIR / "output" / "flashcards.tsv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="個人化單字與語料學習卡片產生器（VocabCard Generator）"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="輸入英文純文字語料路徑（預設：data/input_article.txt）",
    )
    parser.add_argument(
        "--stopwords",
        type=Path,
        default=DEFAULT_STOPWORDS_PATH,
        help="停用詞表路徑（預設：data/stopwords.txt）",
    )
    parser.add_argument(
        "--learned",
        type=Path,
        default=DEFAULT_LEARNED_PATH,
        help="歷史已學單字表路徑（預設：data/learned_words.txt）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="輸出 TSV 檔案路徑（預設：output/flashcards.tsv）",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=6,
        help="單字最小長度門檻（預設：6）",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help="外部 API 每次請求間隔秒數（預設：0.3）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="外部 API 請求超時秒數，上限 5 秒（預設：5.0）",
    )
    parser.add_argument(
        "--no-translate",
        action="store_true",
        help="停用繁體中文翻譯，僅補齊英文字典釋義",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="啟動 Tkinter 圖形使用者介面",
    )
    return parser


def run_pipeline(
    *,
    input_path: Path = DEFAULT_INPUT_PATH,
    stopwords_path: Path = DEFAULT_STOPWORDS_PATH,
    learned_path: Path = DEFAULT_LEARNED_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    min_length: int = 6,
    delay: float = DEFAULT_DELAY,
    timeout: float = DEFAULT_TIMEOUT,
    enable_translation: bool = True,
    show_progress: bool = True,
) -> list[dict[str, str]]:
    """Execute the end-to-end vocabulary extraction, enrichment, and export pipeline."""
    effective_timeout = min(max(timeout, 0.1), DEFAULT_TIMEOUT)

    text = load_text(input_path)
    stopwords = load_word_list(stopwords_path)
    learned_words = load_word_list(learned_path)

    candidates = extract_candidates(
        text,
        min_length=min_length,
        stopwords=stopwords,
        learned_words=learned_words,
    )

    if not candidates:
        export_to_tsv([], output_path)
        return []

    cards = enrich_candidates(
        candidates,
        delay=delay,
        timeout=effective_timeout,
        enable_translation=enable_translation,
        show_progress=show_progress,
    )
    export_to_tsv(cards, output_path)
    append_learned_words(cards, learned_path)
    return cards


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.gui:
        from gui import launch_gui

        return launch_gui()

    try:
        cards = run_pipeline(
            input_path=args.input,
            stopwords_path=args.stopwords,
            learned_path=args.learned,
            output_path=args.output,
            min_length=args.min_length,
            delay=args.delay,
            timeout=args.timeout,
            enable_translation=not args.no_translate,
        )
    except FileNotFoundError as exc:
        print(f"錯誤：{exc}")
        return 1

    if not cards:
        print(f"篩選出 0 個新單字，未新增學習卡片（已更新 {args.output}）。")
        return 0

    print(f"成功產生 {len(cards)} 張學習卡片，已匯出至 {args.output}：")
    for card in cards:
        phonetic_part = f" {card['phonetic']}" if card["phonetic"] else ""
        print(f"  - {card['lemma']}{phonetic_part} ({card['original_word']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
