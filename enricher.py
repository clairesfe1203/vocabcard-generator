"""External dictionary enrichment and Traditional Chinese translation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import time
from typing import Any, Callable

from deep_translator import GoogleTranslator, MyMemoryTranslator
import requests
from tqdm import tqdm

FREE_DICT_API_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/{word}"
DEFAULT_TIMEOUT = 5.0
DEFAULT_DELAY = 0.3
NOT_FOUND_DEFINITION = "[查無字典釋義]"


def _extract_phonetic(entry: dict[str, Any]) -> str:
    direct = entry.get("phonetic")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    phonetics = entry.get("phonetics")
    if isinstance(phonetics, list):
        for item in phonetics:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    return text.strip()
    return ""


def _extract_meaning(entry: dict[str, Any]) -> tuple[str, str]:
    meanings = entry.get("meanings")
    if not isinstance(meanings, list):
        return "", NOT_FOUND_DEFINITION

    for meaning in meanings:
        if not isinstance(meaning, dict):
            continue
        pos = str(meaning.get("partOfSpeech") or "").strip()
        definitions = meaning.get("definitions")
        if not isinstance(definitions, list):
            continue
        for item in definitions:
            if isinstance(item, dict):
                definition = str(item.get("definition") or "").strip()
                if definition:
                    return pos, definition

    return "", NOT_FOUND_DEFINITION


def fetch_dictionary_entry(
    word: str,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, str]:
    """Query Free Dictionary API for IPA phonetic, part of speech, and first definition."""
    effective_timeout = min(max(timeout, 0.1), DEFAULT_TIMEOUT)
    url = FREE_DICT_API_URL.format(word=word)
    client = session or requests

    try:
        response = client.get(url, timeout=effective_timeout)
        if response.status_code != 200:
            return {"phonetic": "", "pos": "", "en_definition": NOT_FOUND_DEFINITION}
        payload = response.json()
        if not isinstance(payload, list) or not payload:
            return {"phonetic": "", "pos": "", "en_definition": NOT_FOUND_DEFINITION}

        entry = payload[0]
        if not isinstance(entry, dict):
            return {"phonetic": "", "pos": "", "en_definition": NOT_FOUND_DEFINITION}

        phonetic = _extract_phonetic(entry)
        pos, en_definition = _extract_meaning(entry)
        return {
            "phonetic": phonetic,
            "pos": pos,
            "en_definition": en_definition,
        }
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        return {"phonetic": "", "pos": "", "en_definition": NOT_FOUND_DEFINITION}


def _build_default_translators() -> list[Any]:
    return [
        GoogleTranslator(source="en", target="zh-TW"),
        MyMemoryTranslator(source="en-US", target="zh-TW"),
    ]


def translate_to_zh_tw(
    text: str,
    timeout: float = DEFAULT_TIMEOUT,
    translator: Any = None,
    translators: list[Any] | None = None,
) -> str:
    """Translate an English word or phrase into Traditional Chinese (zh-TW) safely."""
    clean_text = text.strip()
    if not clean_text:
        return ""

    effective_timeout = min(max(timeout, 0.1), DEFAULT_TIMEOUT)
    if translator is not None:
        candidates = [translator]
    elif translators is not None:
        candidates = translators
    else:
        candidates = _build_default_translators()

    for idx, active_translator in enumerate(list(candidates)):
        def _run_translate(trans: Any = active_translator) -> str:
            result = trans.translate(clean_text)
            return result.strip() if isinstance(result, str) else ""

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_run_translate)
        try:
            translated = future.result(timeout=effective_timeout)
        except (FuturesTimeoutError, Exception):
            translated = ""
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if translated and translated.lower() != clean_text.lower():
            # Promote the working translator so subsequent calls skip a blocked one.
            if translators is not None and idx > 0:
                translators[:] = translators[idx:] + translators[:idx]
            return translated

    return ""


def enrich_candidates(
    candidates: list[dict[str, str]],
    *,
    delay: float = DEFAULT_DELAY,
    timeout: float = DEFAULT_TIMEOUT,
    enable_translation: bool = True,
    session: requests.Session | None = None,
    translator: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    show_progress: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[dict[str, str]]:
    """Enrich cleaned vocabulary candidates with dictionary data and zh-TW meanings."""
    if not candidates:
        return []

    own_session = session is None
    active_session = session or requests.Session()
    effective_timeout = min(max(timeout, 0.1), DEFAULT_TIMEOUT)
    active_translators = (
        [translator]
        if translator is not None
        else (_build_default_translators() if enable_translation else [])
    )

    total = len(candidates)
    enriched_cards: list[dict[str, str]] = []
    with (
        ThreadPoolExecutor(max_workers=2) as pool,
        tqdm(
            candidates,
            desc="查詢單字釋義",
            unit="詞",
            disable=not show_progress,
        ) as progress,
    ):
        try:
            for index, candidate in enumerate(progress):
                if should_cancel is not None and should_cancel():
                    break

                if index > 0 and delay > 0:
                    sleep_fn(delay)
                    if should_cancel is not None and should_cancel():
                        break

                lemma = candidate["lemma"]
                progress.set_postfix_str(lemma)
                dict_future = pool.submit(
                    fetch_dictionary_entry,
                    lemma,
                    session=active_session,
                    timeout=effective_timeout,
                )
                zh_future = (
                    pool.submit(
                        translate_to_zh_tw,
                        lemma,
                        timeout=effective_timeout,
                        translators=active_translators,
                    )
                    if enable_translation
                    else None
                )

                dict_info = dict_future.result()
                zh_definition = zh_future.result() if zh_future is not None else ""

                enriched_cards.append(
                    {
                        "lemma": lemma,
                        "original_word": candidate["original_word"],
                        "phonetic": dict_info["phonetic"],
                        "pos": dict_info["pos"],
                        "en_definition": dict_info["en_definition"],
                        "zh_definition": zh_definition,
                        "example": candidate["example"],
                    }
                )
                if on_progress is not None:
                    on_progress(len(enriched_cards), total, lemma)
        finally:
            if own_session:
                active_session.close()

    return enriched_cards
