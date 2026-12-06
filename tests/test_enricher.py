from unittest.mock import MagicMock

import requests

from enricher import NOT_FOUND_DEFINITION, enrich_candidates, fetch_dictionary_entry, translate_to_zh_tw


def test_fetch_dictionary_entry_success_with_phonetics_fallback() -> None:
    mock_session = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = [
        {
            "word": "prioritize",
            "phonetics": [{"audio": ""}, {"text": "/praɪˈɒrɪtaɪz/"}],
            "meanings": [
                {
                    "partOfSpeech": "verb",
                    "definitions": [
                        {
                            "definition": "Designate or treat (something) as more important than other things."
                        }
                    ],
                }
            ],
        }
    ]
    mock_session.get.return_value = mock_response

    result = fetch_dictionary_entry("prioritize", session=mock_session, timeout=5.0)
    assert result == {
        "phonetic": "/praɪˈɒrɪtaɪz/",
        "pos": "verb",
        "en_definition": "Designate or treat (something) as more important than other things.",
    }
    mock_session.get.assert_called_once_with(
        "https://api.dictionaryapi.dev/api/v2/entries/en/prioritize",
        timeout=5.0,
    )


def test_fetch_dictionary_entry_handles_404_and_network_error() -> None:
    mock_session = MagicMock()
    not_found_resp = MagicMock()
    not_found_resp.status_code = 404
    mock_session.get.return_value = not_found_resp

    assert fetch_dictionary_entry("unknownword", session=mock_session) == {
        "phonetic": "",
        "pos": "",
        "en_definition": NOT_FOUND_DEFINITION,
    }

    mock_session.get.side_effect = requests.Timeout("timed out")
    assert fetch_dictionary_entry("timeoutword", session=mock_session) == {
        "phonetic": "",
        "pos": "",
        "en_definition": NOT_FOUND_DEFINITION,
    }


def test_translate_to_zh_tw_handles_success_echo_and_error() -> None:
    translator = MagicMock()
    translator.translate.return_value = "優先處理"
    assert translate_to_zh_tw("prioritize", translator=translator) == "優先處理"

    translator.translate.return_value = "prioritize"
    assert translate_to_zh_tw("prioritize", translator=translator) == ""

    translator.translate.side_effect = RuntimeError("service unavailable")
    assert translate_to_zh_tw("prioritize", translator=translator) == ""


def test_translate_to_zh_tw_falls_back_when_primary_translator_fails() -> None:
    primary = MagicMock()
    primary.translate.side_effect = RuntimeError("rate limited")
    secondary = MagicMock()
    secondary.translate.return_value = "設定優先權"

    translators = [primary, secondary]
    assert translate_to_zh_tw("prioritize", translators=translators) == "設定優先權"
    assert translators[0] is secondary


def test_enrich_candidates_applies_rate_limit_and_schema() -> None:
    mock_session = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = [
        {
            "phonetic": "/skwiːz/",
            "meanings": [{"partOfSpeech": "verb", "definitions": [{"definition": "Press firmly."}]}],
        }
    ]
    mock_session.get.return_value = mock_response

    translator = MagicMock()
    translator.translate.return_value = "擠壓"
    sleeps: list[float] = []

    candidates = [
        {"lemma": "squeeze", "original_word": "squeezing", "example": "Avoid squeezing tasks."},
        {"lemma": "routine", "original_word": "routine", "example": "Build a routine."},
    ]
    cards = enrich_candidates(
        candidates,
        delay=0.3,
        session=mock_session,
        translator=translator,
        sleep_fn=sleeps.append,
    )

    assert len(cards) == 2
    assert sleeps == [0.3]
    assert cards[0] == {
        "lemma": "squeeze",
        "original_word": "squeezing",
        "phonetic": "/skwiːz/",
        "pos": "verb",
        "en_definition": "Press firmly.",
        "zh_definition": "擠壓",
        "example": "Avoid squeezing tasks.",
    }


def test_enrich_candidates_progress_bar_can_be_toggled(capsys) -> None:
    mock_session = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = [
        {"phonetic": "/skwiːz/", "meanings": [{"partOfSpeech": "verb", "definitions": [{"definition": "Press."}]}]}
    ]
    mock_session.get.return_value = mock_response
    translator = MagicMock()
    translator.translate.return_value = "擠壓"
    candidates = [
        {"lemma": "squeeze", "original_word": "squeezing", "example": "Avoid squeezing tasks."}
    ]

    enrich_candidates(
        candidates,
        delay=0.0,
        session=mock_session,
        translator=translator,
        show_progress=False,
    )
    assert capsys.readouterr().err == ""

    enrich_candidates(
        candidates,
        delay=0.0,
        session=mock_session,
        translator=translator,
        show_progress=True,
    )
    assert "查詢單字釋義" in capsys.readouterr().err


def test_enrich_candidates_reports_progress_and_respects_cancel() -> None:
    mock_session = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = [
        {"phonetic": "/test/", "meanings": [{"partOfSpeech": "noun", "definitions": [{"definition": "Def."}]}]}
    ]
    mock_session.get.return_value = mock_response
    translator = MagicMock()
    translator.translate.return_value = "釋義"

    candidates = [
        {"lemma": "alpha", "original_word": "alpha", "example": "Alpha example."},
        {"lemma": "bravo", "original_word": "bravo", "example": "Bravo example."},
    ]
    progress_events: list[tuple[int, int, str]] = []

    cards = enrich_candidates(
        candidates,
        delay=0.0,
        session=mock_session,
        translator=translator,
        show_progress=False,
        on_progress=lambda done, total, lemma: progress_events.append((done, total, lemma)),
        should_cancel=lambda: len(progress_events) >= 1,
    )

    assert len(cards) == 1
    assert cards[0]["lemma"] == "alpha"
    assert progress_events == [(1, 2, "alpha")]
