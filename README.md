# VocabCard Generator

個人化單字與語料學習卡片產生器（Personalized Vocabulary & Corpus Flashcard Generator）。讀取英文純文字語料後，自動完成斷詞清洗、詞形還原、語境例句配對、外部字典與繁體中文釋義補齊，以及歷史已學單字去重，最後產出可直接匯入 Quizlet 與 Anki 的 `UTF-8-SIG` TSV 檔案。

## 專案結構

```text
vocabcard-generator/
├── main.py                  # CLI 入口與主處理管線
├── gui.py                   # Tkinter 圖形使用者介面
├── cleaner.py               # 斷詞清洗、POS 詞形還原與多層級過濾
├── enricher.py              # Free Dictionary API 與 deep-translator 補齊
├── exporter.py              # TSV 匯出與 learned_words.txt 持久化
├── data/
│   ├── input_article.txt    # 輸入英文文章／逐字稿
│   ├── stopwords.txt        # 自訂停用詞表
│   └── learned_words.txt    # 歷史已匯出單字紀錄
├── output/
│   └── flashcards.tsv       # 產出的學習卡片 TSV
└── tests/                   # 單元與管線測試
```

## 環境建置

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 使用方式

### 圖形介面（Tkinter UI）

```bash
python gui.py
# 或
python main.py --gui
```

### 命令列介面（CLI）

```bash
python main.py
```

可選 CLI 參數：

- `--input`：輸入語料路徑（預設 `data/input_article.txt`）
- `--stopwords`：停用詞表路徑（預設 `data/stopwords.txt`）
- `--learned`：歷史已學單字路徑（預設 `data/learned_words.txt`）
- `--output`：輸出 TSV 路徑（預設 `output/flashcards.tsv`）
- `--min-length`：單字最小長度門檻（預設 `6`）
- `--delay`：每次 API 請求間隔秒數（預設 `0.3`）
- `--timeout`：API 請求超時秒數，上限 `5.0` 秒（預設 `5.0`）
- `--no-translate`：停用繁體中文翻譯

## 測試

```bash
pytest
```
