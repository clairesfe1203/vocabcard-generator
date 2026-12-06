"""Tkinter desktop UI for VocabCard Generator."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from cleaner import VocabularyCleaner, extract_candidates, load_text, load_word_list
from enricher import DEFAULT_DELAY, DEFAULT_TIMEOUT, enrich_candidates
from exporter import append_learned_words, export_to_tsv, format_card_fields
from main import (
    DEFAULT_INPUT_PATH,
    DEFAULT_LEARNED_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_STOPWORDS_PATH,
)

TREE_COLUMNS: tuple[tuple[str, str, int], ...] = (
    ("lemma", "單字 (Lemma)", 130),
    ("original_word", "原文詞形", 110),
    ("phonetic", "音標", 110),
    ("pos", "詞性", 70),
    ("zh_definition", "繁中釋義", 160),
    ("en_definition", "英文釋義", 240),
    ("example", "語境例句", 300),
)


@dataclass(frozen=True)
class GenerationOptions:
    """Validated numeric and boolean parameters for vocabulary card generation."""

    min_length: int
    delay: float
    timeout: float
    enable_translation: bool
    update_learned: bool


def parse_generation_options(
    *,
    min_length_raw: str,
    delay_raw: str,
    timeout_raw: str,
    enable_translation: bool,
    update_learned: bool,
) -> GenerationOptions:
    """Parse and validate UI option inputs."""
    try:
        min_length = int(min_length_raw.strip())
    except ValueError as exc:
        raise ValueError("「最小字長」必須為整數。") from exc
    if min_length < 1:
        raise ValueError("「最小字長」必須大於或等於 1。")

    try:
        delay = float(delay_raw.strip())
    except ValueError as exc:
        raise ValueError("「API 間隔」必須為數字。") from exc
    if delay < 0:
        raise ValueError("「API 間隔」不可小於 0。")

    try:
        timeout = float(timeout_raw.strip())
    except ValueError as exc:
        raise ValueError("「超時秒數」必須為數字。") from exc
    if timeout < 0.1 or timeout > DEFAULT_TIMEOUT:
        raise ValueError(f"「超時秒數」需介於 0.1 至 {DEFAULT_TIMEOUT:.1f} 秒之間。")

    return GenerationOptions(
        min_length=min_length,
        delay=delay,
        timeout=timeout,
        enable_translation=enable_translation,
        update_learned=update_learned,
    )


def format_detail_preview(row: dict[str, str]) -> str:
    """Build a human-readable card preview for the detail panel."""
    if "en_definition" in row or "zh_definition" in row:
        front, back = format_card_fields(row)
        return (
            f"正面 (Front)：{front}\n"
            f"背面 (Back) ：{back}\n"
            f"原文詞形    ：{row.get('original_word', '')}"
        )

    return (
        f"候選單字    ：{row.get('lemma', '')}（原文：{row.get('original_word', '')}）\n"
        f"語境例句    ：{row.get('example', '')}\n"
        "狀態        ：尚未查詢字典與翻譯（點擊「開始產生並匯出」進行補齊）"
    )


class VocabCardApp:
    """Main Tkinter application window for VocabCard Generator."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("VocabCard Generator — 個人化單字與語料學習卡片產生器")
        self.root.geometry("1100x780")
        self.root.minsize(880, 640)

        self._event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._cancel_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._is_running = False
        self._preview_active = False
        self._rows: list[dict[str, str]] = []
        self._cleaner: VocabularyCleaner | None = None

        self.input_path_var = tk.StringVar(value=str(DEFAULT_INPUT_PATH))
        self.stopwords_path_var = tk.StringVar(value=str(DEFAULT_STOPWORDS_PATH))
        self.learned_path_var = tk.StringVar(value=str(DEFAULT_LEARNED_PATH))
        self.output_path_var = tk.StringVar(value=str(DEFAULT_OUTPUT_PATH))

        self.min_length_var = tk.StringVar(value="6")
        self.delay_var = tk.StringVar(value=f"{DEFAULT_DELAY:.1f}")
        self.timeout_var = tk.StringVar(value=f"{DEFAULT_TIMEOUT:.1f}")
        self.enable_translation_var = tk.BooleanVar(value=True)
        self.update_learned_var = tk.BooleanVar(value=True)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.status_var = tk.StringVar(value="就緒")
        self.text_stats_var = tk.StringVar(value="0 字元")

        self._build_ui()
        self._bind_events()
        self._load_default_article()
        self.root.after(50, self._poll_queue)

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=12)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=1)

        self._build_settings_frame(container)
        self._build_workspace_panes(container)
        self._build_action_bar(container)

    def _build_settings_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="檔案與參數設定", padding=10)
        frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(4, weight=1)

        # Row 0: Input file
        ttk.Label(frame, text="輸入語料：").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        ttk.Entry(frame, textvariable=self.input_path_var).grid(
            row=0, column=1, columnspan=4, sticky="ew", pady=3
        )
        input_btns = ttk.Frame(frame)
        input_btns.grid(row=0, column=5, sticky="e", padx=(6, 0), pady=3)
        ttk.Button(input_btns, text="瀏覽...", command=self._browse_input).pack(side=tk.LEFT)
        ttk.Button(input_btns, text="載入文章", command=self._load_article_from_path).pack(
            side=tk.LEFT, padx=(4, 0)
        )

        # Row 1: Stopwords & Learned words
        ttk.Label(frame, text="停用詞表：").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=3)
        ttk.Entry(frame, textvariable=self.stopwords_path_var).grid(
            row=1, column=1, sticky="ew", pady=3
        )
        ttk.Button(frame, text="瀏覽...", command=self._browse_stopwords).grid(
            row=1, column=2, sticky="w", padx=(6, 12), pady=3
        )

        ttk.Label(frame, text="已學單字：").grid(row=1, column=3, sticky="w", padx=(0, 6), pady=3)
        ttk.Entry(frame, textvariable=self.learned_path_var).grid(
            row=1, column=4, sticky="ew", pady=3
        )
        ttk.Button(frame, text="瀏覽...", command=self._browse_learned).grid(
            row=1, column=5, sticky="w", padx=(6, 0), pady=3
        )

        # Row 2: Output TSV
        ttk.Label(frame, text="輸出 TSV：").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=3)
        ttk.Entry(frame, textvariable=self.output_path_var).grid(
            row=2, column=1, columnspan=4, sticky="ew", pady=3
        )
        ttk.Button(frame, text="瀏覽...", command=self._browse_output).grid(
            row=2, column=5, sticky="w", padx=(6, 0), pady=3
        )

        # Row 3: Numeric & toggle options
        options_row = ttk.Frame(frame)
        options_row.grid(row=3, column=0, columnspan=6, sticky="ew", pady=(6, 0))

        ttk.Label(options_row, text="最小字長：").pack(side=tk.LEFT)
        ttk.Spinbox(
            options_row, from_=1, to=30, width=5, textvariable=self.min_length_var
        ).pack(side=tk.LEFT, padx=(4, 14))

        ttk.Label(options_row, text="API 間隔 (秒)：").pack(side=tk.LEFT)
        ttk.Spinbox(
            options_row,
            from_=0.0,
            to=5.0,
            increment=0.1,
            width=6,
            textvariable=self.delay_var,
        ).pack(side=tk.LEFT, padx=(4, 14))

        ttk.Label(options_row, text="超時 (秒)：").pack(side=tk.LEFT)
        ttk.Spinbox(
            options_row,
            from_=0.5,
            to=DEFAULT_TIMEOUT,
            increment=0.5,
            width=6,
            textvariable=self.timeout_var,
        ).pack(side=tk.LEFT, padx=(4, 18))

        ttk.Checkbutton(
            options_row, text="啟用繁體中文翻譯", variable=self.enable_translation_var
        ).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(
            options_row, text="寫入已學單字表", variable=self.update_learned_var
        ).pack(side=tk.LEFT)

    def _build_workspace_panes(self, parent: ttk.Frame) -> None:
        paned = ttk.PanedWindow(parent, orient=tk.VERTICAL)
        paned.grid(row=1, column=0, sticky="nsew", pady=(0, 8))

        # Top pane: Corpus text editor
        input_frame = ttk.LabelFrame(paned, text="英文語料內容（可直接貼上或編輯）", padding=8)
        input_frame.columnconfigure(0, weight=1)
        input_frame.rowconfigure(0, weight=1)

        self.input_text = tk.Text(input_frame, wrap=tk.WORD, height=8, undo=True)
        input_scroll = ttk.Scrollbar(input_frame, orient=tk.VERTICAL, command=self.input_text.yview)
        self.input_text.configure(yscrollcommand=input_scroll.set)
        self.input_text.grid(row=0, column=0, sticky="nsew")
        input_scroll.grid(row=0, column=1, sticky="ns")

        text_footer = ttk.Frame(input_frame)
        text_footer.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Label(text_footer, textvariable=self.text_stats_var).pack(side=tk.LEFT)
        ttk.Button(text_footer, text="清空內容", command=self._clear_text).pack(side=tk.RIGHT)
        paned.add(input_frame, weight=1)

        # Bottom pane: Treeview + detail preview
        result_frame = ttk.LabelFrame(paned, text="單字篩選預覽與學習卡片結果", padding=8)
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)

        tree_container = ttk.Frame(result_frame)
        tree_container.grid(row=0, column=0, sticky="nsew")
        tree_container.columnconfigure(0, weight=1)
        tree_container.rowconfigure(0, weight=1)

        col_ids = [col[0] for col in TREE_COLUMNS]
        self.tree = ttk.Treeview(tree_container, columns=col_ids, show="headings", selectmode="extended")
        for col_id, heading, width in TREE_COLUMNS:
            self.tree.heading(col_id, text=heading)
            self.tree.column(col_id, width=width, minwidth=60, stretch=(col_id in {"en_definition", "example"}))

        tree_yscroll = ttk.Scrollbar(tree_container, orient=tk.VERTICAL, command=self.tree.yview)
        tree_xscroll = ttk.Scrollbar(tree_container, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=tree_yscroll.set, xscrollcommand=tree_xscroll.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_yscroll.grid(row=0, column=1, sticky="ns")
        tree_xscroll.grid(row=1, column=0, sticky="ew")

        detail_frame = ttk.LabelFrame(result_frame, text="選取卡片詳情（Quizlet / Anki 正反面）", padding=6)
        detail_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        detail_frame.columnconfigure(0, weight=1)

        self.detail_text = tk.Text(detail_frame, height=4, wrap=tk.WORD, state=tk.DISABLED)
        self.detail_text.grid(row=0, column=0, sticky="ew")

        paned.add(result_frame, weight=2)

    def _build_action_bar(self, parent: ttk.Frame) -> None:
        footer = ttk.Frame(parent)
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)

        btn_bar = ttk.Frame(footer)
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.preview_btn = ttk.Button(
            btn_bar, text="預覽篩選單字", command=self._preview_candidates
        )
        self.preview_btn.pack(side=tk.LEFT)

        self.remove_btn = ttk.Button(
            btn_bar, text="移除選取列", command=self._remove_selected_rows
        )
        self.remove_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.generate_btn = ttk.Button(
            btn_bar, text="開始產生並匯出", command=self._start_generation
        )
        self.generate_btn.pack(side=tk.LEFT, padx=(12, 0))

        self.cancel_btn = ttk.Button(
            btn_bar, text="取消", command=self._cancel_generation, state=tk.DISABLED
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.open_output_btn = ttk.Button(
            btn_bar, text="開啟輸出資料夾", command=self._open_output_folder
        )
        self.open_output_btn.pack(side=tk.RIGHT)

        progress_row = ttk.Frame(footer)
        progress_row.grid(row=1, column=0, sticky="ew")
        progress_row.columnconfigure(0, weight=1)

        self.progressbar = ttk.Progressbar(
            progress_row, orient=tk.HORIZONTAL, mode="determinate", variable=self.progress_var
        )
        self.progressbar.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        ttk.Label(progress_row, textvariable=self.status_var, width=42, anchor="e").grid(
            row=0, column=1, sticky="e"
        )

    def _bind_events(self) -> None:
        self.input_text.bind("<<Modified>>", self._on_text_modified)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        for var in (self.min_length_var, self.stopwords_path_var, self.learned_path_var):
            var.trace_add("write", self._invalidate_preview)

    def _invalidate_preview(self, *_args: Any) -> None:
        self._preview_active = False

    def _on_text_modified(self, _event: tk.Event[tk.Text]) -> None:
        if self.input_text.edit_modified():
            self.input_text.edit_modified(False)
            self._preview_active = False
            self._update_text_stats()

    def _update_text_stats(self) -> None:
        content = self.input_text.get("1.0", "end-1c")
        word_count = len(content.split())
        self.text_stats_var.set(f"{len(content)} 字元｜約 {word_count} 詞")

    def _load_default_article(self) -> None:
        if DEFAULT_INPUT_PATH.exists():
            self._load_article_from_path(silent_missing=True)

    def _load_article_from_path(self, *, silent_missing: bool = False) -> None:
        path = Path(self.input_path_var.get().strip())
        try:
            text = load_text(path)
        except FileNotFoundError as exc:
            if not silent_missing:
                messagebox.showerror("讀取失敗", str(exc))
            return

        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", text)
        self.input_text.edit_modified(False)
        self._preview_active = False
        self._update_text_stats()
        self.status_var.set(f"已載入語料：{path.name}")

    def _clear_text(self) -> None:
        self.input_text.delete("1.0", tk.END)
        self.input_text.edit_modified(False)
        self._preview_active = False
        self._update_text_stats()

    def _browse_input(self) -> None:
        selected = filedialog.askopenfilename(
            title="選擇英文語料檔案",
            initialdir=str(Path(self.input_path_var.get()).parent),
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if selected:
            self.input_path_var.set(selected)
            self._load_article_from_path()

    def _browse_stopwords(self) -> None:
        selected = filedialog.askopenfilename(
            title="選擇停用詞表檔案",
            initialdir=str(Path(self.stopwords_path_var.get()).parent),
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if selected:
            self.stopwords_path_var.set(selected)

    def _browse_learned(self) -> None:
        selected = filedialog.askopenfilename(
            title="選擇已學單字檔案",
            initialdir=str(Path(self.learned_path_var.get()).parent),
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if selected:
            self.learned_path_var.set(selected)

    def _browse_output(self) -> None:
        selected = filedialog.asksaveasfilename(
            title="選擇輸出 TSV 檔案位置",
            initialdir=str(Path(self.output_path_var.get()).parent),
            initialfile=Path(self.output_path_var.get()).name,
            defaultextension=".tsv",
            filetypes=[("TSV files", "*.tsv"), ("All files", "*.*")],
        )
        if selected:
            self.output_path_var.set(selected)

    def _get_cleaner(self) -> VocabularyCleaner:
        if self._cleaner is None:
            self._cleaner = VocabularyCleaner()
        return self._cleaner

    def _extract_current_candidates(self, min_length: int) -> list[dict[str, str]]:
        text = self.input_text.get("1.0", "end-1c")
        if not text.strip():
            return []
        stopwords = load_word_list(Path(self.stopwords_path_var.get().strip()))
        learned_words = load_word_list(Path(self.learned_path_var.get().strip()))
        return extract_candidates(
            text,
            min_length=min_length,
            stopwords=stopwords,
            learned_words=learned_words,
            cleaner=self._get_cleaner(),
        )

    def _populate_tree(self, rows: list[dict[str, str]]) -> None:
        self._rows = list(rows)
        for item_id in self.tree.get_children():
            self.tree.delete(item_id)

        for idx, row in enumerate(self._rows):
            values = (
                row.get("lemma", ""),
                row.get("original_word", ""),
                row.get("phonetic", ""),
                row.get("pos", ""),
                row.get("zh_definition", ""),
                row.get("en_definition", ""),
                row.get("example", ""),
            )
            self.tree.insert("", tk.END, iid=str(idx), values=values)

        if self._rows:
            self.tree.selection_set("0")
            self._set_detail_text(format_detail_preview(self._rows[0]))
        else:
            self._set_detail_text("")

    def _set_detail_text(self, content: str) -> None:
        self.detail_text.configure(state=tk.NORMAL)
        self.detail_text.delete("1.0", tk.END)
        self.detail_text.insert("1.0", content)
        self.detail_text.configure(state=tk.DISABLED)

    def _on_tree_select(self, _event: tk.Event[ttk.Treeview]) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if 0 <= idx < len(self._rows):
            self._set_detail_text(format_detail_preview(self._rows[idx]))

    def _validated_options(self) -> GenerationOptions | None:
        try:
            return parse_generation_options(
                min_length_raw=self.min_length_var.get(),
                delay_raw=self.delay_var.get(),
                timeout_raw=self.timeout_var.get(),
                enable_translation=self.enable_translation_var.get(),
                update_learned=self.update_learned_var.get(),
            )
        except ValueError as exc:
            messagebox.showerror("參數設定錯誤", str(exc))
            return None

    def _preview_candidates(self) -> None:
        if self._is_running:
            return
        options = self._validated_options()
        if options is None:
            return

        candidates = self._extract_current_candidates(options.min_length)
        self._populate_tree(candidates)
        self._preview_active = True
        self.progress_var.set(0.0)
        self.status_var.set(f"預覽完成：篩選出 {len(candidates)} 個候選單字")

    def _remove_selected_rows(self) -> None:
        if self._is_running:
            return
        selected = self.tree.selection()
        if not selected:
            return
        remove_indices = {int(iid) for iid in selected}
        remaining = [row for idx, row in enumerate(self._rows) if idx not in remove_indices]
        self._populate_tree(remaining)
        self.status_var.set(f"已移除選取項目，剩餘 {len(remaining)} 筆")

    def _set_running_state(self, running: bool) -> None:
        self._is_running = running
        idle_state = tk.DISABLED if running else tk.NORMAL
        self.preview_btn.configure(state=idle_state)
        self.remove_btn.configure(state=idle_state)
        self.generate_btn.configure(state=idle_state)
        self.cancel_btn.configure(state=tk.NORMAL if running else tk.DISABLED)

    def _start_generation(self) -> None:
        if self._is_running:
            return
        options = self._validated_options()
        if options is None:
            return

        output_raw = self.output_path_var.get().strip()
        if not output_raw:
            messagebox.showerror("參數設定錯誤", "請指定輸出 TSV 檔案路徑。")
            return
        output_path = Path(output_raw)
        learned_path = Path(self.learned_path_var.get().strip())

        if self._preview_active:
            candidates = list(self._rows)
        else:
            candidates = self._extract_current_candidates(options.min_length)
            self._populate_tree(candidates)

        if not candidates:
            self.progress_var.set(0.0)
            self.status_var.set("篩選出 0 個新單字，未匯出學習卡片")
            messagebox.showinfo("沒有新單字", "篩選出 0 個新單字，未新增學習卡片。")
            return

        self._cancel_event = threading.Event()
        self._set_running_state(True)
        self.progressbar.configure(maximum=len(candidates))
        self.progress_var.set(0.0)
        self.status_var.set(f"準備查詢 {len(candidates)} 個單字...")

        cancel_event = self._cancel_event

        def _worker() -> None:
            try:
                def _on_progress(done: int, total: int, lemma: str) -> None:
                    self._event_queue.put(("progress", (done, total, lemma)))

                cards = enrich_candidates(
                    candidates,
                    delay=options.delay,
                    timeout=options.timeout,
                    enable_translation=options.enable_translation,
                    show_progress=False,
                    on_progress=_on_progress,
                    should_cancel=cancel_event.is_set,
                )
                cancelled = cancel_event.is_set()
                learned_added = 0
                if not cancelled and cards:
                    export_to_tsv(cards, output_path)
                    if options.update_learned and str(learned_path):
                        learned_added = append_learned_words(cards, learned_path)

                self._event_queue.put(
                    ("done", (cards, cancelled, output_path, learned_added))
                )
            except Exception as exc:
                self._event_queue.put(("error", str(exc)))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _cancel_generation(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.cancel_btn.configure(state=tk.DISABLED)
            self.status_var.set("正在取消查詢...")

    def _poll_queue(self) -> None:
        while True:
            try:
                event_type, payload = self._event_queue.get_nowait()
            except queue.Empty:
                break

            if event_type == "progress":
                done, total, lemma = payload
                self.progressbar.configure(maximum=max(total, 1))
                self.progress_var.set(done)
                self.status_var.set(f"查詢釋義 ({done}/{total})：{lemma}")
            elif event_type == "done":
                cards, cancelled, output_path, learned_added = payload
                self._set_running_state(False)
                self._preview_active = False
                if cancelled:
                    if cards:
                        self._populate_tree(cards)
                    self.status_var.set(f"已取消（已完成 {len(cards)} 個單字，未覆蓋匯出檔案）")
                else:
                    self._populate_tree(cards)
                    learned_note = (
                        f"，並新增 {learned_added} 個已學單字" if learned_added else ""
                    )
                    self.status_var.set(
                        f"完成：產生 {len(cards)} 張卡片並匯出至 {output_path.name}{learned_note}"
                    )
                    messagebox.showinfo(
                        "匯出完成",
                        f"成功產生 {len(cards)} 張學習卡片！\n已匯出至：{output_path}{learned_note}",
                    )
            elif event_type == "error":
                self._set_running_state(False)
                self.status_var.set("執行發生錯誤")
                messagebox.showerror("執行錯誤", f"產生卡片時發生錯誤：\n{payload}")

        self.root.after(50, self._poll_queue)

    def _open_output_folder(self) -> None:
        output_path = Path(self.output_path_var.get().strip() or DEFAULT_OUTPUT_PATH)
        target_dir = output_path.parent if output_path.parent.exists() else Path.cwd()
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(target_dir)])
            elif sys.platform.startswith("win"):
                os.startfile(str(target_dir))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(target_dir)])
        except Exception as exc:
            messagebox.showerror("無法開啟資料夾", str(exc))

    def _on_close(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        self.root.destroy()


def launch_gui() -> int:
    """Create and run the Tkinter GUI application."""
    root = tk.Tk()
    VocabCardApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(launch_gui())
