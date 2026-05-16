"""Tkinter GUI for manual inspection of vector search results."""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from rag_demo.config import Settings, get_settings
from rag_demo.embeddings import EmbeddingService
from rag_demo.retrieve import retrieve
from rag_demo.schemas import RetrievedChunk
from rag_demo.vector_store import VectorStore


def format_chunk_title(chunk: RetrievedChunk, index: int) -> str:
    """Return a compact one-line title for a retrieved chunk."""

    location = ""
    if chunk.char_start is not None and chunk.char_end is not None:
        location = f" chars {chunk.char_start}-{chunk.char_end}"

    source = chunk.source or "unknown"
    return f"{index}. {chunk.chunk_id} | score={chunk.score:.4f} | {source}{location}"


def format_chunk_details(chunk: RetrievedChunk, index: int) -> str:
    """Return readable details for a retrieved chunk."""

    title = format_chunk_title(chunk, index)
    return f"{title}\n\n{chunk.text.strip()}"


class SearchGui:
    """Small desktop tool for inspecting local embedding search."""

    def __init__(self, root: tk.Tk, settings: Settings | None = None) -> None:
        self.root = root
        self.settings = settings or get_settings()
        self.embedding_service: EmbeddingService | None = None
        self.vector_store: VectorStore | None = None
        self.results: list[RetrievedChunk] = []
        self.result_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.search_running = False

        self.root.title("rag-book-demo search")
        self.root.geometry("1100x720")
        self.root.minsize(820, 560)

        self.query_var = tk.StringVar()
        self.top_k_var = tk.IntVar(value=self.settings.top_k)
        self.status_var = tk.StringVar(value="Ready")

        self._build_layout()
        self.root.after(100, self._poll_results)

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        query_frame = ttk.Frame(self.root, padding=10)
        query_frame.grid(row=0, column=0, sticky="ew")
        query_frame.columnconfigure(1, weight=1)

        ttk.Label(query_frame, text="Question").grid(row=0, column=0, sticky="w", padx=(0, 8))
        query_entry = ttk.Entry(query_frame, textvariable=self.query_var)
        query_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        query_entry.bind("<Return>", lambda _event: self.start_search())

        ttk.Label(query_frame, text="Top K").grid(row=0, column=2, sticky="w", padx=(0, 8))
        top_k = ttk.Spinbox(query_frame, from_=1, to=20, width=5, textvariable=self.top_k_var)
        top_k.grid(row=0, column=3, sticky="w", padx=(0, 8))

        self.search_button = ttk.Button(query_frame, text="Search", command=self.start_search)
        self.search_button.grid(row=0, column=4, sticky="e")

        body = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        body.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        left = ttk.Frame(body)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        body.add(left, weight=1)

        self.result_list = tk.Listbox(left, activestyle="dotbox", exportselection=False)
        self.result_list.grid(row=0, column=0, sticky="nsew")
        self.result_list.bind("<<ListboxSelect>>", lambda _event: self.show_selected_result())

        result_scroll = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.result_list.yview)
        result_scroll.grid(row=0, column=1, sticky="ns")
        self.result_list.configure(yscrollcommand=result_scroll.set)

        right = ttk.Frame(body)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        body.add(right, weight=3)

        self.detail_text = tk.Text(right, wrap=tk.WORD, padx=10, pady=10)
        self.detail_text.grid(row=0, column=0, sticky="nsew")
        self.detail_text.configure(state=tk.DISABLED)

        detail_scroll = ttk.Scrollbar(right, orient=tk.VERTICAL, command=self.detail_text.yview)
        detail_scroll.grid(row=0, column=1, sticky="ns")
        self.detail_text.configure(yscrollcommand=detail_scroll.set)

        bottom = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)

        ttk.Label(bottom, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
        ttk.Button(bottom, text="Copy chunk", command=self.copy_selected_chunk).grid(row=0, column=1, sticky="e")

        query_entry.focus_set()

    def start_search(self) -> None:
        query = self.query_var.get().strip()
        if not query:
            messagebox.showinfo("Search", "Enter a question or search phrase.")
            return

        if self.search_running:
            return

        try:
            top_k = int(self.top_k_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Search", "Top K must be a number.")
            return

        if top_k <= 0:
            messagebox.showerror("Search", "Top K must be greater than zero.")
            return

        self.search_running = True
        self.search_button.configure(state=tk.DISABLED)
        self.status_var.set("Searching. Loading the model can take a moment on first run.")
        self._set_details("")
        self.result_list.delete(0, tk.END)
        self.results = []

        worker = threading.Thread(target=self._run_search, args=(query, top_k), daemon=True)
        worker.start()

    def _run_search(self, query: str, top_k: int) -> None:
        started_at = time.perf_counter()
        try:
            if self.embedding_service is None:
                self.embedding_service = EmbeddingService(self.settings.embedding_model_name)
            if self.vector_store is None:
                self.vector_store = VectorStore.load(storage_dir=self.settings.storage_dir)

            chunks = retrieve(
                question=query,
                embedding_service=self.embedding_service,
                vector_store=self.vector_store,
                top_k=top_k,
            )
            elapsed = time.perf_counter() - started_at
            self.result_queue.put(("success", (chunks, elapsed)))
        except Exception as exc:  # pragma: no cover - UI error path
            self.result_queue.put(("error", exc))

    def _poll_results(self) -> None:
        try:
            kind, payload = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_results)
            return

        self.search_running = False
        self.search_button.configure(state=tk.NORMAL)

        if kind == "success":
            chunks, elapsed = payload
            self._render_results(chunks)  # type: ignore[arg-type]
            self.status_var.set(f"Found {len(chunks)} chunks in {elapsed:.2f}s")
        else:
            self.status_var.set("Search failed")
            messagebox.showerror("Search failed", str(payload))

        self.root.after(100, self._poll_results)

    def _render_results(self, chunks: list[RetrievedChunk]) -> None:
        self.results = chunks
        self.result_list.delete(0, tk.END)

        for index, chunk in enumerate(chunks, start=1):
            self.result_list.insert(tk.END, format_chunk_title(chunk, index))

        if chunks:
            self.result_list.selection_set(0)
            self.result_list.activate(0)
            self.show_selected_result()
        else:
            self._set_details("No matching chunks found.")

    def show_selected_result(self) -> None:
        selection = self.result_list.curselection()
        if not selection:
            return

        selected_index = int(selection[0])
        chunk = self.results[selected_index]
        self._set_details(format_chunk_details(chunk, selected_index + 1))

    def copy_selected_chunk(self) -> None:
        selection = self.result_list.curselection()
        if not selection:
            return

        chunk = self.results[int(selection[0])]
        self.root.clipboard_clear()
        self.root.clipboard_append(chunk.text)
        self.status_var.set("Chunk text copied")

    def _set_details(self, text: str) -> None:
        self.detail_text.configure(state=tk.NORMAL)
        self.detail_text.delete("1.0", tk.END)
        self.detail_text.insert("1.0", text)
        self.detail_text.configure(state=tk.DISABLED)


def main() -> None:
    """Run the manual vector search GUI."""

    root = tk.Tk()
    SearchGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
