"""Tests for raw book preprocessing helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def _load_preprocess_module() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "preprocess_book.py"
    spec = importlib.util.spec_from_file_location("preprocess_book", script_path)
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clean_libru_text_removes_header_and_footer() -> None:
    module = _load_preprocess_module()
    raw_text = """
Толстой Лев Николаевич
Lib.ru/Классика: [Регистрация]
Скачать FB2

ВОЙНА И МИР

ТОМ ПЕРВЫЙ

ЧАСТЬ ПЕРВАЯ.

I.
Текст романа.

Комментарии: 142, последний от 27/11/2017.
Оценка: 3.51*1589 Ваша оценка:
Связаться с программистом сайта.
"""

    cleaned = module.clean_libru_text(raw_text)

    assert cleaned.startswith("ВОЙНА И МИР")
    assert "Текст романа." in cleaned
    assert "Lib.ru" not in cleaned
    assert "Комментарии:" not in cleaned
    assert "Связаться с программистом сайта" not in cleaned


def test_clean_libru_text_still_normalizes_when_markers_are_missing() -> None:
    module = _load_preprocess_module()

    cleaned = module.clean_libru_text("  Первая\xa0строка.\r\n\r\n\r\nВторая строка.  ")

    assert cleaned == "Первая строка.\n\nВторая строка."
