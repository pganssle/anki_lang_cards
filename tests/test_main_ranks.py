"""Rank allocation across runs before the user imports the previous diff."""

import asyncio
import csv
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

from anki_lang_cards import __main__ as main_module
from anki_lang_cards import anki_import
from anki_lang_cards._types import Word


def word(name: str, rank: int | None = None) -> Word:
    return Word(
        rank=rank,
        word=name,
        meaning=name,
        part_of_speech="nm",
        article=None,
        sentences=(),
    )


class FakeAnki:
    highest = 100

    def __init__(self):
        self.ranges = []

    async def retrieve_matching_words(self, deck_name, words, **kwargs):
        return {}

    async def find_highest_rank(self, deck_name, *, max_range, **kwargs):
        self.ranges.append(max_range)
        return self.highest


class EchoModel:
    async def make_queries(self, words, **kwargs):
        for item in words:
            yield item


@pytest.fixture
def anki(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("config.toml").touch()
    Path("output").mkdir()
    client = FakeAnki()
    monkeypatch.setattr(anki_import, "create_client", lambda: nullcontext(client))
    monkeypatch.setattr(
        main_module, "_make_api_obj", lambda **kwargs: nullcontext(EchoModel())
    )
    return client


def run(monkeypatch, name, *args):
    with Path("inputs.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(Word.make_csv_header())
        writer.writerow(word(name).to_csv_line())
    monkeypatch.setattr(
        sys, "argv", ["anki_lang_cards", "--inputs", "inputs.csv", "--no-ui", *args]
    )
    asyncio.run(main_module.main())
    return [w.rank for w in Word.words_from_csv(Path("output/diff_from_existing.csv"))]


def test_pending_output_reserves_ranks_until_import(anki, monkeypatch):
    assert run(monkeypatch, "gato") == [101]
    assert run(monkeypatch, "perro") == [102]
    anki.highest = 150
    assert run(monkeypatch, "libro") == [151]
    rows = Word.words_from_csv(Path("output/output.csv"))
    assert [w.rank for w in rows] == [101, 102, 151]


def test_exported_deck_also_reserves_pending_output(anki, monkeypatch):
    with Path("deck.txt").open("w", newline="") as handle:
        handle.write("#separator:tab\n#html:true\n")
        csv.writer(handle, dialect="excel-tab").writerow(word("sol", 200).to_csv_line())
    assert run(monkeypatch, "gato", "--exported-deck", "deck.txt") == [201]
    assert run(monkeypatch, "perro", "--exported-deck", "deck.txt") == [202]
    assert anki.ranges == []


def test_zero_is_an_explicit_start_rank(anki, monkeypatch):
    assert run(monkeypatch, "gato", "--start-rank-at", "0") == [0]
    assert anki.ranges == []
    assert word("gato", 0).to_csv_line()[0] == 0


def test_search_range_includes_extra_split_cards(anki, monkeypatch):
    split = main_module.Classification(
        to_llm=(word("gato"),), include_directly=(word("gata"),), skipped=()
    )
    monkeypatch.setattr(
        main_module, "_classify_for_generation", lambda *args, **kwargs: split
    )
    assert run(monkeypatch, "gato") == [101, 102]
    assert anki.ranges == [2]
