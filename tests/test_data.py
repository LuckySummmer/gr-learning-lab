from pathlib import Path

import pytest

from gr_lab.data import load_items


def _make_row(raw_item_id: int, title: str, genres: list[int]) -> str:
    """构造一行测试记录：前 5 列信息，加上 19 个类型标志。"""
    fields = [str(raw_item_id), title, "", "", ""]
    fields.extend(str(genre) for genre in genres)
    return "|".join(fields) + "\n"


def test_sort_and_index(tmp_path: Path) -> None:
    """乱序且不连续的 ID 应按数值排序，索引连续，内容保持对应。"""
    genres_42 = [0, 0, 0, 1, 1, 1] + [0] * 13
    genres_7 = [0, 1] + [0] * 17
    genres_100 = [0] * 18 + [1]
    text = (
        _make_row(42, "Café (2000)", genres_42)
        + _make_row(7, "Film 7 (2001)", genres_7)
        + _make_row(100, "Film 100 (2002)", genres_100)
    )
    path = tmp_path / "u.item"
    path.write_text(text, encoding="latin-1")

    items = load_items(path)

    assert [item["raw_item_id"] for item in items] == [7, 42, 100]
    assert [item["item_index"] for item in items] == [0, 1, 2]
    assert [item["title"] for item in items] == [
        "Film 7 (2001)",
        "Café (2000)",
        "Film 100 (2002)",
    ]
    assert [item["genres"] for item in items] == [genres_7, genres_42, genres_100]


def test_duplicate_id(tmp_path: Path) -> None:
    """即使标题不同，重复的原始 ID 也必须报错，并指出第二行。"""
    genres = [0] * 19
    text = (
        _make_row(7, "First film (2000)", genres)
        + _make_row(7, "Second film (2001)", genres)
    )
    path = tmp_path / "u.item"
    path.write_text(text, encoding="latin-1")

    with pytest.raises(ValueError, match=r"第\s*2\s*行.*重复"):
        load_items(path)
