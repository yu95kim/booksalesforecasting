from __future__ import annotations

from pathlib import Path

from src.data_loader import build_aggregate_ts, build_book_ts, load_and_normalize


def _write_csv(path: Path, content: str, encoding: str) -> None:
    path.write_bytes(content.encode(encoding))


def test_load_and_normalize_cp949_and_summary_row_removed(tmp_path: Path) -> None:
    content = (
        ",도서코드,도서명,1,2,3,4,5,6,7,8,9,10,11,12,합계\n"
        ",1001,테스트도서,10,,-3,,,,,,,,,,7\n"
        ",합계,,10,0,0,0,0,0,0,0,0,0,0,0,10\n"
    )
    _write_csv(tmp_path / "2020.csv", content, "cp949")

    normalized = load_and_normalize(tmp_path)

    assert set(normalized["도서코드"]) == {"1001"}
    assert len(normalized) == 2
    assert list(normalized["y"]) == [10.0, -3.0]
    assert normalized["ds"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-01-01",
        "2020-03-01",
    ]


def test_utf8_sig_fallback_loads_successfully(tmp_path: Path) -> None:
    content = (
        ",도서코드,도서명,1,2,3,4,5,6,7,8,9,10,11,12,합계\n"
        ",1002,국제금융,5,,,,,,,,,,,,5\n"
    )
    _write_csv(tmp_path / "2021.csv", content, "utf-8-sig")

    normalized = load_and_normalize(tmp_path)

    assert len(normalized) == 1
    assert normalized.iloc[0]["도서코드"] == "1002"
    assert float(normalized.iloc[0]["y"]) == 5.0


def test_aggregate_and_book_series_builders(tmp_path: Path) -> None:
    content_2020 = (
        ",도서코드,도서명,1,2,3,4,5,6,7,8,9,10,11,12,합계\n"
        ",1001,테스트도서,10,0,,,,,,,,,,,10\n"
        ",1002,다른도서,3,4,,,,,,,,,,,7\n"
    )
    content_2021 = (
        ",도서코드,도서명,1,2,3,4,5,6,7,8,9,10,11,12,합계\n"
        ",1001,테스트도서,2,1,,,,,,,,,,,3\n"
    )
    _write_csv(tmp_path / "2020.csv", content_2020, "cp949")
    _write_csv(tmp_path / "2021.csv", content_2021, "cp949")

    normalized = load_and_normalize(tmp_path)
    aggregate = build_aggregate_ts(normalized)
    book = build_book_ts(normalized, "1001")

    assert aggregate["y"].sum() == normalized["y"].sum()
    assert len(book) == 4
    assert set(book["ds"].dt.strftime("%Y-%m")) == {"2020-01", "2020-02", "2021-01", "2021-02"}
