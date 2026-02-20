from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

MONTH_COLUMNS = [str(month) for month in range(1, 13)]
BASE_COLUMNS = ["도서코드", "도서명"]
REQUIRED_COLUMNS = BASE_COLUMNS + MONTH_COLUMNS + ["합계"]
CSV_ENCODINGS = ("cp949", "utf-8-sig")


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(column).replace("\ufeff", "").strip() for column in df.columns]
    drop_columns = [
        column
        for column in cleaned.columns
        if column == "" or str(column).lower().startswith("unnamed:")
    ]
    if drop_columns:
        cleaned = cleaned.drop(columns=drop_columns, errors="ignore")
    return cleaned


def _read_csv_with_fallback(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    last_missing: list[str] | None = None
    for encoding in CSV_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
            cleaned = _clean_columns(df)
            missing = [column for column in REQUIRED_COLUMNS if column not in cleaned.columns]
            if missing:
                last_missing = missing
                continue
            return cleaned
        except Exception as exc:  # pragma: no cover - exercised by runtime data issues
            last_error = exc

    if last_error is not None:
        raise ValueError(f"CSV 로드 실패: {path}") from last_error
    raise ValueError(f"필수 컬럼 누락 ({path.name}): {last_missing}")


def _extract_year_from_filename(path: Path) -> int:
    if not path.stem.isdigit():
        raise ValueError(f"파일명에서 연도를 읽을 수 없습니다: {path.name}")
    return int(path.stem)


def _validate_columns(df: pd.DataFrame, path: Path) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼 누락 ({path.name}): {missing}")


def _normalize_wide_to_long(df: pd.DataFrame, year: int) -> pd.DataFrame:
    work_df = df.copy()

    work_df["도서코드"] = work_df["도서코드"].astype(str).str.strip()
    work_df["도서명"] = work_df["도서명"].astype(str).str.strip()

    # 합계 요약 행은 학습용 데이터에서 제외한다.
    work_df = work_df.loc[work_df["도서코드"] != "합계"].copy()
    work_df = work_df.loc[work_df["도서코드"] != ""].copy()

    long_df = work_df.melt(
        id_vars=BASE_COLUMNS,
        value_vars=MONTH_COLUMNS,
        var_name="month",
        value_name="raw_y",
    )

    long_df["raw_y"] = long_df["raw_y"].astype(str).str.replace(",", "", regex=False).str.strip()
    long_df["raw_y"] = long_df["raw_y"].replace("", pd.NA)
    long_df["y"] = pd.to_numeric(long_df["raw_y"], errors="coerce")

    long_df = long_df.dropna(subset=["y"]).copy()
    long_df["month"] = pd.to_numeric(long_df["month"], errors="coerce").astype("Int64")
    long_df = long_df.dropna(subset=["month"]).copy()

    long_df["ds"] = pd.to_datetime(
        {"year": year, "month": long_df["month"].astype(int), "day": 1},
        errors="coerce",
    )
    long_df = long_df.dropna(subset=["ds"]).copy()

    normalized = long_df[["ds", "y", "도서코드", "도서명"]].reset_index(drop=True)
    normalized["도서코드"] = normalized["도서코드"].astype(str)
    normalized["도서명"] = normalized["도서명"].astype(str)
    normalized["y"] = normalized["y"].astype(float)
    return normalized


def _iter_csv_files(data_dir: Path) -> Iterable[Path]:
    files = sorted(data_dir.glob("*.csv"), key=lambda path: path.name)
    if not files:
        raise FileNotFoundError(f"CSV 파일이 없습니다: {data_dir}")
    return files


def load_and_normalize(data_dir: str | Path) -> pd.DataFrame:
    path = Path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"데이터 폴더가 없습니다: {path}")

    normalized_frames: list[pd.DataFrame] = []

    for csv_path in _iter_csv_files(path):
        year = _extract_year_from_filename(csv_path)
        wide_df = _read_csv_with_fallback(csv_path)
        _validate_columns(wide_df, csv_path)
        normalized_frames.append(_normalize_wide_to_long(wide_df, year))

    if not normalized_frames:
        return pd.DataFrame(columns=["ds", "y", "도서코드", "도서명"])

    all_data = pd.concat(normalized_frames, ignore_index=True)
    all_data = all_data.sort_values(["ds", "도서코드"]).reset_index(drop=True)
    return all_data


def build_aggregate_ts(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("ds", as_index=False)["y"]
        .sum()
        .sort_values("ds")
        .reset_index(drop=True)
    )
    return grouped


def build_book_ts(df: pd.DataFrame, book_code: str) -> pd.DataFrame:
    filtered = df.loc[df["도서코드"] == str(book_code)].copy()
    grouped = (
        filtered.groupby("ds", as_index=False)["y"]
        .sum()
        .sort_values("ds")
        .reset_index(drop=True)
    )
    return grouped


def list_books(df: pd.DataFrame) -> pd.DataFrame:
    books = (
        df[["도서코드", "도서명"]]
        .drop_duplicates()
        .sort_values(["도서코드", "도서명"])
        .reset_index(drop=True)
    )
    return books


def get_data_last_updated(data_dir: str | Path) -> pd.Timestamp | None:
    data_path = Path(data_dir)
    files = list(data_path.glob("*.csv"))
    if not files:
        return None
    return pd.to_datetime(max(path.stat().st_mtime for path in files), unit="s")
