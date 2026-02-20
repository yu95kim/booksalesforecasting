# 도서 판매 예측 파일럿

Streamlit + Prophet 기반의 내부 공유용 도서 판매 예측 앱입니다.

## 기능
- 전체 판매 합계 기준 향후 6/12/18개월 예측
- 도서별 선택 예측(선택 시 즉시 학습)
- 최근 6개월 홀드아웃 백테스트(MAE, MAPE)
- `Data/*.csv` 갱신 후 앱 재실행만으로 데이터 반영

## 데이터 규칙
- 위치: `Data/*.csv`
- 파일명: 연도 숫자 (`2020.csv`, `2026.csv` 등)
- 인코딩: 기본 `cp949`, 실패 시 `utf-8-sig` 폴백
- 필수 컬럼:
  - `도서코드`, `도서명`, `1`~`12`, `합계`
- 처리 규칙:
  - `도서코드 == 합계` 요약 행 제외
  - 빈 월 값은 결측으로 간주하고 학습에서 제외
  - 음수 판매값은 원본 유지

## 실행 방법 (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## 프로젝트 구조
```text
app.py
src/
  data_loader.py
  forecast.py
  charts.py
Data/
tests/
```

## 테스트
```powershell
pytest -q
```

## 운영 절차
1. `Data` 폴더에 최신 연도 CSV를 추가/교체한다.
2. 앱 프로세스를 재시작한다.
3. 상단의 데이터 기준 기간/갱신 시각을 확인한다.
