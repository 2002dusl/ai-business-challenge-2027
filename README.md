# 이커머스 리뷰 기반 반품·불만 조기 경보 대시보드

AI Business (2026-2) Term Project · AI Business Challenge 2027 제출용 Streamlit 웹앱입니다.

## 개요

- 공개 데이터: Kaggle **Women's E-Commerce Clothing Reviews** (23,486건, `data/reviews.csv`)
- 비추천 리뷰(Recommended IND = 0)를 반품·불만 위험의 대리 지표로 두고, 리뷰 텍스트(TF-IDF 1~2gram)와 별점·부서·연령을 결합한 로지스틱 회귀 모델로 위험도를 예측합니다.
- 구성 탭
  1. **대시보드** — 핵심 지표, 별점 분포, 부서별 비추천률, 개선 우선순위 상품
  2. **불만 원인 분석** — 5개 테마(사이즈·핏, 소재·품질, 디자인·색상, 가격·가치, 배송·반품) 언급률 비교와 부서별 불만 키워드
  3. **예측 모델** — ROC-AUC·PR-AUC, 혼동 행렬, 모델 비교, 위험 키워드
  4. **실시간 진단** — 리뷰 본문·별점·부서·연령 입력 시 위험 확률과 주요 원인, 권장 대응
  5. **ROI 시뮬레이터** — 불만률·반품률 개선에 따른 월·연간 절감액, 순이익, 투자수익률, 회수 기간

## 접속

- 앱 주소: Streamlit Community Cloud (배포 링크는 보고서 및 제출 자료 참고)
- 접속 비밀번호: 수업 공지 기준 (`kmis`)

## 실행 방법

```bash
pip install -r requirements.txt
streamlit run app.py
```

외부 API 키 없이 로컬 데이터와 scikit-learn 모델만으로 동작합니다. 첫 화면에서 데이터 로드와 모델 학습에 몇 초가 걸립니다.

## 파일 구성

- `app.py` — 앱 본체 (데이터 전처리, 모델 학습, 5개 탭 UI)
- `data/reviews.csv` — Kaggle Women's E-Commerce Clothing Reviews 원본 데이터
- `requirements.txt` — 필요 패키지
