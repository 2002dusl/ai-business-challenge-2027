"""이커머스 리뷰 기반 반품·불만 조기 경보 대시보드

AI Business (2026-2) Term Project - AI Business Challenge 2027
데이터: Kaggle Women's E-Commerce Clothing Reviews (23,486건, data/reviews.csv)
"""

from pathlib import Path
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

PASSWORD = "kmis"
DATA_PATH = Path(__file__).resolve().parent / "data" / "reviews.csv"
RETURN_PATTERN = r"\breturn(?:ed|ing|s)?\b"
RATINGS = [1, 2, 3, 4, 5]
DEPT_ORDER = ["Dresses", "Tops", "Bottoms", "Intimate", "Jackets", "Trend"]
RATING_COLORS = ["#c0392b", "#e07a5f", "#f2cc8f", "#81b29a", "#2a6f5e"]
NAVY = "#1f3550"
RED = "#c8474f"
TEAL = "#2a7f8f"

THEMES = {
    "사이즈·핏": [
        "tight", "loose", "boxy", "shapeless", "petite", "sizing", "huge", "wide",
        "narrow", "short", "long", "small", "large", "fit",
    ],
    "소재·품질": [
        "cheap", "cheaply", "fabric", "material", "quality", "thin", "thick", "scratchy",
        "itchy", "stiff", "flimsy", "defective", "acrylic", "polyester", "rough",
        "uncomfortable", "poorly",
    ],
    "디자인·색상": [
        "color", "colors", "colour", "pattern", "print", "design", "neckline", "cut",
        "look", "looked", "looks", "picture", "photos", "drab", "dull", "weird", "odd",
        "strange", "ugly", "awkward", "expected", "expectations",
    ],
    "가격·가치": ["price", "expensive", "worth", "value", "money", "cost", "sale", "overpriced"],
    "배송·반품": [
        "shipping", "shipped", "arrived", "order", "ordered", "customer", "service",
        "return", "returned", "returning", "refund",
    ],
}

THEME_ACTIONS = {
    "사이즈·핏": "상세페이지 상단에 실측 치수표와 모델 착용 사이즈를 명시하고, 같은 상품의 반품 사유를 '사이즈'로 자동 분류해 기획팀에 주간 보고",
    "소재·품질": "소재 혼용률·비침·촉감·관리 방법을 상세페이지 앞쪽에 표기하고, 리뷰 사진을 상단에 배치. 해당 생산 배치의 봉제·원단 검수를 우선 실시",
    "디자인·색상": "보정을 줄인 착용 사진과 색상 비교컷을 추가하고, 모델 키·체형 정보를 함께 표기",
    "가격·가치": "가격 대비 가치를 설명하는 소재·코디 정보를 보강하거나 시즌 프로모션 대상으로 검토",
    "배송·반품": "교환·반품 절차와 배송 안내를 자동 응답 템플릿으로 정리하고, 고객에게 선제 안내 메시지 발송",
}

SAMPLE_REVIEWS = [
    {
        "name": "예시 1 · 별점 2점 Dresses",
        "text": (
            "Disappointing This dress was not what i had hoped! from the online pictures, "
            "i had high hopes, but the fit was really wonky and the material seemed cheap. "
            "the arm holes were too big and made the dress seem more like a bathing suit "
            "cover up than a classy summer dress. needless to say, it's going back!"
        ),
        "rating": 2,
        "department": "Dresses",
        "age": 27,
    },
    {
        "name": "예시 2 · 별점 3점 Tops",
        "text": (
            "Huuuuge Dang, i got a small and was still swimming in it. it's made of the fabric "
            "that increasingly seems to be the fabric of choice for all things t-shirt-y "
            "soft and thin-ish, a bit translucent. i'd rather wait for something more "
            "formfitting and flattering- back it went."
        ),
        "rating": 3,
        "department": "Tops",
        "age": 43,
    },
    {
        "name": "예시 3 · 별점 5점 Tops",
        "text": (
            "Soft & lovely This poncho is so cute i love the plaid check design, the colors "
            "look like sorbet & cream and it will pair well with a turtleneck and jeans or "
            "pencil skirt and heels. i love this look for fall and it can roll right into "
            "spring. great buy!!"
        ),
        "rating": 5,
        "department": "Tops",
        "age": 23,
    },
]

CSS = """
<style>
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1260px; }
.hero { background: #1f3550; color: #ffffff; border-radius: 14px; padding: 26px 30px 22px; margin-bottom: 20px; }
.hero .tag { font-size: 0.74rem; letter-spacing: 0.14em; opacity: 0.72; font-weight: 600; }
.hero h1 { font-size: 1.85rem; margin: 8px 0 6px; padding: 0; color: #ffffff; letter-spacing: -0.02em; }
.hero p { margin: 0; opacity: 0.86; font-size: 0.94rem; }
.kpi { background: #f4f7fa; border: 1px solid #e2e8ef; border-radius: 12px; padding: 15px 18px; height: 100%; }
.kpi-label { font-size: 0.82rem; color: #5b6b7d; font-weight: 600; }
.kpi-value { font-size: 1.72rem; font-weight: 800; color: #1f3550; line-height: 1.25; margin-top: 2px; }
.kpi-sub { font-size: 0.8rem; color: #6b7a8c; margin-top: 2px; }
.insight { background: #f4f7fa; border-left: 4px solid #1f3550; border-radius: 6px; padding: 13px 18px; font-size: 0.93rem; line-height: 1.7; color: #1f2937; margin: 6px 0 10px; }
.sec { font-size: 1.02rem; font-weight: 700; color: #1f3550; margin: 4px 0 0; }
.note { font-size: 0.82rem; color: #6b7a8c; line-height: 1.55; }
.risk-card { border-radius: 14px; padding: 20px 24px; color: #ffffff; margin-bottom: 12px; }
.risk-card .label { font-size: 0.82rem; opacity: 0.88; font-weight: 600; letter-spacing: 0.04em; }
.risk-card .value { font-size: 2.7rem; font-weight: 800; line-height: 1.15; }
.risk-card .grade { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
.risk-card .desc { font-size: 0.88rem; opacity: 0.9; margin-top: 6px; line-height: 1.5; }
.bar-track { background: rgba(255,255,255,0.22); border-radius: 6px; height: 9px; margin-top: 12px; overflow: hidden; }
.bar-fill { background: #ffffff; height: 9px; border-radius: 6px; }
.term { display: inline-block; background: #fdecec; color: #9b2c33; border-radius: 6px; padding: 4px 10px; margin: 3px 4px 3px 0; font-size: 0.88rem; font-weight: 600; }
.term.safe { background: #e6f4f1; color: #1d6b5c; }
.empty-note { font-size: 0.85rem; color: #6b7a8c; }
.login-hero { background: #1f3550; border-radius: 14px; padding: 30px 28px 24px; color: #ffffff; margin-bottom: 16px; }
.login-hero .tag { font-size: 0.72rem; letter-spacing: 0.14em; opacity: 0.72; font-weight: 600; }
.login-hero h1 { font-size: 1.55rem; margin: 8px 0 6px; padding: 0; color: #ffffff; }
.login-hero p { margin: 0; font-size: 0.88rem; opacity: 0.85; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { font-weight: 600; padding-left: 14px; padding-right: 14px; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }
</style>
"""


# ---------------------------------------------------------------------------
# 데이터와 모델
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
    df["text"] = (df["Title"].fillna("") + " " + df["Review Text"].fillna("")).str.strip()
    df["Department Name"] = df["Department Name"].fillna("Unspecified")
    df["label"] = (df["Recommended IND"] == 0).astype(int)
    df["mentions_return"] = df["text"].str.contains(RETURN_PATTERN, case=False, regex=True)
    return df


def theme_pattern(words):
    return r"\b(?:" + "|".join(words) + r")\b"


def matched_themes(text):
    lowered = str(text).lower()
    return {name: len(re.findall(theme_pattern(words), lowered)) for name, words in THEMES.items()}


@st.cache_data(show_spinner=False)
def theme_summary():
    df = load_data()
    y = df["label"].to_numpy()
    lowered = df["text"].str.lower()
    rows = []
    for dept, sub in df.groupby("Department Name"):
        if dept == "Unspecified":
            continue
        mask_bad = y[sub.index] == 1
        mask_good = y[sub.index] == 0
        for name, words in THEMES.items():
            hit = lowered.loc[sub.index].str.contains(theme_pattern(words), regex=True).to_numpy()
            bad_rate = hit[mask_bad].mean() if mask_bad.any() else np.nan
            good_rate = hit[mask_good].mean() if mask_good.any() else np.nan
            rows.append({
                "부서": dept,
                "테마": name,
                "비추천 언급률": bad_rate,
                "추천 언급률": good_rate,
                "배수": bad_rate / good_rate if good_rate else np.nan,
            })
    overall = []
    for name, words in THEMES.items():
        hit = lowered.str.contains(theme_pattern(words), regex=True).to_numpy()
        bad_rate = hit[y == 1].mean()
        good_rate = hit[y == 0].mean()
        overall.append({
            "부서": "전체",
            "테마": name,
            "비추천 언급률": bad_rate,
            "추천 언급률": good_rate,
            "배수": bad_rate / good_rate,
        })
    overall = pd.DataFrame(overall)
    dept_df = pd.DataFrame(rows)
    return pd.concat([overall, dept_df], ignore_index=True)


@st.cache_data(show_spinner=False)
def driver_keywords():
    df = load_data()
    rows = []
    targets = [("전체", df)]
    for dept in sorted(df["Department Name"].unique()):
        if dept != "Unspecified":
            targets.append((dept, df[df["Department Name"] == dept]))
    for name, sub in targets:
        sub = sub[sub["text"].str.len() > 0]
        y = (sub["Recommended IND"] == 0).to_numpy()
        vectorizer = CountVectorizer(stop_words="english", min_df=3)
        X = vectorizer.fit_transform(sub["text"].str.lower())
        terms = vectorizer.get_feature_names_out()
        c_bad = np.asarray(X[y].sum(axis=0)).ravel()
        c_good = np.asarray(X[~y].sum(axis=0)).ravel()
        log_odds = np.log(((c_bad + 0.5) / (y.sum() + 1.0)) / ((c_good + 0.5) / ((~y).sum() + 1.0)))
        total = c_bad + c_good
        shrink = 20.0 if len(sub) >= 1000 else 8.0
        score = log_odds * total / (total + shrink)
        min_bad = 20 if len(sub) >= 6000 else (10 if len(sub) >= 1000 else 4)
        cand = np.where(c_bad >= min_bad)[0]
        order = cand[np.argsort(-score[cand])][:10]
        for i in order:
            rows.append({
                "부서": name,
                "키워드": terms[i],
                "불만 언급": int(c_bad[i]),
                "추천 언급": int(c_good[i]),
                "점수": float(score[i]),
            })
    return pd.DataFrame(rows)


def structured_matrix(frame, departments, age_mean, age_std):
    age = ((frame["Age"].to_numpy(dtype=float) - age_mean) / age_std).reshape(-1, 1)
    dept_names = frame["Department Name"].to_numpy()
    dept = np.column_stack([(dept_names == d).astype(float) for d in departments])
    ratings = frame["Rating"].to_numpy()
    rating = np.column_stack([(ratings == r).astype(float) for r in RATINGS])
    return csr_matrix(np.hstack([age, dept, rating]))


def binary_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    order = np.argsort(-y_prob)
    sorted_true = y_true[order]
    cumulative_recall = np.cumsum(sorted_true) / max(sorted_true.sum(), 1)
    k = int(np.searchsorted(cumulative_recall, 0.8) + 1)
    k = min(k, len(y_true))
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "ap": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((y_pred == y_true).mean()),
        "flag_rate": float(y_pred.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "top20_precision": float(sorted_true[:k].mean()),
        "top20_share": float(k / len(y_true)),
    }


@st.cache_resource(show_spinner=False)
def train_bundle():
    df = load_data()
    y = df["label"].to_numpy()
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    departments = sorted(df["Department Name"].unique().tolist())
    age_mean = float(train_df["Age"].mean())
    age_std = float(train_df["Age"].std())

    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True, stop_words="english"
    )
    X_train_text = vec.fit_transform(train_df["text"])
    X_test_text = vec.transform(test_df["text"])
    S_train = structured_matrix(train_df, departments, age_mean, age_std)
    S_test = structured_matrix(test_df, departments, age_mean, age_std)

    combined = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
    combined.fit(hstack([X_train_text, S_train], format="csr"), y_train)

    text_only = LogisticRegression(C=3.0, max_iter=3000, class_weight="balanced")
    text_only.fit(X_train_text, y_train)

    meta_only = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
    meta_only.fit(S_train, y_train)

    p_combined = combined.predict_proba(hstack([X_test_text, S_test], format="csr"))[:, 1]
    p_text = text_only.predict_proba(X_test_text)[:, 1]
    p_meta = meta_only.predict_proba(S_test)[:, 1]

    rule_pred = (test_df["Rating"].to_numpy() <= 2).astype(int)
    rp = rule_pred.mean()
    rule_recall = ((rule_pred == 1) & (y_test == 1)).sum() / y_test.sum()
    rule_precision = ((rule_pred == 1) & (y_test == 1)).sum() / max(rule_pred.sum(), 1)
    rule_f1 = 2 * rule_precision * rule_recall / (rule_precision + rule_recall)

    high_mask = test_df["Rating"].to_numpy() >= 3
    high_metrics = {
        "n": int(high_mask.sum()),
        "bad": int(y_test[high_mask].sum()),
        "rate": float(y_test[high_mask].mean()),
        "auc_combined": float(roc_auc_score(y_test[high_mask], p_combined[high_mask])),
        "ap_combined": float(average_precision_score(y_test[high_mask], p_combined[high_mask])),
        "auc_text": float(roc_auc_score(y_test[high_mask], p_text[high_mask])),
    }

    terms = np.array(vec.get_feature_names_out())
    coef = combined.coef_[0]
    text_coef = coef[: len(terms)]
    artifact = {"couldn", "didn", "doesn", "isn", "wasn", "weren", "wouldn", "shouldn", "won", "don", "aren", "hasn", "haven", "hadn", "mustn", "did", "just", "really", "very", "quite"}
    keep = np.array([(" " not in t) and ("'" not in t) and (t not in artifact) for t in terms])
    order = np.where(keep)[0]
    order = order[np.argsort(text_coef[order])]
    risk_terms = pd.DataFrame({
        "키워드": terms[order[::-1][:14]],
        "계수": text_coef[order[::-1][:14]],
    })
    safe_terms = pd.DataFrame({
        "키워드": terms[order[:10]],
        "계수": text_coef[order[:10]],
    })

    return {
        "vec": vec,
        "combined": combined,
        "text_only": text_only,
        "meta_only": meta_only,
        "departments": departments,
        "age_mean": age_mean,
        "age_std": age_std,
        "terms": terms,
        "text_coef": text_coef,
        "full_coef": coef,
        "y_test": y_test,
        "p_combined": p_combined,
        "p_text": p_text,
        "p_meta": p_meta,
        "test_rating": test_df["Rating"].to_numpy(),
        "metrics": {
            "combined": binary_metrics(y_test, p_combined, 0.5),
            "text": binary_metrics(y_test, p_text, 0.5),
            "meta": binary_metrics(y_test, p_meta, 0.5),
            "rule": {
                "precision": float(rule_precision),
                "recall": float(rule_recall),
                "f1": float(rule_f1),
                "flag_rate": float(rp),
            },
        },
        "high": high_metrics,
        "risk_terms": risk_terms,
        "safe_terms": safe_terms,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }


def score_review(text, rating, department, age, bundle):
    vec = bundle["vec"]
    model = bundle["combined"]
    x_text = vec.transform([text])
    frame = pd.DataFrame({"Age": [age], "Department Name": [department], "Rating": [rating]})
    x_struct = structured_matrix(frame, bundle["departments"], bundle["age_mean"], bundle["age_std"])
    x = hstack([x_text, x_struct], format="csr")
    logit = float(model.decision_function(x)[0])
    prob = float(1 / (1 + np.exp(-logit)))

    n_terms = x_text.shape[1]
    struct_coef = bundle["full_coef"][n_terms:]
    row = x_text.tocoo()
    idxs = row.col
    contrib = row.data * bundle["text_coef"][idxs]
    pairs = sorted(zip(bundle["terms"][idxs], contrib), key=lambda t: t[1])
    risk_terms = [(t, float(c)) for t, c in reversed(pairs) if c > 0][:5]
    safe_terms = [(t, float(c)) for t, c in pairs if c < 0][:3]

    age_z = (age - bundle["age_mean"]) / bundle["age_std"]
    struct_parts = {
        "연령": float(struct_coef[0] * age_z),
        "부서": float(struct_coef[1 + bundle["departments"].index(department)]),
        "별점": float(struct_coef[1 + len(bundle["departments"]) + (rating - 1)]),
    }
    return {
        "prob": prob,
        "logit": logit,
        "risk_terms": risk_terms,
        "safe_terms": safe_terms,
        "struct": struct_parts,
    }


# ---------------------------------------------------------------------------
# 공통 UI 조각
# ---------------------------------------------------------------------------

def kpi(col, label, value, sub=""):
    col.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def won(amount):
    return f"{amount:,.0f}원"


def won_short(amount):
    if abs(amount) >= 100_000_000:
        return f"{amount / 100_000_000:.1f}억 원"
    if abs(amount) >= 10_000:
        return f"{amount / 10_000:,.0f}만 원"
    return f"{amount:,.0f}원"


def styled_bar_chart(data, x_field, x_title, color_field=None, x_format="", sort_desc=True):
    base = alt.Chart(data)
    if color_field:
        encoding_color = alt.Color(f"{color_field}:N", scale=alt.Scale(scheme="blues"), legend=None)
    else:
        encoding_color = alt.value(NAVY)
    chart = base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y(f"{x_field}:N", sort="-x" if sort_desc else None, title=None,
                axis=alt.Axis(labelLimit=220, labelFontSize=12)),
        x=alt.X("값:Q", title=x_title, axis=alt.Axis(format=x_format, grid=True)),
        color=encoding_color,
        tooltip=list(data.columns),
    )
    return chart


def decile_lift(bundle):
    p = bundle["p_combined"]
    y = bundle["y_test"]
    decile = pd.qcut(pd.Series(p), 10, labels=False, duplicates="drop") + 1
    out = pd.DataFrame({"decile": decile.to_numpy(), "y": y}).groupby("decile")["y"].agg(
        비추천율="mean", 리뷰수="size"
    ).reset_index()
    out["구간"] = out["decile"].map(lambda d: f"{int(d) * 10 - 9}~{int(d) * 10}%")
    return out


# ---------------------------------------------------------------------------
# 로그인
# ---------------------------------------------------------------------------

def login_gate():
    st.markdown(CSS, unsafe_allow_html=True)
    left, mid, right = st.columns([1, 1.1, 1])
    with mid:
        st.markdown(
            '<div class="login-hero"><div class="tag">AI BUSINESS CHALLENGE 2027</div>'
            "<h1>리뷰 조기경보 대시보드</h1>"
            "<p>이커머스 리뷰에서 반품·불만 위험을 먼저 찾아냅니다.</p></div>",
            unsafe_allow_html=True,
        )
        with st.form("login_form"):
            password = st.text_input("접속 비밀번호", type="password", placeholder="비밀번호를 입력하세요")
            submitted = st.form_submit_button("입장", type="primary", width="stretch")
        if submitted:
            if password.strip() == PASSWORD:
                st.session_state["authed"] = True
                st.rerun()
            else:
                st.error("비밀번호가 맞지 않습니다.")
        st.markdown(
            '<div class="note" style="margin-top:14px;">AI Business (2026-2) Term Project<br>'
            "경영학과 최승연 (202143316)</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 탭 1. 대시보드
# ---------------------------------------------------------------------------

def tab_overview(df):
    n_all = len(df)
    n_bad = int(df["label"].sum())
    n_return = int(df["mentions_return"].sum())
    return_rate = n_return / n_all
    bad_return_rate = df.loc[df["label"] == 1, "mentions_return"].mean()

    cols = st.columns(4)
    kpi(cols[0], "전체 리뷰", f"{n_all:,}건", "Kaggle 공개 데이터 · 1,206개 상품")
    kpi(cols[1], "비추천(불만 위험) 리뷰", f"{n_bad:,}건", f"전체의 {n_bad / n_all * 100:.1f}%")
    kpi(cols[2], "평균 별점", f"{df['Rating'].mean():.2f}점", "5점 만점")
    kpi(cols[3], "반품 언급 리뷰", f"{n_return:,}건", f"전체 {return_rate * 100:.1f}% · 비추천 리뷰의 {bad_return_rate * 100:.1f}%")

    st.markdown("")
    left, right = st.columns([1, 1.15])
    with left:
        st.markdown('<div class="sec">별점 분포와 비추천 비율 (건)</div>', unsafe_allow_html=True)
        rating_df = df.copy()
        rating_df["구분"] = np.where(rating_df["label"] == 1, "비추천", "추천")
        grouped = rating_df.groupby(["Rating", "구분"]).size().reset_index(name="리뷰 수")
        chart = alt.Chart(grouped).mark_bar().encode(
            x=alt.X("Rating:O", title="별점", axis=alt.Axis(labelAngle=0, titlePadding=8)),
            y=alt.Y("리뷰 수:Q", title=None),
            color=alt.Color(
                "구분:N",
                scale=alt.Scale(domain=["추천", "비추천"], range=["#a9bfd4", RED]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Rating:O", "구분:N", "리뷰 수:Q"],
        ).properties(height=290)
        st.altair_chart(chart, width="stretch")
        st.markdown(
            '<div class="note">별점이 낮을수록 비추천이 몰리지만, 비추천 4,172건 중 1,875건(44.9%)은 '
            "별점 3점 이상에서 나옵니다.</div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="sec">부서별 비추천률</div>', unsafe_allow_html=True)
        dept = df.groupby("Department Name").agg(
            리뷰수=("label", "size"), 비추천=("label", "sum"), 비추천률=("label", "mean")
        ).reset_index()
        dept = dept[dept["Department Name"] != "Unspecified"].sort_values("비추천률", ascending=False)
        dept["표시"] = dept["비추천률"].map(lambda v: f"{v * 100:.1f}%")
        dept["비추천률(%)"] = dept["비추천률"] * 100
        base = alt.Chart(dept).encode(
            y=alt.Y("Department Name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=120)),
            x=alt.X("비추천률(%):Q", title="비추천 리뷰 비율 (%)",
                    axis=alt.Axis(grid=True, titlePadding=8)),
        )
        bars = base.mark_bar(color=NAVY, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            tooltip=[
                alt.Tooltip("Department Name:N", title="부서"),
                alt.Tooltip("리뷰수:Q", title="리뷰 수", format=","),
                alt.Tooltip("비추천:Q", title="비추천", format=","),
                alt.Tooltip("비추천률(%):Q", title="비추천률", format=".1f"),
            ]
        )
        labels = base.mark_text(align="left", dx=4, fontSize=12, color="#1f3550").encode(text="표시:N")
        st.altair_chart((bars + labels).properties(height=290), width="stretch")
        st.markdown(
            '<div class="note">Trend는 비추천률이 가장 높지만 리뷰가 119건뿐입니다. '
            "규모까지 감안하면 Dresses(19.2%)와 Tops(18.5%)가 핵심입니다.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("")
    left2, right2 = st.columns([1.15, 1])
    with left2:
        st.markdown('<div class="sec">개선 우선순위 상품 Top 8 (비추천 리뷰 수 기준)</div>', unsafe_allow_html=True)
        cls = df[df["Department Name"] != "Unspecified"].groupby(["Class Name", "Department Name"]).agg(
            리뷰수=("label", "size"), 비추천=("label", "sum"), 비추천률=("label", "mean")
        ).reset_index()
        cls = cls.sort_values("비추천", ascending=False).head(8)
        cls["표시"] = cls.apply(lambda r: f"{int(r['비추천']):,}건 ({r['비추천률'] * 100:.1f}%)", axis=1)
        cls["비추천률(%)"] = cls["비추천률"] * 100
        base = alt.Chart(cls).encode(
            y=alt.Y("Class Name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=140)),
            x=alt.X("비추천:Q", title="비추천 리뷰 수 (건)", axis=alt.Axis(titlePadding=8)),
        )
        bars = base.mark_bar(color=TEAL, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            tooltip=[
                alt.Tooltip("Class Name:N", title="상품군"),
                alt.Tooltip("Department Name:N", title="부서"),
                alt.Tooltip("리뷰수:Q", title="리뷰 수", format=","),
                alt.Tooltip("비추천:Q", title="비추천 리뷰", format=","),
                alt.Tooltip("비추천률(%):Q", title="비추천률", format=".1f"),
            ]
        )
        labels = base.mark_text(align="left", dx=4, fontSize=12, color="#1f3550").encode(text="표시:N")
        st.altair_chart((bars + labels).properties(height=300), width="stretch")

    with right2:
        st.markdown('<div class="sec">부서별 요약</div>', unsafe_allow_html=True)
        table = df[df["Department Name"] != "Unspecified"].groupby("Department Name").agg(
            리뷰수=("label", "size"),
            평균별점=("Rating", "mean"),
            비추천수=("label", "sum"),
            비추천률=("label", "mean"),
            반품언급률=("mentions_return", "mean"),
        ).reset_index().sort_values("비추천률", ascending=False)
        table["평균별점"] = table["평균별점"].round(2)
        table["비추천률"] = (table["비추천률"] * 100).round(1)
        table["반품언급률"] = (table["반품언급률"] * 100).round(1)
        table = table.rename(columns={"Department Name": "부서"})
        st.dataframe(
            table,
            hide_index=True,
            height=250,
            column_config={
                "리뷰수": st.column_config.NumberColumn("리뷰 수", format="%d"),
                "평균별점": st.column_config.NumberColumn("평균 별점", format="%.2f"),
                "비추천수": st.column_config.NumberColumn("비추천", format="%d"),
                "비추천률": st.column_config.NumberColumn("비추천률 (%)", format="%.1f"),
                "반품언급률": st.column_config.NumberColumn("반품 언급률 (%)", format="%.1f"),
            },
        )

    st.markdown(
        '<div class="insight"><b>요약</b> &nbsp;전체 리뷰의 17.8%가 비추천이며, 비추천 리뷰의 21.4%는 '
        "본문에 반품(return)을 직접 언급합니다. 비추천 리뷰가 가장 많은 상품군은 Dresses(1,212건), "
        "Knits(883건), Blouses(588건) 순으로, 이 세 상품군부터 원인을 분석하는 것이 우선입니다.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 탭 2. 불만 원인 분석
# ---------------------------------------------------------------------------

def tab_causes(df):
    st.markdown(
        '<div class="sec">불만 원인 분석</div>'
        '<div class="note" style="margin-bottom:8px;">비추천 리뷰에서 유난히 자주 나오는 표현을 추천 리뷰와 비교해 '
        "5개 테마로 묶었습니다. 배수는 (비추천 리뷰 언급률 ÷ 추천 리뷰 언급률)입니다.</div>",
        unsafe_allow_html=True,
    )
    departments = ["전체"] + sorted(d for d in df["Department Name"].unique() if d != "Unspecified")
    selected = st.selectbox("부서 선택", departments, index=0, key="cause_dept")

    theme = theme_summary()
    kw = driver_keywords()
    sub_theme = theme[theme["부서"] == selected]
    sub_kw = kw[kw["부서"] == selected].sort_values("점수", ascending=False)

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown('<div class="sec">테마별 언급률: 비추천 vs 추천</div>', unsafe_allow_html=True)
        long = sub_theme.melt(
            id_vars=["테마"], value_vars=["비추천 언급률", "추천 언급률"], var_name="구분", value_name="언급률"
        )
        long["언급률(%)"] = long["언급률"] * 100
        chart = alt.Chart(long).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
            y=alt.Y("테마:N", sort=None, title=None, axis=alt.Axis(labelLimit=120)),
            x=alt.X("언급률(%):Q", title="리뷰 언급률 (%)", axis=alt.Axis(titlePadding=8)),
            color=alt.Color(
                "구분:N",
                scale=alt.Scale(domain=["추천 언급률", "비추천 언급률"], range=["#a9bfd4", RED]),
                legend=alt.Legend(orient="top", title=None),
            ),
            yOffset=alt.YOffset("구분:N"),
            tooltip=["테마:N", "구분:N", alt.Tooltip("언급률(%):Q", format=".1f")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")

    with right:
        st.markdown(f'<div class="sec">불만 유발 키워드 Top 10 · {selected}</div>', unsafe_allow_html=True)
        kw_sorted = sub_kw.sort_values("점수", ascending=True)
        chart_kw = alt.Chart(kw_sorted).mark_bar(color=RED, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            y=alt.Y("키워드:N", sort=None, title=None),
            x=alt.X("점수:Q", title="불만 편향 점수", axis=alt.Axis(titlePadding=8)),
            tooltip=[
                alt.Tooltip("키워드:N"),
                alt.Tooltip("불만 언급:Q", format=","),
                alt.Tooltip("추천 언급:Q", format=","),
                alt.Tooltip("점수:Q", format=".2f"),
            ],
        ).properties(height=300)
        st.altair_chart(chart_kw, width="stretch")

    st.markdown("")
    heat = theme[theme["부서"] != "전체"].copy()
    order_theme = list(THEMES.keys())
    chart_heat = alt.Chart(heat).mark_rect(stroke="#ffffff", strokeWidth=1).encode(
        x=alt.X("테마:N", sort=order_theme, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("부서:N", sort=[d for d in DEPT_ORDER if d in heat["부서"].unique()], title=None),
        color=alt.Color(
            "배수:Q", title="배수",
            scale=alt.Scale(domain=[1.0, 2.2], range=["#e8eef5", "#8fb0cf", "#1f3550"]),
        ),
        tooltip=[
            alt.Tooltip("부서:N"), alt.Tooltip("테마:N"),
            alt.Tooltip("배수:Q", format=".2f"),
            alt.Tooltip("비추천 언급률:Q", format=".1%"),
            alt.Tooltip("추천 언급률:Q", format=".1%"),
        ],
    )
    text_heat = alt.Chart(heat).mark_text(fontSize=12, fontWeight=600).encode(
        x=alt.X("테마:N", sort=order_theme),
        y=alt.Y("부서:N", sort=[d for d in DEPT_ORDER if d in heat["부서"].unique()]),
        text=alt.Text("배수:Q", format=".2f"),
        color=alt.condition(alt.datum["배수"] > 1.6, alt.value("#ffffff"), alt.value("#1f2937")),
    )
    st.markdown('<div class="sec">부서별 불만 테마 집중도 (배수)</div>', unsafe_allow_html=True)
    st.altair_chart((chart_heat + text_heat).properties(height=280), width="stretch")

    top_row = sub_theme.sort_values("배수", ascending=False).iloc[0]
    top_kws = ", ".join(sub_kw.head(4)["키워드"].tolist())
    st.markdown(
        f'<div class="insight"><b>{selected} 해석</b> &nbsp;가장 두드러지는 불만 테마는 '
        f"<b>{top_row['테마']}</b>(배수 {top_row['배수']:.2f})입니다. "
        f"주요 불만 키워드는 {top_kws} 등이며, 대응 방향은 \"{THEME_ACTIONS[top_row['테마']]}\"입니다.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="note">전 부서 공통으로 소재·품질(배수 1.54)과 배송·반품(1.90) 테마가 불만 리뷰에서 '
        "두드러집니다. 사이즈·핏은 거의 모든 리뷰가 언급해 배수 차이가 작으므로, 불만 판별은 "
        "소재·품질·디자인 표현과 함께 볼 때 정확해집니다.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 탭 3. 예측 모델
# ---------------------------------------------------------------------------

def tab_model(df, bundle):
    st.markdown(
        '<div class="sec">비추천(반품·불만 위험) 예측 모델</div>'
        '<div class="note" style="margin-bottom:8px;">목표 변수는 비추천 리뷰(Recommended IND = 0)입니다. '
        "데이터에 실제 반품 여부가 없어 '고객이 상품을 추천하지 않은 리뷰'를 반품·불만 위험의 대리 지표로 사용했습니다. "
        f"전체 23,486건을 8:2로 나눠 학습 {bundle['n_train']:,}건 / 평가 {bundle['n_test']:,}건으로 검증했습니다.</div>",
        unsafe_allow_html=True,
    )

    threshold = st.slider("판정 기준값 (위험 확률이 이 값 이상이면 '고위험'으로 분류)", 0.10, 0.90, 0.50, 0.05, key="thr")
    m = binary_metrics(bundle["y_test"], bundle["p_combined"], threshold)

    cols = st.columns(5)
    kpi(cols[0], "ROC-AUC", f"{m['auc']:.3f}", "0.5 기준 · 1에 가까울수록 우수")
    kpi(cols[1], "PR-AUC", f"{m['ap']:.3f}", "불만(17.8%) 탐지 성능")
    kpi(cols[2], "정밀도", f"{m['precision'] * 100:.1f}%", "고위험 판정 중 실제 비추천")
    kpi(cols[3], "재현율", f"{m['recall'] * 100:.1f}%", "실제 비추천 중 탐지 비율")
    kpi(cols[4], "F1 점수", f"{m['f1']:.3f}", f"고위험 판정 {m['flag_rate'] * 100:.1f}%")

    st.markdown("")
    left, right = st.columns([1, 1.15])
    with left:
        st.markdown('<div class="sec">혼동 행렬</div>', unsafe_allow_html=True)
        cm = pd.DataFrame(
            [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
            index=["실제 추천", "실제 비추천"],
            columns=["예측 추천", "예측 비추천"],
        )
        st.dataframe(cm, width="stretch")
        worst = "놓친 비추천(FN)이 적어 실무 부담이 낮습니다" if m["recall"] >= 0.8 else "놓친 비추천(FN)이 늘어 재현율이 낮아집니다"
        st.markdown(
            f'<div class="note">이 기준값에서 전체 {bundle["n_test"]:,}건 중 {m["tp"] + m["fp"]:,}건을 고위험으로 '
            f"걸러냈고, 그중 {m['tp']:,}건이 실제 비추천입니다. {worst}. "
            f"재현율 80%를 맞추려면 약 {m['top20_share'] * 100:.1f}%를 플래그하면 되며, 이때 정밀도는 "
            f"{m['top20_precision'] * 100:.1f}%입니다.</div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="sec">위험도 10분위별 실제 비추천율 (%)</div>', unsafe_allow_html=True)
        lift = decile_lift(bundle)
        overall_rate = bundle["y_test"].mean() * 100
        bin_order = lift["구간"].tolist()
        chart = alt.Chart(lift).mark_bar(cornerRadiusTopRight=4).encode(
            x=alt.X("구간:N", sort=bin_order, title="예측 위험도 구간", axis=alt.Axis(labelAngle=-35, titlePadding=8)),
            y=alt.Y("비추천율:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("비추천율:Q", scale=alt.Scale(range=["#d7e2ec", "#1f3550"]), legend=None),
            tooltip=["구간:N", alt.Tooltip("리뷰수:Q", format=","), alt.Tooltip("비추천율:Q", format=".1%")],
        ).properties(height=250)
        rule = alt.Chart(pd.DataFrame({"y": [bundle["y_test"].mean()]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart(chart + rule, width="stretch")
        st.markdown(
            f'<div class="note">점선은 전체 비추천율 {overall_rate:.1f}%입니다. '
            "위험도 상위 구간일수록 실제 비추천 비율이 가파르게 올라가, CS 인력이 집중할 리뷰를 우선순위대로 고를 수 있습니다.</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec">모델 비교 (기준값 0.5)</div>', unsafe_allow_html=True)
    mt = bundle["metrics"]

    def fmt_ratio(v):
        return "–" if v is None else f"{v * 100:.1f}%"

    def fmt_score(v):
        return "–" if v is None else f"{v:.3f}"

    comp_rows = [
        ("① 별점 2점 이하 규칙", None, None, mt["rule"]["precision"], mt["rule"]["recall"], mt["rule"]["f1"], mt["rule"]["flag_rate"]),
        ("② 리뷰 텍스트만 (TF-IDF + 로지스틱)", mt["text"]["auc"], mt["text"]["ap"], mt["text"]["precision"], mt["text"]["recall"], mt["text"]["f1"], mt["text"]["flag_rate"]),
        ("③ 별점·부서·연령만", mt["meta"]["auc"], mt["meta"]["ap"], mt["meta"]["precision"], mt["meta"]["recall"], mt["meta"]["f1"], mt["meta"]["flag_rate"]),
        ("④ 통합 모델 (텍스트 + 별점·부서·연령)", mt["combined"]["auc"], mt["combined"]["ap"], mt["combined"]["precision"], mt["combined"]["recall"], mt["combined"]["f1"], mt["combined"]["flag_rate"]),
    ]
    comp = pd.DataFrame([
        {
            "모델": name,
            "ROC-AUC": fmt_score(auc),
            "PR-AUC": fmt_score(ap),
            "정밀도": fmt_ratio(prec),
            "재현율": fmt_ratio(rec),
            "F1": fmt_score(f1),
            "플래그 비율": fmt_ratio(flag),
        }
        for name, auc, ap, prec, rec, f1, flag in comp_rows
    ])
    st.dataframe(comp, hide_index=True, width="stretch")

    high = bundle["high"]
    not_rec = df["label"].sum()
    r3 = int(((df["Rating"] == 3) & (df["label"] == 1)).sum())
    r45 = int(((df["Rating"] >= 4) & (df["label"] == 1)).sum())
    st.markdown(
        f'<div class="insight"><b>별점 규칙의 한계</b> &nbsp;별점 2점 이하만 걸러내는 규칙은 정밀도 '
        f"{mt['rule']['precision'] * 100:.1f}%로 높지만, 비추천 리뷰 {not_rec:,}건 중 "
        f"{(r3 + r45):,}건({(r3 + r45) / not_rec * 100:.1f}%)이 별점 3점 이상에서 나와 절반 가까이를 놓칩니다. "
        f"텍스트를 반영한 통합 모델은 별점 3~5점 리뷰 {high['n']:,}건 안에서도 ROC-AUC {high['auc_combined']:.3f}"
        f"(텍스트 단독 {high['auc_text']:.3f})로 비추천을 구분합니다.</div>",
        unsafe_allow_html=True,
    )

    left2, right2 = st.columns(2)
    with left2:
        st.markdown('<div class="sec">위험을 높이는 키워드</div>', unsafe_allow_html=True)
        rt = bundle["risk_terms"].sort_values("계수")
        st.altair_chart(
            alt.Chart(rt).mark_bar(color=RED, cornerRadiusTopRight=4).encode(
                y=alt.Y("키워드:N", sort=None, title=None),
                x=alt.X("계수:Q", title="로지스틱 계수", axis=alt.Axis(titlePadding=8)),
                tooltip=["키워드:N", alt.Tooltip("계수:Q", format=".2f")],
            ).properties(height=340),
            width="stretch",
        )
    with right2:
        st.markdown('<div class="sec">위험을 낮추는 키워드</div>', unsafe_allow_html=True)
        sf = bundle["safe_terms"].sort_values("계수", ascending=False)
        st.altair_chart(
            alt.Chart(sf).mark_bar(color=TEAL, cornerRadiusTopRight=4).encode(
                y=alt.Y("키워드:N", sort=None, title=None),
                x=alt.X("계수:Q", title="로지스틱 계수", axis=alt.Axis(titlePadding=8)),
                tooltip=["키워드:N", alt.Tooltip("계수:Q", format=".2f")],
            ).properties(height=340),
            width="stretch",
        )

    with st.expander("모델 구성과 한계"):
        st.markdown(
            "- 입력 특성: 리뷰 제목·본문 TF-IDF(1~2단어, 최대 40,000개, 불용어 제거) + 별점(1~5) + 부서 + 연령(표준화)\n"
            "- 알고리즘: 로지스틱 회귀 (C=1.0, 클래스 불균형 보정 class_weight='balanced')\n"
            "- 학습·평가 분리: 층화 추출 80:20, random_state=42\n"
            "- 한계: 비추천 리뷰를 반품의 대리 지표로 사용했으므로 실제 반품률과는 차이가 있습니다. "
            "오프라인 매장 리뷰가 섞여 있고 가격·배송 정보는 없습니다. 실제 운영에서는 반품 사유 코드와 연결해 "
            "주기적으로 재학습하는 것이 필요합니다."
        )


# ---------------------------------------------------------------------------
# 탭 4. 실시간 위험 진단
# ---------------------------------------------------------------------------

def tab_live(df, bundle):
    st.markdown(
        '<div class="sec">실시간 위험도 진단</div>'
        '<div class="note" style="margin-bottom:8px;">리뷰 본문·별점·부서·연령을 입력하면 통합 모델이 '
        "비추천(반품·불만) 위험 확률과 주요 원인을 보여줍니다.</div>",
        unsafe_allow_html=True,
    )
    departments = [d for d in bundle["departments"] if d != "Unspecified"]
    left, right = st.columns([1.05, 1])

    with left:
        sample_names = ["직접 입력"] + [s["name"] for s in SAMPLE_REVIEWS]
        choice = st.selectbox("예시 리뷰", sample_names, key="live_sample")
        if choice == "직접 입력":
            default = {"text": "", "rating": 3, "department": "Dresses", "age": 35}
        else:
            default = next(s for s in SAMPLE_REVIEWS if s["name"] == choice)
        sample_idx = sample_names.index(choice)
        text = st.text_area("리뷰 본문", value=default["text"], height=170, key=f"live_text_{sample_idx}")
        c1, c2, c3 = st.columns([1, 1.3, 1])
        rating = c1.selectbox("별점", RATINGS, index=RATINGS.index(default["rating"]), key=f"live_rating_{sample_idx}")
        dept_index = departments.index(default["department"]) if default["department"] in departments else 0
        department = c2.selectbox("부서", departments, index=dept_index, key=f"live_dept_{sample_idx}")
        age = c3.number_input("고객 연령", min_value=18, max_value=99, value=int(default["age"]), key=f"live_age_{sample_idx}")
        run = st.button("위험도 진단", type="primary", width="stretch")
        if run:
            if not text.strip():
                st.warning("리뷰 본문을 입력해 주세요.")
            else:
                st.session_state["live_result"] = score_review(text.strip(), rating, department, int(age), bundle)
                st.session_state["live_input"] = {"text": text.strip(), "rating": rating, "department": department, "age": int(age)}

    with right:
        result = st.session_state.get("live_result")
        if not result:
            st.markdown(
                '<div class="insight" style="margin-top:28px;">왼쪽에서 예시 리뷰를 고르거나 본문을 입력한 뒤 '
                "<b>위험도 진단</b> 버튼을 누르면 결과가 여기에 표시됩니다.</div>",
                unsafe_allow_html=True,
            )
            return
        current = {"text": text.strip(), "rating": rating, "department": department, "age": int(age)}
        if current != st.session_state.get("live_input"):
            st.markdown(
                '<div class="note" style="background:#fff8e6; border:1px solid #f0dca8; border-radius:8px; '
                'padding:9px 12px; margin-bottom:10px;">입력이 바뀌었습니다. <b>위험도 진단</b>을 눌러 다시 계산하세요. '
                "아래 결과는 직전 입력 기준입니다.</div>",
                unsafe_allow_html=True,
            )
        prob = result["prob"]
        pct = prob * 100
        if prob >= 0.70:
            color, grade, desc = RED, "고위험 · 선제 대응 필요", "24시간 안에 CS가 먼저 연락해 교환·반품 안내와 대안을 제시할 대상입니다."
        elif prob >= 0.40:
            color, grade, desc = "#d98c2b", "주의 · 모니터링", "불만 신호가 일부 있습니다. 같은 상품의 후속 리뷰 추이를 함께 확인하세요."
        else:
            color, grade, desc = TEAL, "양호 · 일반 처리", "현재 표현만으로는 반품·불만 위험이 낮습니다."
        st.markdown(
            f'<div class="risk-card" style="background:{color};"><div class="label">비추천(반품·불만) 위험도</div>'
            f'<div class="value">{pct:.1f}%</div><div class="grade">{grade}</div>'
            f'<div class="desc">{desc}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{min(max(pct, 2), 100):.1f}%;"></div></div></div>',
            unsafe_allow_html=True,
        )
        risk_chips = "".join(f'<span class="term">{t} (+{c:.2f})</span>' for t, c in result["risk_terms"]) or '<span class="empty-note">해당 없음</span>'
        safe_chips = "".join(f'<span class="term safe">{t} ({c:.2f})</span>' for t, c in result["safe_terms"]) or '<span class="empty-note">해당 없음</span>'
        st.markdown(
            f'<div class="note" style="margin-bottom:2px;"><b>위험 신호</b> &nbsp;{risk_chips}</div>'
            f'<div class="note" style="margin-top:6px;"><b>완화 신호</b> &nbsp;{safe_chips}</div>',
            unsafe_allow_html=True,
        )

        inp = st.session_state["live_input"]
        struct = result["struct"]
        st.markdown(
            f'<div class="note" style="margin-top:8px;">별점 {inp["rating"]}점 기여도 {struct["별점"]:+.2f} · '
            f'부서({inp["department"]}) {struct["부서"]:+.2f} · 연령({inp["age"]}세) {struct["연령"]:+.2f}</div>',
            unsafe_allow_html=True,
        )

        theme_hits = matched_themes(inp["text"])
        matched = {k: v for k, v in theme_hits.items() if v > 0}
        if prob < 0.40:
            actions = (
                '<div style="margin-top:10px;"><b>불만 유형 해당 없음</b><br>'
                '<span class="note">위험도가 낮아 일반 리뷰로 분류합니다. 별도 대응은 생략합니다.</span></div>'
            )
        elif matched:
            top_theme = max(matched, key=matched.get)
            actions = (
                f'<div style="margin-top:10px;"><b>감지된 불만 유형: {top_theme}</b><br>'
                f'<span class="note">일치 키워드 {matched[top_theme]}개. 권장 대응: {THEME_ACTIONS[top_theme]}</span></div>'
            )
        else:
            actions = '<div style="margin-top:10px;"><b>감지된 불만 유형 없음</b><br><span class="note">특정 테마 키워드가 잡히지 않았습니다. 반품·교환 안내를 먼저 확인합니다.</span></div>'
        st.markdown(actions, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 탭 5. ROI 시뮬레이터
# ---------------------------------------------------------------------------

def simulate(orders, bad_rate, return_conv, cost, reduce_rate, response_rate, block_rate, monthly_cost, initial_cost):
    base_returns = orders * bad_rate * return_conv
    new_bad_rate = bad_rate * (1 - reduce_rate)
    effective_conv = return_conv * (1 - response_rate * block_rate)
    new_returns = orders * new_bad_rate * effective_conv
    base_loss = base_returns * cost
    new_loss = new_returns * cost
    monthly_saving = base_loss - new_loss
    monthly_net = monthly_saving - monthly_cost
    annual_saving = monthly_saving * 12
    annual_net = monthly_net * 12
    roi = monthly_net / monthly_cost * 100 if monthly_cost > 0 else float("nan")
    payback = initial_cost / monthly_net if monthly_net > 0 else float("inf")
    return {
        "base_returns": base_returns, "new_returns": new_returns,
        "base_loss": base_loss, "new_loss": new_loss,
        "monthly_saving": monthly_saving, "monthly_net": monthly_net,
        "annual_saving": annual_saving, "annual_net": annual_net,
        "roi": roi, "payback": payback,
        "return_drop": base_returns - new_returns,
    }


def tab_roi(df):
    default_bad = float(df["label"].mean())
    default_conv = float(df.loc[df["label"] == 1, "mentions_return"].mean())

    st.markdown(
        '<div class="sec">상품 개선·조기 경보 ROI 시뮬레이터</div>'
        '<div class="note" style="margin-bottom:8px;">불만률(17.8%)과 불만 리뷰의 반품 언급률(21.4%)은 데이터에서 가져온 값이고, '
        "반품 처리 손실·운영비·초기 구축비는 가정치입니다. 슬라이더를 바꾸면 손실 절감액과 투자수익률이 바로 다시 계산됩니다.</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1, 1.25])
    with left:
        with st.expander("운영 가정", expanded=True):
            orders = st.slider("월 주문 건수", 1_000, 100_000, 20_000, 1_000, key="roi_orders")
            bad_rate = st.slider("현재 불만(비추천)률 (%)", 3.0, 40.0, round(default_bad * 100, 1), 0.1, key="roi_bad") / 100
            return_conv = st.slider("불만 고객의 반품 전환율 (%)", 5.0, 50.0, round(default_conv * 100, 1), 0.1, key="roi_conv") / 100
            cost = st.slider("반품 1건당 처리 손실 (원)", 5_000, 50_000, 18_000, 1_000, key="roi_cost")
        with st.expander("개선 효과와 비용", expanded=True):
            reduce_rate = st.slider("상품 개선에 따른 불만률 감소 (%)", 0, 50, 20, 1, key="roi_reduce") / 100
            response_rate = st.slider("고위험 리뷰 조기 대응률 (%)", 0, 100, 60, 5, key="roi_resp") / 100
            block_rate = st.slider("대응 시 반품 전환 차단율 (%)", 0, 100, 30, 5, key="roi_block") / 100
            monthly_cost = st.slider("월 운영 비용 (원)", 0, 10_000_000, 1_500_000, 100_000, key="roi_mcost")
            initial_cost = st.slider("초기 구축 비용 (원)", 0, 20_000_000, 3_000_000, 500_000, key="roi_icost")

    res = simulate(orders, bad_rate, return_conv, cost, reduce_rate, response_rate, block_rate, monthly_cost, initial_cost)

    with right:
        cols = st.columns(3)
        kpi(cols[0], "월 절감액", won_short(res["monthly_saving"]), f"반품 {res['return_drop']:,.0f}건 감소")
        kpi(cols[1], "연간 절감액", won_short(res["annual_saving"]), "월 절감액 × 12")
        kpi(cols[2], "월 순이익", won_short(res["monthly_net"]), "절감액 − 월 운영비")

        cols2 = st.columns(3)
        roi_text = f"{res['roi']:,.0f}%" if not np.isnan(res["roi"]) else "–"
        payback_text = f"{res['payback']:.1f}개월" if np.isfinite(res["payback"]) else "회수 불가"
        kpi(cols2[0], "투자수익률 (ROI)", roi_text, "월 순이익 ÷ 월 운영비")
        kpi(cols2[1], "투자 회수 기간", payback_text, "초기 구축비 ÷ 월 순이익")
        kpi(cols2[2], "개선 후 월 손실", won_short(res["new_loss"]), f"현재 {won_short(res['base_loss'])}")

        compare = pd.DataFrame([
            {"구분": "현재 월 손실", "항목": "반품 처리 손실", "금액": res["base_loss"]},
            {"구분": "개선 후", "항목": "남은 반품 손실", "금액": res["new_loss"]},
            {"구분": "개선 후", "항목": "월 운영 비용", "금액": monthly_cost},
        ])
        chart = alt.Chart(compare).mark_bar(cornerRadiusTopRight=4).encode(
            x=alt.X("구분:N", sort=["현재 월 손실", "개선 후"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("금액:Q", title=None, axis=alt.Axis(format="~s")),
            color=alt.Color(
                "항목:N",
                scale=alt.Scale(
                    domain=["반품 처리 손실", "남은 반품 손실", "월 운영 비용"],
                    range=["#c8474f", "#e3a6a9", "#8fa3b8"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["구분:N", "항목:N", alt.Tooltip("금액:Q", format=",.0f")],
        ).properties(height=280)
        st.altair_chart(chart, width="stretch")

    st.markdown('<div class="sec">시나리오 비교</div>', unsafe_allow_html=True)
    scenarios = [
        ("보수적 (감소 10% · 대응 30% · 차단 15%)", 0.10, 0.30, 0.15),
        ("기본 (감소 20% · 대응 60% · 차단 30%)", 0.20, 0.60, 0.30),
        ("적극 (감소 35% · 대응 80% · 차단 45%)", 0.35, 0.80, 0.45),
    ]
    rows = []
    for name, r1, r2, r3 in scenarios:
        s = simulate(orders, bad_rate, return_conv, cost, r1, r2, r3, monthly_cost, initial_cost)
        rows.append({
            "시나리오": name,
            "월 절감액 (원)": s["monthly_saving"],
            "연간 순이익 (원)": s["annual_net"],
            "ROI (%)": s["roi"],
            "회수 기간 (개월)": s["payback"] if np.isfinite(s["payback"]) else np.nan,
        })
    scen = pd.DataFrame(rows)
    st.dataframe(
        scen, hide_index=True,
        column_config={
            "월 절감액 (원)": st.column_config.NumberColumn(format="%,.0f"),
            "연간 순이익 (원)": st.column_config.NumberColumn(format="%,.0f"),
            "ROI (%)": st.column_config.NumberColumn(format="%.0f"),
            "회수 기간 (개월)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.markdown(
        '<div class="note">계산식: 월 손실 = 월 주문 × 불만률 × 반품 전환율 × 건당 처리 손실. '
        "개선 후에는 불만률이 (1 − 상품 개선 감소율)만큼 줄고, 조기 경보가 대응한 비율만큼 반품 전환율이 "
        "(1 − 대응률 × 차단율)로 낮아진다고 가정했습니다. 월 운영 비용에는 모니터링·CS 선제 대응 인건비를 포함합니다.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="리뷰 조기경보 대시보드", layout="wide", initial_sidebar_state="collapsed")
    if not st.session_state.get("authed"):
        login_gate()
        return

    st.markdown(CSS, unsafe_allow_html=True)
    df = load_data()
    bundle = train_bundle()

    head_left, head_right = st.columns([8, 1])
    with head_left:
        st.markdown(
            '<div class="hero"><div class="tag">AI BUSINESS CHALLENGE 2027 · E-COMMERCE REVIEW EARLY WARNING</div>'
            "<h1>이커머스 리뷰 기반 반품·불만 조기 경보 대시보드</h1>"
            "<p>공개 리뷰 23,486건으로 불만 위험을 예측하고, 원인 분석부터 개선 ROI까지 한 화면에서 확인합니다.</p></div>",
            unsafe_allow_html=True,
        )
    with head_right:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("로그아웃", width="stretch"):
            st.session_state["authed"] = False
            st.session_state.pop("live_result", None)
            st.rerun()

    tabs = st.tabs(["대시보드", "불만 원인 분석", "예측 모델", "실시간 진단", "ROI 시뮬레이터"])
    with tabs[0]:
        tab_overview(df)
    with tabs[1]:
        tab_causes(df)
    with tabs[2]:
        tab_model(df, bundle)
    with tabs[3]:
        tab_live(df, bundle)
    with tabs[4]:
        tab_roi(df)

    st.markdown("<hr style='margin:26px 0 10px; border:none; border-top:1px solid #e2e8ef;'>", unsafe_allow_html=True)
    st.markdown(
        '<div class="note">AI Business (2026-2) Term Project · 경영학과 최승연 (202143316) · '
        "데이터: Kaggle Women's E-Commerce Clothing Reviews (23,486건)</div>",
        unsafe_allow_html=True,
    )


main()
