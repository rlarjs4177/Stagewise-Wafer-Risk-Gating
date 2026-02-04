# 데이터 분할
import pandas as pd

# =========================
# 설정
# =========================
input_csv = r"stage2a/stage2a_data.csv"          # 원본 CSV
train_val_csv = r"stage2a/_stage2a_train.csv" # train + val 용
test_csv = r"stage2a/_stage2a_test.csv"           # test 용

TEST_SIZE = 200
RANDOM_SEED = 42

# =========================
# CSV 로드
# =========================
df = pd.read_csv(input_csv)

print(f"전체 데이터 수: {len(df)}")

# =========================
# Test 샘플 랜덤 추출
# =========================
df_test = df.sample(n=TEST_SIZE, random_state=RANDOM_SEED)

# =========================
# Train + Val (Test 제거)
# =========================
df_train_val = df.drop(df_test.index)

print(f"Train+Val 데이터 수: {len(df_train_val)}")
print(f"Test 데이터 수: {len(df_test)}")

# =========================
# CSV 저장
# =========================
df_train_val.to_csv(train_val_csv, index=False)
df_test.to_csv(test_csv, index=False)

print("CSV 분리 완료!")


import pandas as pd

# 데이터셋 로드
train = pd.read_csv(r'stage2a/_stage2a_train.csv')
test = pd.read_csv(r'stage2a/_stage2a_test.csv')

# 원본 저장
test_raw = test.copy()


# 타겟 변수 저장
# train용 타겟
train_target = train.pop('yield')

# test 정답 (비교용으로 따로 보관)
test_target = test.pop('yield')

# 레이블 인코딩
from sklearn.preprocessing import LabelEncoder
cols = train.columns[train.dtypes == object]

for col in cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col])
    test[col] = le.transform(test[col])

# Train, Validation 분리
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(train, train_target, test_size = 0.2, random_state = 0)


# XGBoost
import xgboost as xgb
model = xgb.XGBRegressor(random_state = 0)
model.fit(X_train, y_train)

# Validation 성능 확인
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
val_pred = model.predict(X_val)

mae = mean_absolute_error(y_val, val_pred)
rmse = np.sqrt(mean_squared_error(y_val, val_pred))

print(f"Validation MAE  : {mae:.4f}")
print(f"Validation RMSE : {rmse:.4f}")

# 테스트 예측
y_pred = model.predict(test)

# 제출
test_result = test_raw.copy()

# 정답 & 예측값 다시 추가
test_result['yield_true'] = test_target.values
test_result['yield_pred'] = y_pred
test_result.to_csv(
    r'stage2a/_stage2a_pred.csv',
    index=False
)

import pandas as pd
import numpy as np

# 1) pred.csv 로드
df = pd.read_csv(r"stage2a/_stage2a_pred.csv")

# 2) (연속형 risk score용) 기준 tau
tau = 0.75

# 3) yield_pred로 riskscore 생성 (0~1)
df["riskscore"] = (tau - df["yield_pred"]) / tau
df["riskscore"] = df["riskscore"].clip(0, 1)

# =========================
# 이진 리스크 정의 (하위 20%)
# =========================
q_risk = 0.20
risk_threshold = df["yield_pred"].quantile(q_risk)

df["riskscore_binary"] = (df["yield_pred"] <= risk_threshold).astype(int)

# =========================
# SCRAP 정의 (하위 4%)
# =========================
q_scrap = 0.04
scrap_threshold = df["yield_pred"].quantile(q_scrap)

df["scrap"] = (df["yield_pred"] <= scrap_threshold).astype(int)

# =========================
# 4) 저장
# =========================
out_path = r"stage2a/_stage2a_risk_scores_sample.csv"
df.to_csv(out_path, index=False)

# =========================
# 5) 확인 출력
# =========================
print("저장 완료:", out_path)

print("\n[yield_pred 기준 임계값]")
print(f"하위 {int(q_risk*100)}% (risk) threshold =", risk_threshold)
print(f"하위 {int(q_scrap*100)}% (scrap) threshold =", scrap_threshold)

print("\n[riskscore 요약]")
print(df["riskscore"].describe())

print("\n[riskscore_binary 분포]")
print(df["riskscore_binary"].value_counts())
print("risk=1(위험) 비율:", df["riskscore_binary"].mean())

print("\n[scrap 분포]")
print(df["scrap"].value_counts())
print("scrap=1(폐기) 비율:", df["scrap"].mean())


# 중요 변수 분석 (SHAP)
# =========================
# (2) 중요 변수 분석 (SHAP)
# =========================
import shap
import json
import numpy as np
import pandas as pd

# XGBRegressor(wrapper) → Booster로 변환해서 SHAP 적용
booster = model.get_booster()
explainer = shap.TreeExplainer(booster)

# Validation set 기준 SHAP 계산
# (X_val은 pandas DataFrame이면 그대로 넣어도 OK)
shap_values = explainer.shap_values(X_val)

# 변수별 평균 절대 SHAP 값
mean_abs_shap = np.abs(shap_values).mean(axis=0)

feature_importance = (
    pd.DataFrame({
        "feature": X_val.columns,
        "mean_abs_shap": mean_abs_shap
    })
    .sort_values("mean_abs_shap", ascending=False)
)

# Top 20 변수
top_features = feature_importance.head(20)

# JSON 저장
top_features_path = r"stage2a/_stage2a_top_features.json"
with open(top_features_path, "w", encoding="utf-8") as f:
    json.dump(top_features.to_dict(orient="records"), f, indent=2)

print("top_features.json 저장 완료")
print(top_features)


# =========================
# error_slices.csv 생성 (test/risk_scores_sample.csv 기준)
# =========================
import pandas as pd
import numpy as np

# 1) risk_scores_sample.csv 로드
df = pd.read_csv(r"stage2a/_stage2a_risk_scores_sample.csv")

# 2) true_risk 정의 (실제 저수율: yield_true 하위 20%)
q_true = 0.2
true_threshold = df["yield_true"].quantile(q_true)

df["true_risk"] = (df["yield_true"] <= true_threshold).astype(int)

# 3) pred_risk 정의 (이미 만든 riskscore_binary 사용)
df["pred_risk"] = df["riskscore_binary"].astype(int)

# 4) confusion components (TP/FP/FN/TN)
df["TP"] = ((df["pred_risk"] == 1) & (df["true_risk"] == 1)).astype(int)
df["FP"] = ((df["pred_risk"] == 1) & (df["true_risk"] == 0)).astype(int)
df["FN"] = ((df["pred_risk"] == 0) & (df["true_risk"] == 1)).astype(int)
df["TN"] = ((df["pred_risk"] == 0) & (df["true_risk"] == 0)).astype(int)

# 5) slice별 집계 함수
def make_error_slice(df, col):
    g = df.groupby(col).agg(
        count=("true_risk", "size"),
        tp=("TP", "sum"),
        fp=("FP", "sum"),
        fn=("FN", "sum"),
        tn=("TN", "sum"),
        avg_risk_score=("riskscore", "mean"),
        pred_risk_rate=("pred_risk", "mean"),
        true_risk_rate=("true_risk", "mean"),
    ).reset_index()

    # FP_rate = FP / (FP+TN)  (정상 중 잘못 위험으로 찍은 비율)
    g["FP_rate"] = g["fp"] / (g["fp"] + g["tn"] + 1e-9)

    # FN_rate = FN / (FN+TP)  (실제 위험 중 놓친 비율)
    g["FN_rate"] = g["fn"] / (g["fn"] + g["tp"] + 1e-9)

    g.insert(0, "slice_type", col)
    g = g.rename(columns={col: "slice_value"})
    return g[
        ["slice_type", "slice_value", "count",
         "true_risk_rate", "pred_risk_rate",
         "FP_rate", "FN_rate",
         "avg_risk_score",
         "tp", "fp", "fn", "tn"]
    ]

# 6) 분석할 slice 컬럼들
slice_cols = [
    "product_type",
    "technology_node",
    "etch_tool",
    "litho_tool",
    "deposition_tool",
    "implant_tool"
]

# 7) 전체 slice 결과 합치기
tables = []
for c in slice_cols:
    if c in df.columns:
        tables.append(make_error_slice(df, c))

error_slices = pd.concat(tables, ignore_index=True)

# 8) 보기 좋게 정렬: FN_rate 높은 순(놓치는 구간 우선), 그 다음 FP_rate
error_slices = error_slices.sort_values(["FN_rate", "FP_rate", "count"], ascending=[False, False, False])

# 9) 저장
out_path = r"stage2a/_stage2a_error_slices.csv"
error_slices.to_csv(out_path, index=False)

print("error_slices.csv 저장 완료:", out_path)
print("\n[true_risk 기준 threshold]")
print("yield_true 하위 20% threshold =", true_threshold)
print("\n[상위 error slices 15개]")
print(error_slices.head(15))

# =========================
# 개별 위험 샘플 원인 분석 (numeric-only 출력)
# DMatrix는 전체 feature로 만들고,
# 결과(contrib)에서 수치형만 뽑는다
# =========================
import xgboost as xgb
import pandas as pd
import numpy as np

# 1) risk_scores_sample.csv 로드 (원본/설명용)
df_rs = pd.read_csv(r"stage2a/_stage2a_risk_scores_sample.csv")

# 2) 고위험 샘플 index 추출
risk_idx = df_rs[df_rs["riskscore_binary"] == 1].index
print(f"고위험 샘플 수: {len(risk_idx)}")

# 3) 전체 feature 목록 (학습과 동일해야 함)
all_feature_cols = X_train.columns.tolist()

# 범주형 컬럼 목록
categorical_cols = [
    "lot_id", "wafer_id", "product_type", "technology_node",
    "etch_tool", "litho_tool", "deposition_tool", "implant_tool"
]

# 수치형 feature 목록
numeric_cols = [c for c in all_feature_cols if c not in categorical_cols]
print(f"전체 feature 수: {len(all_feature_cols)} | 수치형 feature 수: {len(numeric_cols)}")

# 4) DMatrix 입력
X_risk_all = test.loc[risk_idx, all_feature_cols].copy().astype(float)

# 5) 기여도 계산 (전체 feature + bias)
contribs = model.get_booster().predict(
    xgb.DMatrix(X_risk_all, feature_names=all_feature_cols),
    pred_contribs=True
)

contrib_df = pd.DataFrame(contribs, columns=all_feature_cols + ["bias"])

# 6) 메타 정보
risk_meta = df_rs.loc[risk_idx, ["lot_id", "wafer_id", "yield_pred", "riskscore"]].reset_index(drop=True)

# 7) 샘플별 주요 원인 Top-K 추출
TOP_K = 5
records = []

for i in range(len(risk_meta)):
    row_contrib = contrib_df.iloc[i].drop("bias")

    
    row_num = row_contrib[numeric_cols]

    # 음의 기여(수율을 낮추는 방향)만
    neg = row_num[row_num < 0].abs().sort_values(ascending=False)

    if len(neg) < TOP_K:
        selected = row_num.abs().sort_values(ascending=False).head(TOP_K)
        mode = "abs_fallback"
    else:
        selected = neg.head(TOP_K)
        mode = "negative_only"

    for feat, impact in selected.items():
        records.append({
            "row_id": i,
            "lot_id": risk_meta.loc[i, "lot_id"],
            "wafer_id": risk_meta.loc[i, "wafer_id"],
            "feature": feat,
            "impact_strength": float(impact),
            "feature_value": float(X_risk_all.iloc[i][feat]),
            "yield_pred": float(risk_meta.loc[i, "yield_pred"]),
            "riskscore": float(risk_meta.loc[i, "riskscore"]),
            "mode": mode,
            "direction": "negative" if row_num[feat] < 0 else "positive"
        })

risk_reasons_num = pd.DataFrame(records)

out_path = r"stage2a/_stage2a_risk_instance_reasons_numeric.csv"
risk_reasons_num.to_csv(out_path, index=False, encoding="utf-8-sig")

print("risk_instance_reasons_numeric.csv 저장 완료:", out_path)
print(risk_reasons_num.head(15))

# =========================
# risk_instance_reasons_numeric.csv에
# (product_type, technology_node) 그룹별 mean/std를 만든 뒤
# 고위험 샘플을 자기 그룹 기준으로 high/low + diff + pct_diff + z_score 추가
# =========================
import pandas as pd
import numpy as np

# 0) 파일 경로
BASE_PATH    = r"stage2a/stage2a_data.csv"   # 전체 원본 (기준분포)
RISK_META    = r"stage2a/_stage2a_risk_scores_sample.csv"                     # test 기반(그룹 라벨 붙이기 용도)
REASONS_PATH = r"stage2a/_stage2a_risk_instance_reasons_numeric.csv"          # 고위험 원인표(수치형 top-k)

# 1) 로드
base_df  = pd.read_csv(BASE_PATH)
risk_df  = pd.read_csv(RISK_META)
reasons  = pd.read_csv(REASONS_PATH)

# 2) reasons에 (product_type, technology_node) 붙이기
#    - 여기서는 "라벨"만 가져오는 용도 (평균 계산에 risk_df 사용 X)
reasons = reasons.merge(
    risk_df[["lot_id", "wafer_id", "product_type", "technology_node"]],
    on=["lot_id", "wafer_id"],
    how="left"
)

# 3) 전체 원본 데이터에서 그룹별 mean/std 계산
group_keys = ["product_type", "technology_node"]

# 전체 원본에서 수치형 컬럼만 선택
num_cols = base_df.select_dtypes(include=[np.number]).columns.tolist()

num_cols = [c for c in num_cols if c != "yield"]

gmean = base_df.groupby(group_keys)[num_cols].mean()
gstd  = base_df.groupby(group_keys)[num_cols].std(ddof=1)

# (옵션) 그룹 샘플 수: std NaN fallback 판단에 사용 가능
gcount = base_df.groupby(group_keys).size()

# 4) 각 원인 행에 대해 자기 그룹의 mean/std lookup
def lookup_stat(row, stat_table):
    feat = row["feature"]
    key = (row["product_type"], row["technology_node"])
    if pd.isna(row["product_type"]) or pd.isna(row["technology_node"]):
        return np.nan
    if key not in stat_table.index:
        return np.nan
    if feat not in stat_table.columns:
        return np.nan
    return float(stat_table.loc[key, feat])

reasons["normal_mean"] = reasons.apply(lambda r: lookup_stat(r, gmean), axis=1)
reasons["normal_std"]  = reasons.apply(lambda r: lookup_stat(r, gstd), axis=1)

# 5) diff / pct_diff / z_score 계산
reasons["diff"] = reasons["feature_value"] - reasons["normal_mean"]
reasons["pct_diff"] = reasons["diff"] / (reasons["normal_mean"].abs() + 1e-9) * 100
reasons["z_score"] = reasons["diff"] / (reasons["normal_std"] + 1e-9)

# 6) high/low 판정
def judge(d):
    if pd.isna(d):
        return "unknown"
    if d > 0:
        return "high"
    elif d < 0:
        return "low"
    else:
        return "equal"

reasons["relative_direction"] = reasons["diff"].apply(judge)

# 7) 정렬 후 저장(덮어쓰기)
reasons = reasons.sort_values(["row_id", "impact_strength"], ascending=[True, False]).reset_index(drop=True)
reasons.to_csv(REASONS_PATH, index=False, encoding="utf-8-sig")


print(reasons.head(15))


import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

# =========================
# 1) 전체 데이터 로드
# =========================
df = pd.read_csv(r"stage2a/stage2a_data.csv")

print(f"전체 샘플 수: {len(df)}")

# =========================
# 2) 실제 수율 기준 위험 정의 (하위 20%)
# =========================
q = 0.2
yield_threshold = df["yield"].quantile(q)

df["true_risk"] = (df["yield"] <= yield_threshold).astype(int)

print(f"\n[실제 수율 기준 위험 임계값]")
print(f"yield 하위 {int(q*100)}% threshold = {yield_threshold:.4f}")
print("\n[true_risk 분포]")
print(df["true_risk"].value_counts())

# =========================
# 3) lot_id × true_risk 분할표 생성
# =========================
contingency = pd.crosstab(df["lot_id"], df["true_risk"])

print("\n[Contingency Table: lot_id × true_risk]")
print(contingency.head(10))
print(f"\n총 lot 개수: {contingency.shape[0]}")

# =========================
# 4) 카이제곱 독립성 검정
# =========================
chi2, p_value, dof, expected = chi2_contingency(contingency)

print("\n[Chi-square Test Result]")
print(f"chi2 statistic = {chi2:.4f}")
print(f"degrees of freedom = {dof}")
print(f"p-value = {p_value:.6f}")

# =========================
# 5) 카이제곱 가정 확인 (기대빈도 < 5 비율)
# =========================
expected_df = pd.DataFrame(
    expected,
    index=contingency.index,
    columns=contingency.columns
)

low_expected_ratio = (expected_df < 5).sum().sum() / expected_df.size

print("\n[Chi-square Assumption Check]")
print(f"Expected count < 5 비율: {low_expected_ratio*100:.2f}%")

# =========================
# 6) 간단 해석 가이드 출력
# =========================
print("\n[Interpretation Guide]")
if p_value < 0.05:
    print("✔ p-value < 0.05 → lot_id와 위험 발생은 통계적으로 유의한 관련이 있음")
else:
    print("✘ p-value ≥ 0.05 → lot_id와 위험 발생 간 유의한 관련 없음")

if low_expected_ratio > 0.2:
    print("⚠️ 주의: 기대빈도 <5 셀이 많아 카이제곱 결과 해석에 주의 필요")
else:
    print("✔ 카이제곱 검정 가정 충족")



import pandas as pd
import numpy as np
from scipy.stats import binomtest

# =========================
# 1. 데이터 로드 (전체 데이터 기준)
# =========================
df = pd.read_csv(r"stage2a/stage2a_data.csv")

print(f"전체 데이터 수: {len(df)}")
print(f"lot 개수: {df['lot_id'].nunique()}")

# =========================
# 2. 수치형 컬럼 자동 추출
# =========================
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# yield는 비교 대상이 아니므로 제거
numeric_cols = [c for c in numeric_cols if c != "yield"]

print(f"수치형 feature 수: {len(numeric_cols)}")

# =========================
# 3. (product_type, technology_node) 기준 그룹 평균 계산
# =========================
group_mean = (
    df
    .groupby(["product_type", "technology_node"])[numeric_cols]
    .mean()
    .reset_index()
)

# =========================
# 4. 그룹 평균 merge
# =========================
df_cmp = df.merge(
    group_mean,
    on=["product_type", "technology_node"],
    suffixes=("", "_group_mean")
)

# =========================
# 5. lot 내부에서 high / low 편향 검정
# =========================
results = []

for lot_id, g_lot in df_cmp.groupby("lot_id"):
    n_lot = len(g_lot)

    # lot 안에 wafer가 너무 적으면 제외
    if n_lot < 10:
        continue

    for feat in numeric_cols:
        diff = g_lot[feat] - g_lot[f"{feat}_group_mean"]

        # 0은 방향성이 없으므로 제거
        diff = diff[diff != 0]

        if len(diff) < 10:
            continue

        high = (diff > 0).sum()
        low  = (diff < 0).sum()
        total = high + low

        # 이항 검정 (귀무가설: high/low = 0.5)
        test = binomtest(high, total, p=0.5)

        results.append({
            "lot_id": lot_id,
            "feature": feat,
            "n": total,
            "high": high,
            "low": low,
            "high_ratio": high / total,
            "p_value": test.pvalue
        })

# =========================
# 6. 결과 DataFrame 생성
# =========================
binom_results = pd.DataFrame(results)

print(f"\n검정 결과 행 수: {len(binom_results)}")

# =========================
# 7. lot_id 기준 정렬 (lot 내부에서는 p-value 순)
# =========================
# LOT_0001, LOT_0002 … 순서를 정확히 보장
binom_results["lot_num"] = (
    binom_results["lot_id"]
    .str.replace("LOT_", "", regex=False)
    .astype(int)
)

binom_results = (
    binom_results
    .sort_values(["lot_num", "p_value"])
    .drop(columns="lot_num")
    .reset_index(drop=True)
)

# =========================
# 8. 결과 확인
# =========================
print("\n[lot별 통계적으로 치우친 feature 상위 결과]")
print(binom_results.head(10))

# =========================
# 9. (선택) lot별로 유의한 feature만 보고 싶을 때
# =========================
significant = binom_results[binom_results["p_value"] < 0.05]

print("\n[p < 0.05 (통계적으로 유의한 lot-특성 조합)]")
print(significant.head(10))


# =========================
# 10. feature-level (메타) 검정:
#     "이 feature가 여러 lot에서 반복적으로 유의한가?"
#     - 각 lot에서 p<0.05이면 success(1)
#     - H0: success 확률 = 0.05 (우연 수준)
#     - H1: success 확률 > 0.05
# =========================
from scipy.stats import binomtest

ALPHA = 0.05  # lot-level 유의 기준

# lot별로 실제로 검정이 수행된 lot 수(대부분 50일 것)
# feature별로 '검정된 lot 수'가 다를 수도 있으니(결측/0 diff 제외) 그대로 사용
rows = []

for feat, g in binom_results.groupby("feature"):
    lot_total = g["lot_id"].nunique()  # 이 feature에 대해 검정이 수행된 lot 수
    sig_count = (g["p_value"] < ALPHA).sum()
    nonsig_count = lot_total - sig_count

    # feature-level binomial test (단측: sig가 우연(0.05)보다 "많은가?")
    # 주의: 여기서 n은 lot_total, k는 sig_count
    meta = binomtest(sig_count, lot_total, p=ALPHA, alternative="greater")

    rows.append({
        "feature": feat,
        "meta_p_value": meta.pvalue,
        "lot_total": lot_total,
        "sig_lot": sig_count,
        "nonsig_lot": nonsig_count,
        "sig_ratio": sig_count / lot_total
    })

feature_summary = pd.DataFrame(rows)

# 보기 좋게: p-value 작은 순(=lot 관련성이 강한 변수)으로 정렬
feature_summary = feature_summary.sort_values(["meta_p_value", "sig_ratio"], ascending=[True, False]).reset_index(drop=True)

print("\n[Feature-level summary: 여러 lot에서 반복적으로 유의한가?]")
print("feature\tmeta_p_value\tLOT_total\tsig_lot\tnonsig_lot\tsig_ratio")

for _, r in feature_summary.iterrows():
    print(f"{r['feature']}\t{r['meta_p_value']:.6f}\t{int(r['lot_total'])}\t{int(r['sig_lot'])}\t{int(r['nonsig_lot'])}\t{r['sig_ratio']:.2f}")

# (선택) meta_p_value < 0.05 인 변수만 따로 보고 싶으면
sig_features = feature_summary[feature_summary["meta_p_value"] < 0.05]
print("\n[meta_p_value < 0.05: lot-level로 반복 유의한 변수들]")
print(sig_features[["feature", "meta_p_value", "lot_total", "sig_lot", "nonsig_lot", "sig_ratio"]].to_string(index=False))