"""ML06 - Tuan 3 - phan Nhat (N2-N9): thu vien dung chung cho 03_models.ipynb.

Gom: (1) dung lai bo dac trung A/B/C tu CSV goc khi khong co Parquet H8,
(2) lich su KSI theo o luoi 0,1 do (chi fit tren du lieu "qua khu"),
(3) luat A/B/B', (4) chi so PR-AUC / Recall@20% / ROC-AUC + bootstrap,
(5) pipeline tien xu ly + mo hinh, (6) CV theo nam, (7) ham du doan 1 dong.

Quy tac chong ro ri: moi phep fit (dien thieu, ma hoa, chuan hoa, ty le KSI
lich su, nguong) chi dung Train (2021-2023). Validation 2024 chi de bao cao.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
GRID_DEG = 0.1
ALPHA = 20.0
TRAIN_YEARS = (2021, 2022, 2023)
VAL_YEAR = 2024

# ----------------------------------------------------------------------------
# 1. Dac trung A/B/C (dung lai H8 khi khong co Parquet)
# ----------------------------------------------------------------------------
# Nhom ma xe (STATS20). 22 va 33 KHONG tinh la xe may; 97 la xe may khong ro cc.
MOTORCYCLE = {2, 3, 4, 5, 23, 97}
CYCLE = {1}
GOODS = {19, 20, 21, 98}
UNKNOWN_VEH = {-1, 99}

CAT_A = ["road_type", "junction_detail", "junction_control", "light_conditions",
         "weather_conditions", "road_surface_conditions", "urban_or_rural_area", "season"]
NUM_A = ["speed_limit", "number_of_vehicles", "sin_hour", "cos_hour"]
BIN_A = ["is_night_weekend"]
BIN_B = ["has_motorcycle", "has_cycle", "has_goods", "has_unknown_vehicle_type"]
NUM_B = ["min_driver_age", "max_driver_age", "n_vehicle_types"]
NUM_C = ["spatial_history_count"]
RATE_C = ["spatial_ksi_rate"]
BIN_C = ["spatial_grid_missing"]
META = ["collision_index", "collision_year", "is_ksi", "collision_injury_based", "hour", "split"]
META_C_EXTRA = ["spatial_grid_id", "latitude", "longitude"]
SPATIAL_COLS = NUM_C + RATE_C + BIN_C

FEATURE_SETS = {
    "A": dict(categorical=CAT_A, numerical=NUM_A, binary=BIN_A, rate=[]),
    "B": dict(categorical=CAT_A, numerical=NUM_A + NUM_B, binary=BIN_A + BIN_B, rate=[]),
    "C": dict(categorical=CAT_A, numerical=NUM_A + NUM_B + NUM_C, binary=BIN_A + BIN_B + BIN_C, rate=RATE_C),
}


_COLS_OVERRIDE: dict = {}
_FS_DEFAULT = None


def use_manifest(cfg: dict) -> None:
    """Dung DUNG danh sach cot va nhom cot (danh muc/nhi phan/so) trong manifest H8 cua Hieu,
    thay cho danh sach mac dinh cua thu vien. Kiem tra nghiem nhung khong ep thu tu cot."""
    global _FS_DEFAULT
    if _FS_DEFAULT is None:
        import copy
        _FS_DEFAULT = copy.deepcopy(FEATURE_SETS)
    for tag in "ABC":
        spec = cfg["feature_sets"][tag]
        cols = list(spec["feature_columns"])
        assert len(cols) == len(set(cols)) == spec["number_of_features"], f"bo {tag}: so cot/trung ten"
        d = _FS_DEFAULT[tag]
        cat = list(spec.get("categorical_features", d["categorical"]))
        binary = list(spec.get("binary_features", d["binary"]))
        num = list(spec.get("numerical_features", d["numerical"] + d["rate"]))
        rate = [c for c in num if c == "spatial_ksi_rate"]
        num = [c for c in num if c != "spatial_ksi_rate"]
        groups = cat + binary + num + rate
        assert len(groups) == len(set(groups)), f"bo {tag}: mot cot nam trong 2 nhom: {sorted({c for c in groups if groups.count(c) > 1})}"
        assert set(groups) == set(cols), (f"bo {tag}: nhom cot != feature_columns | thieu nhom: {sorted(set(cols)-set(groups))}"
                                          f" | thua nhom: {sorted(set(groups)-set(cols))}")
        _COLS_OVERRIDE[tag] = cols
        FEATURE_SETS[tag] = dict(categorical=cat, numerical=num, binary=binary, rate=rate)


def feature_columns(tag: str) -> list[str]:
    """Danh sach X (truoc ma hoa): theo manifest neu da goi use_manifest, neu khong thi mac dinh."""
    if tag in _COLS_OVERRIDE:
        return list(_COLS_OVERRIDE[tag])
    a = CAT_A + NUM_A + BIN_A
    if tag == "A":
        return a
    b = a + BIN_B[:3] + NUM_B[:2] + [NUM_B[2]] + [BIN_B[3]]
    if tag == "B":
        return b
    return b + SPATIAL_COLS


def load_raw(raw_dir, years=range(2021, 2025), prefix="dft-road-casualty-statistics-"):
    """Doc Collision va Vehicle cac nam duoc phep (mac dinh 2021-2024; KHONG co 2025)."""
    raw_dir = Path(raw_dir)
    assert 2025 not in list(years), "Test 2025 khong duoc nap trong Tuan 3"

    def rd(kind, y):
        p = raw_dir / f"{prefix}{kind}-{y}.csv"
        if not p.exists():
            p = raw_dir / f"{kind}-{y}.csv"
        return pd.read_csv(p, low_memory=False)

    col = pd.concat([rd("collision", y) for y in years], ignore_index=True)
    veh = pd.concat([rd("vehicle", y) for y in years], ignore_index=True)
    return col, veh


def aggregate_vehicle(veh: pd.DataFrame) -> pd.DataFrame:
    """Gom Vehicle theo collision_index (1 dong / vu)."""
    v = veh[["collision_index", "vehicle_reference", "vehicle_type", "age_of_driver"]].copy()
    assert not v.duplicated(["collision_index", "vehicle_reference"]).any()
    v["age"] = v["age_of_driver"].where(v["age_of_driver"] > 0)   # chi bo tuoi khong duong
    v["valid_type"] = v["vehicle_type"].where(~v["vehicle_type"].isin(UNKNOWN_VEH))
    v["moto"] = v["vehicle_type"].isin(MOTORCYCLE).astype("int8")
    v["cyc"] = v["vehicle_type"].isin(CYCLE).astype("int8")
    v["gd"] = v["vehicle_type"].isin(GOODS).astype("int8")
    v["unk"] = v["vehicle_type"].isin(UNKNOWN_VEH).astype("int8")
    out = v.groupby("collision_index").agg(
        has_motorcycle=("moto", "max"), has_cycle=("cyc", "max"), has_goods=("gd", "max"),
        has_unknown_vehicle_type=("unk", "max"), min_driver_age=("age", "min"),
        max_driver_age=("age", "max"), n_vehicle_types=("valid_type", "nunique"),
        num_vehicles_veh=("vehicle_type", "size"))
    return out.reset_index()


H8_MISSING_CODES = {"road_type": [-1, 9], "weather_conditions": [-1, 9], "road_surface_conditions": [-1, 9],
                    "light_conditions": [-1], "urban_or_rural_area": [-1, 3], "speed_limit": [-1]}


def clean_codes_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Chuan hoa ma thieu GIONG HET 02_features cua Hieu (H8): ma khong xac dinh -> NaN.
    junction_detail = -1 giu lai neu road_type goc thuoc {1, 7} (vong xuyen / duong nhanh), nguoc lai NaN; 99 -> NaN.
    junction_control = -1 giu lai neu junction_detail goc = 0 (khong o nut giao), nguoc lai NaN; 9 -> NaN.
    speed_limit <= 0 -> NaN. Dung chung cho dung lai du lieu va cho ham du doan N9."""
    d = d.copy()
    rt0, jd0 = d["road_type"].copy(), d["junction_detail"].copy()
    for c, codes in H8_MISSING_CODES.items():
        d[c] = d[c].replace(codes, np.nan)
    d.loc[d["junction_detail"].eq(-1) & ~rt0.isin([1, 7]), "junction_detail"] = np.nan
    d["junction_detail"] = d["junction_detail"].replace(99, np.nan)
    d.loc[d["junction_control"].eq(-1) & ~jd0.eq(0), "junction_control"] = np.nan
    d["junction_control"] = d["junction_control"].replace(9, np.nan)
    d.loc[d["speed_limit"] <= 0, "speed_limit"] = np.nan
    return d


def build_collision_features(col: pd.DataFrame) -> pd.DataFrame:
    """Dac trung Collision chi dung thong tin biet khi tiep nhan tin bao."""
    d = col.copy()
    d["is_ksi"] = d["collision_severity"].isin([1, 2]).astype(int)
    t = d["time"].str.split(":", expand=True).astype(int)
    d["hour"] = t[0]
    hf = t[0] + t[1] / 60.0
    d["sin_hour"] = np.sin(2 * np.pi * hf / 24.0)
    d["cos_hour"] = np.cos(2 * np.pi * hf / 24.0)
    pdate = pd.to_datetime(d["date"], format="%d/%m/%Y")
    # 1 xuan, 2 he, 3 thu, 4 dong (nhu 02_features.ipynb cua Hieu)
    d["season"] = pdate.dt.month.map({3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3, 12: 4, 1: 4, 2: 4})
    d["is_night_weekend"] = (pdate.dt.dayofweek.isin([5, 6]) & ((d["hour"] >= 22) | (d["hour"] < 6))).astype(int)
    d["split"] = np.where(d["collision_year"] <= 2023, "Train", "Validation")
    return d


def build_spatial_grid(lat, lon, deg: float = GRID_DEG) -> pd.Series:
    """O luoi `deg` do; floor ke ca kinh do am; thieu GPS -> NaN (object)."""
    lat = pd.Series(lat).reset_index(drop=True)
    lon = pd.Series(lon).reset_index(drop=True)
    ok = lat.between(49, 62) & lon.between(-9, 3)     # khoang hop le nhu spatial_features.py cua Hieu
    out = pd.Series([None] * len(lat), dtype=object)
    iy = np.floor(lat[ok] / deg).astype(int).astype(str)
    ix = np.floor(lon[ok] / deg).astype(int).astype(str)
    out[ok] = ("g_" + iy + "_" + ix).values
    return out


def fit_spatial_history(grid: pd.Series, y: pd.Series) -> dict:
    """Thong ke lich su KSI theo o: chi goi tren phan 'qua khu'."""
    d = pd.DataFrame({"g": grid.values, "y": y.values}).dropna(subset=["g"])
    st = d.groupby("g")["y"].agg(["size", "sum"])
    return dict(n=st["size"].to_dict(), k=st["sum"].to_dict(),
                p=float(y.mean()) if len(y) else float("nan"), n_rows=int(len(y)))


def transform_spatial_history(grid: pd.Series, hist: dict | None, alpha: float = ALPHA) -> pd.DataFrame:
    """(count, smoothed rate, missing-GPS flag). Rate = (k + alpha*p)/(n + alpha); o moi -> p."""
    g = pd.Series(grid).reset_index(drop=True)
    miss = g.isna().astype(int).values
    if hist is None or hist["n_rows"] == 0:
        return pd.DataFrame({"spatial_history_count": np.zeros(len(g), dtype=int),
                             "spatial_ksi_rate": np.nan, "spatial_grid_missing": miss})
    n = g.map(hist["n"]).fillna(0).astype(float).values
    k = g.map(hist["k"]).fillna(0).astype(float).values
    p = hist["p"]
    rate = (k + alpha * p) / (n + alpha)           # n = 0 -> p
    return pd.DataFrame({"spatial_history_count": n.astype(int), "spatial_ksi_rate": rate,
                         "spatial_grid_missing": miss})


def build_temporal_spatial_features(fit_df, eval_df, year_col="collision_year", alpha=ALPHA, label="is_ksi"):
    """Dac trung khong gian khong ro ri.

    * fit_df: tung nam chi nhan lich su cua cac nam TRUOC no trong fit_df.
    * eval_df: nhan lich su cua toan bo fit_df.
    Nhan cua eval_df khong bao gio duoc doc.
    Tra ve (feats_fit, feats_eval) co cung index voi dau vao.
    """
    parts = []
    for y in sorted(fit_df[year_col].unique()):
        cur = fit_df[fit_df[year_col] == y]
        past = fit_df[fit_df[year_col] < y]
        h = fit_spatial_history(build_spatial_grid(past["latitude"], past["longitude"]), past[label]) if len(past) else None
        f = transform_spatial_history(build_spatial_grid(cur["latitude"], cur["longitude"]), h, alpha)
        f.index = cur.index
        parts.append(f)
    ff = pd.concat(parts).loc[fit_df.index]
    h_all = fit_spatial_history(build_spatial_grid(fit_df["latitude"], fit_df["longitude"]), fit_df[label])
    fe = transform_spatial_history(build_spatial_grid(eval_df["latitude"], eval_df["longitude"]), h_all, alpha)
    fe.index = eval_df.index
    return ff, fe


def rebuild_feature_sets(col, veh):
    """Dung lai ba bang A/B/C (cung cau truc voi H8) tu Collision + Vehicle 2021-2024."""
    c = clean_codes_frame(build_collision_features(col))
    assert c["collision_index"].is_unique
    va = aggregate_vehicle(veh)
    n0 = len(c)
    m = c.merge(va, on="collision_index", how="left", validate="one_to_one")
    assert len(m) == n0, "ghep trai 1-1 khong duoc doi so dong"
    m["spatial_grid_id"] = build_spatial_grid(m["latitude"], m["longitude"]).values
    tr = m["collision_year"] <= 2023
    ff, fe = build_temporal_spatial_features(m[tr], m[~tr])
    sp = pd.concat([ff, fe]).loc[m.index]
    for c_ in SPATIAL_COLS:
        m[c_] = sp[c_]
    a_cols = META + feature_columns("A")
    b_cols = META + feature_columns("B")
    c_cols = META + feature_columns("C") + META_C_EXTRA
    return {"A": m[a_cols].copy(), "B": m[b_cols].copy(), "C": m[c_cols].copy()}


def feature_manifest(sets: dict) -> dict:
    out = {"project": "ML06", "target_column": "is_ksi", "year_column": "collision_year",
           "id_column": "collision_index", "note": "manifest TAI DUNG tu CSV goc (khong phai ban H8 cua Hieu)",
           "feature_sets": {}}
    for tag, d in sets.items():
        spec = FEATURE_SETS[tag]
        out["feature_sets"][tag] = dict(
            feature_columns=feature_columns(tag), number_of_features=len(feature_columns(tag)),
            categorical_features=spec["categorical"], binary_features=spec["binary"],
            numerical_features=spec["numerical"] + spec["rate"],
            metadata_columns=[c for c in d.columns if c not in feature_columns(tag)])
    return out


# ----------------------------------------------------------------------------
# 2. Luat uu tien
# ----------------------------------------------------------------------------
RULE_B_COLS = ["has_motorcycle", "has_cycle", "speed_50_60", "light_5_6", "rural", "night_0_5"]
RULE_B_W = [3, 1, 2, 2, 1, 1]
RULE_B_PRIME_REF = [4, 3, 2, 1, 3, 2]   # moc tu EDA 8.3 - chi de doi chieu


def rule_conditions(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "has_motorcycle": (df["has_motorcycle"] == 1).astype(int),
        "has_cycle": (df["has_cycle"] == 1).astype(int),
        "speed_50_60": df["speed_limit"].isin([50, 60]).astype(int),
        "light_5_6": df["light_conditions"].isin([5, 6]).astype(int),
        "rural": (df["urban_or_rural_area"] == 2).astype(int),
        "night_0_5": df["hour"].between(0, 5).astype(int),
    }).set_axis(df.index)


def rule_A(df):
    """Luat A: co xe may, HOAC (toc do >= 50 mph VA dieu kien toi {4,5,6,7})."""
    return ((df["has_motorcycle"] == 1) |
            ((df["speed_limit"] >= 50) & df["light_conditions"].isin([4, 5, 6, 7]))).astype(float)


def rule_B(df, w=RULE_B_W):
    return rule_conditions(df).values @ np.asarray(w, dtype=float)


def fit_rule_B_prime(df_train, y_train, w0=RULE_B_W, rounds=2, tol=1e-9):
    """B': tu B, thu tung trong so nguyen 0..5 theo thu tu bang, lap `rounds` vong;
    chi cap nhat khi AP Train tang > tol."""
    X = rule_conditions(df_train).values.astype(float)
    y = np.asarray(y_train)
    w = list(w0)
    best = average_precision_score(y, X @ np.asarray(w, float))
    for _ in range(rounds):
        for j in range(len(w)):
            for v in range(6):
                if v == w[j]:
                    continue
                w2 = list(w); w2[j] = v
                ap = average_precision_score(y, X @ np.asarray(w2, float))
                if ap > best + tol:
                    best, w = ap, w2
    return w, best


# ----------------------------------------------------------------------------
# 3. Chi so
# ----------------------------------------------------------------------------
def rank_order(score, seed=SEED):
    """Thu tu giam dan; hoa diem pha bang so ngau nhien co dinh seed (khong dung nhan)."""
    s = np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(s)), -s))


def recall_at_frac(y, score, frac=0.20, seed=SEED, noise=None):
    y = np.asarray(y); s = np.asarray(score, float)
    n = len(s); k = math.ceil(frac * n)
    if noise is None:
        order = rank_order(s, seed)
    else:
        order = np.lexsort((noise, -s))
    tot = y.sum()
    return float(y[order[:k]].sum() / tot) if tot > 0 else float("nan")


def metrics(y, score, threshold=None):
    y = np.asarray(y); s = np.asarray(score, float)
    out = dict(n=len(y), ksi_base=float(y.mean()),
               ap=float(average_precision_score(y, s)),
               recall20=recall_at_frac(y, s),
               roc_auc=float(roc_auc_score(y, s)))
    if threshold is not None:
        flag = s >= threshold
        tp = int((flag & (y == 1)).sum())
        prec = tp / flag.sum() if flag.sum() else 0.0
        rec = tp / y.sum()
        out.update(threshold=float(threshold), flag_rate=float(flag.mean()),
                   f1=float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0)
    return out


def best_f1_threshold(y, score):
    """Nguong F1 toi da (chon tren Train)."""
    p, r, t = precision_recall_curve(np.asarray(y), np.asarray(score, float))
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.nanargmax(f1))])


def bootstrap_ci(y, scores: dict, B=200, seed=SEED, frac=0.20):
    """Bootstrap theo vu tren cung chi so mau cho moi phuong phap (so sanh theo cap).
    Tra ve dict name -> {ap: mang B, recall20: mang B}."""
    y = np.asarray(y); n = len(y)
    rng = np.random.default_rng(seed)
    res = {k: dict(ap=np.full(B, np.nan), recall20=np.full(B, np.nan)) for k in scores}
    sc = {k: np.asarray(v, float) for k, v in scores.items()}
    for b in range(B):
        idx = rng.integers(0, n, n)
        noise = rng.random(n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        for k, s in sc.items():
            sb = s[idx]
            res[k]["ap"][b] = average_precision_score(yb, sb)
            res[k]["recall20"][b] = recall_at_frac(yb, sb, frac, noise=noise)
    return res


def ci95(arr):
    a = np.asarray(arr, float); a = a[~np.isnan(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), int(len(a)))


# ----------------------------------------------------------------------------
# 4. Pipeline & mo hinh
# ----------------------------------------------------------------------------
def make_preprocessor(tag: str, scale: bool = False) -> ColumnTransformer:
    """Dien thieu / ma hoa / chuan hoa: tat ca chi fit tren Train khi goi .fit()."""
    s = FEATURE_SETS[tag]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    tr = [
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=-99)),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32))]),
         s["categorical"]),
        ("num", Pipeline(num_steps), s["numerical"]),
        ("bin", "passthrough", s["binary"]),
    ]
    if s["rate"]:
        rate_steps = [("imp", SimpleImputer(strategy="constant", fill_value=-1.0))]
        if scale:
            rate_steps.append(("sc", StandardScaler()))
        tr.append(("rate", Pipeline(rate_steps), s["rate"]))
    return ColumnTransformer(tr, remainder="drop", verbose_feature_names_out=False)


def have_lightgbm() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except Exception:
        return False


MODEL_GRID = {   # 2 cau hinh / mo hinh (ngan sach mau trong bien ban)
    "rf": [dict(max_depth=12), dict(max_depth=20)],
    "hgb": [dict(max_leaf_nodes=15), dict(max_leaf_nodes=31)],
    "m4": [dict(num_leaves=15), dict(num_leaves=31)] if have_lightgbm() else [dict(max_depth=12), dict(max_depth=20)],
}


def m4_name() -> str:
    return "LightGBM" if have_lightgbm() else "ExtraTrees"


def make_estimator(name: str, params: dict | None = None, seed: int = SEED, n_jobs: int = 2):
    params = dict(params or {})
    if name == "lr":
        return LogisticRegression(C=params.get("C", 1.0), class_weight="balanced", solver="lbfgs",
                                  max_iter=params.get("max_iter", 1000), random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced",
                                      n_jobs=n_jobs, random_state=seed, **params)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, early_stopping=False,
                                              class_weight="balanced", random_state=seed, **params)
    if name == "m4":
        if have_lightgbm():
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=200, learning_rate=0.05, class_weight="balanced",
                                  n_jobs=n_jobs, random_state=seed, verbose=-1, **params)
        return ExtraTreesClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced",
                                    n_jobs=n_jobs, random_state=seed, **params)
    raise ValueError(name)


def make_pipeline(tag: str, name: str, params: dict | None = None, seed: int = SEED) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(tag, scale=(name == "lr"))),
                     ("clf", make_estimator(name, params, seed))])


def score_of(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Diem lop 1 theo classes_."""
    j = list(pipe.named_steps["clf"].classes_).index(1)
    return pipe.predict_proba(X)[:, j]


def assert_clean_X(X_cols: list[str], tag: str):
    """Dung neu co cot nhan / hau su kien / khoa dinh danh lot vao X."""
    forbidden = {"is_ksi", "collision_severity", "collision_injury_based", "number_of_casualties",
                 "did_police_officer_attend_scene_of_accident", "enhanced_severity_collision",
                 "collision_adjusted_severity_serious", "collision_adjusted_severity_slight",
                 "collision_index", "collision_year", "collision_ref_no", "lsoa_of_accident_location",
                 "num_vehicles_veh", "split", "hour", "spatial_grid_id", "latitude", "longitude"}
    bad = forbidden & set(X_cols)
    assert not bad, f"Cot cam trong X cua bo {tag}: {bad}"
    assert len(X_cols) == len(set(X_cols))
    assert list(X_cols) == feature_columns(tag), f"X bo {tag} lech danh sach cho phep"


# ----------------------------------------------------------------------------
# 5. Cat cheo theo nam tren mau 100.000 vu (N6)
# ----------------------------------------------------------------------------
def stratified_year_sample(train: pd.DataFrame, n=100_000, seed=SEED, year_col="collision_year") -> pd.DataFrame:
    """Lay dung n khoa khong lap, chia theo ty trong nam (phuong phap 'largest remainder')."""
    cnt = train[year_col].value_counts().sort_index()
    raw = cnt / cnt.sum() * n
    take = raw.astype(int)
    rem = n - take.sum()
    for y in (raw - take).sort_values(ascending=False).index[:rem]:
        take[y] += 1
    parts = [train[train[year_col] == y].sample(n=int(take[y]), random_state=seed) for y in cnt.index]
    s = pd.concat(parts).sort_index()
    assert len(s) == n and s["collision_index"].is_unique
    return s


def with_spatial(fit_df, eval_df, year_col="collision_year"):
    ff, fe = build_temporal_spatial_features(fit_df, eval_df, year_col=year_col, alpha=ALPHA)
    f2, e2 = fit_df.copy(), eval_df.copy()
    for c in SPATIAL_COLS:        # ghi de dung 3 cot, khong noi them cot trung ten
        f2[c] = ff[c].values
        e2[c] = fe[c].values
    return f2, e2


def year_splits(sample: pd.DataFrame):
    """2021 -> 2022 ; 2021-2022 -> 2023."""
    y = sample["collision_year"]
    return [("2021->2022", sample[y == 2021], sample[y == 2022]),
            ("2021-22->2023", sample[y <= 2022], sample[y == 2023])]


def cv_year(sample, tag, name, params, seed=SEED):
    rows = []
    for sp, fit_df, ev_df in year_splits(sample):
        f2, e2 = with_spatial(fit_df, ev_df) if tag == "C" else (fit_df, ev_df)
        X = feature_columns(tag)
        pipe = make_pipeline(tag, name, params, seed).fit(f2[X], f2["is_ksi"])
        s = score_of(pipe, e2[X])
        rows.append(dict(model=name, params=json.dumps(params), split=sp, n_fit=len(f2), n_eval=len(e2),
                         ap=average_precision_score(e2["is_ksi"], s),
                         recall20=recall_at_frac(e2["is_ksi"], s)))
    return rows


def check_no_label_leak(fit_df, eval_df):
    """Dao nhan phan cham -> 3 cot khong gian phai y het (nhan eval khong duoc doc)."""
    a_f, a_e = build_temporal_spatial_features(fit_df, eval_df)
    e2 = eval_df.copy(); e2["is_ksi"] = 1 - e2["is_ksi"]
    b_f, b_e = build_temporal_spatial_features(fit_df, e2)
    pd.testing.assert_frame_equal(a_e, b_e)
    pd.testing.assert_frame_equal(a_f, b_f)
    return True


# ----------------------------------------------------------------------------
# 6. N9 - ham du doan 1 tinh huong (ban thu nghiem hoc tap)
# ----------------------------------------------------------------------------
REQUIRED_INPUT = ["date", "time", "road_type", "speed_limit", "junction_detail", "junction_control",
                  "light_conditions", "weather_conditions", "road_surface_conditions",
                  "urban_or_rural_area", "number_of_vehicles", "vehicles"]


def situation_to_features(rows: list[dict]) -> pd.DataFrame:
    """Tinh huong luc tiep nhan tin -> bang dac trung bo C (cung cot, cung thu tu voi huan luyen).
    Thieu cot bat buoc -> ValueError neu ten cot; KHONG tu dien 0 hang loat.
    GPS (latitude/longitude) va tuoi tai xe duoc phep thieu (-> co thieu GPS / NaN tuoi)."""
    recs = []
    for i, r in enumerate(rows):
        miss = [c for c in REQUIRED_INPUT if c not in r or r[c] is None]
        if miss:
            raise ValueError(f"Tinh huong #{i}: thieu cot bat buoc {miss}")
        if not r["vehicles"]:
            raise ValueError(f"Tinh huong #{i}: 'vehicles' rong")
        for bad in ("is_ksi", "collision_severity", "number_of_casualties", "collision_injury_based"):
            if bad in r:
                raise ValueError(f"Tinh huong #{i}: cot '{bad}' la nhan/hau su kien, khong duoc dua vao")
        hh, mm = str(r["time"]).split(":")[:2]
        hf = int(hh) + int(mm) / 60.0
        dt = pd.to_datetime(r["date"], format="%d/%m/%Y")
        veh = r["vehicles"]
        types = [int(v["vehicle_type"]) for v in veh]
        ages = [v.get("age_of_driver") for v in veh]
        ages = [a for a in ages if a is not None and not (isinstance(a, float) and np.isnan(a)) and a > 0]
        valid_types = {t for t in types if t not in UNKNOWN_VEH}
        recs.append(dict(
            road_type=r["road_type"], junction_detail=r["junction_detail"], junction_control=r["junction_control"],
            light_conditions=r["light_conditions"], weather_conditions=r["weather_conditions"],
            road_surface_conditions=r["road_surface_conditions"], urban_or_rural_area=r["urban_or_rural_area"],
            season={3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3, 12: 4, 1: 4, 2: 4}[dt.month],
            speed_limit=r["speed_limit"], number_of_vehicles=r["number_of_vehicles"],
            sin_hour=np.sin(2 * np.pi * hf / 24), cos_hour=np.cos(2 * np.pi * hf / 24),
            is_night_weekend=int(dt.dayofweek in (5, 6) and (int(hh) >= 22 or int(hh) < 6)),
            has_motorcycle=int(any(t in MOTORCYCLE for t in types)), has_cycle=int(any(t in CYCLE for t in types)),
            has_goods=int(any(t in GOODS for t in types)),
            has_unknown_vehicle_type=int(any(t in UNKNOWN_VEH for t in types)),
            min_driver_age=min(ages) if ages else np.nan, max_driver_age=max(ages) if ages else np.nan,
            n_vehicle_types=len(valid_types),
            latitude=r.get("latitude", np.nan), longitude=r.get("longitude", np.nan)))
    f = pd.DataFrame(recs)
    code_cols = list(H8_MISSING_CODES) + ["junction_detail", "junction_control"]
    f[code_cols] = clean_codes_frame(f[code_cols])[code_cols]    # cung quy tac lam sach nhu H8
    return f


class SeverityPredictor:
    """Bao goi pipeline da fit tren Train + bang lich su o luoi + nguong F1 chon tren Train.
    BAN THU NGHIEM HOC TAP: xac suat chua kiem tra hieu chinh; khong dung cho quyet dinh thuc te."""

    def __init__(self, pipe, hist, threshold, version, tag="C"):
        self.pipe, self.hist, self.threshold, self.version, self.tag = pipe, hist, float(threshold), version, tag

    def features(self, rows):
        f = situation_to_features(rows)
        sp = transform_spatial_history(build_spatial_grid(f["latitude"], f["longitude"]), self.hist)
        for c in SPATIAL_COLS:
            f[c] = sp[c].values
        return f[feature_columns(self.tag)]

    def predict_proba(self, rows) -> np.ndarray:
        return score_of(self.pipe, self.features(rows))

    def predict(self, row: dict) -> dict:
        p = float(self.predict_proba([row])[0])
        return dict(prob_ksi=p, priority="Uu tien cao" if p >= self.threshold else "Thuong",
                    threshold=self.threshold, model_version=self.version,
                    note="Ban thu nghiem hoc tap; xac suat chua kiem tra hieu chinh; ngung F1 chon tren Train; "
                         "khong phai 'top 20%'.")
