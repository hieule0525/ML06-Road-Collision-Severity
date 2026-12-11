import os
import pandas as pd

RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
YEARS = [2021, 2022, 2023, 2024, 2025]
TABLES = ["collision", "vehicle", "casualty"]
data = {}

print("=== 1. KIEM TRA SO DONG VA SO COT ===")
for t in TABLES:
    dfs = [pd.read_csv(os.path.join(RAW_DIR, f"dft-road-casualty-statistics-{t}-{y}.csv"), low_memory=False) for y in YEARS]
    full_df = pd.concat(dfs, ignore_index=True)
    data[t] = full_df
    full_df.to_parquet(os.path.join(PROC_DIR, f"{t}_2021_2025.parquet"), index=False)
    print(f"- {t.upper()}: {len(full_df):,} dong | {full_df.shape[1]} cot")

print("\n=== 2. KIEM TRA KHOA LIEN KET (collision_index) ===")
col_ids = set(data["collision"]["collision_index"])
veh_ids = set(data["vehicle"]["collision_index"])
cas_ids = set(data["casualty"]["collision_index"])
print(f"- So vu duy nhat o collision   : {len(col_ids):,}")
print(f"- So vu o vehicle khong khop  : {len(veh_ids - col_ids)}")
print(f"- So vu o casualty khong khop : {len(cas_ids - col_ids)}")

print("\n=== 3. TY LE BIEN MUC TIEU (collision_severity) ===")
sev_col = "collision_severity" if "collision_severity" in data["collision"].columns else "accident_severity"
ksi_rate = data["collision"][sev_col].isin([1, 2]).mean() * 100
print(f"- Ty le KSI (Tu vong + Nghiem trong): {ksi_rate:.2f}%")