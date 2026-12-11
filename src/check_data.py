import os
import pandas as pd

RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
YEARS = [2021, 2022, 2023, 2024, 2025]
TABLES = ["collision", "vehicle", "casualty"]


def main():
    os.makedirs(PROC_DIR, exist_ok=True)
    data = {}

    print("=================================================================")
    print("1. GOP DU LIEU CSV -> PARQUET & KIEM TRA TOAN VEN (SO DONG / COT)")
    print("=================================================================")
    for t in TABLES:
        csv_list = [
            pd.read_csv(
                os.path.join(RAW_DIR, f"dft-road-casualty-statistics-{t}-{y}.csv"),
                low_memory=False,
            )
            for y in YEARS
        ]
        full_df = pd.concat(csv_list, ignore_index=True)

        # Dam bao cot khoa collision_index luon o dang chuoi (str) dong nhat
        full_df["collision_index"] = full_df["collision_index"].astype(str)

        out_path = os.path.join(PROC_DIR, f"{t}_2021_2025.parquet")
        full_df.to_parquet(out_path, index=False)

        # Kiem chung khop 100% so voi tong 5 file CSV goc
        total_csv_rows = sum(len(df) for df in csv_list)
        total_csv_cells = sum(df.count().sum() for df in csv_list)
        assert len(full_df) == total_csv_rows, f"Loi lech dong o bang {t}!"
        assert full_df.count().sum() == total_csv_cells, f"Loi lech o du lieu o bang {t}!"

        data[t] = full_df
        print(
            f"- {t.upper():<9}: {len(full_df):>7,} dong | {full_df.shape[1]:>2} cot | "
            f"O du lieu: {full_df.count().sum():>10,} (Lech CSV: 0)"
        )

    c, v, s = data["collision"], data["vehicle"], data["casualty"]

    print("\n=================================================================")
    print("2. KIEM TRA KIEU DU LIEU & TINH DUY NHAT CUA KHOA CHINH (UNIQUE)")
    print("=================================================================")
    print(
        f"- Kieu du lieu collision_index : "
        f"Collision={c['collision_index'].dtype} | "
        f"Vehicle={v['collision_index'].dtype} | "
        f"Casualty={s['collision_index'].dtype}"
    )
    dup_c = c.duplicated(subset=["collision_index"]).sum()
    dup_v = v.duplicated(subset=["collision_index", "vehicle_reference"]).sum()
    dup_s = s.duplicated(subset=["collision_index", "casualty_reference"]).sum()
    print(f"- Collision trung (collision_index)                      : {dup_c}")
    print(f"- Vehicle trung (collision_index + vehicle_reference)    : {dup_v}")
    print(f"- Casualty trung (collision_index + casualty_reference)  : {dup_s}")

    print("\n=================================================================")
    print("3. KIEM TRA LIEN KET QUAN HE 3 BANG (2 CHIEU)")
    print("=================================================================")
    c_ids = set(c["collision_index"])
    v_ids = set(v["collision_index"])
    s_ids = set(s["collision_index"])

    print(f"- Tong so vu tai nan duy nhat (Collision)  : {len(c_ids):,}")
    print(f"- Vehicle mo coi (khong co o Collision)    : {len(v_ids - c_ids)}")
    print(f"- Casualty mo coi (khong co o Collision)   : {len(s_ids - c_ids)}")
    print(f"- Collision khong co Vehicle nao           : {len(c_ids - v_ids)}")
    print(f"- Collision khong co Casualty nao          : {len(c_ids - s_ids)}")

    print("\n=================================================================")
    print("4. PHAN BO BIEN MUC TIEU & TRUC THOI GIAN (2021 - 2025)")
    print("=================================================================")
    sev_col = "collision_severity" if "collision_severity" in c.columns else "accident_severity"
    yr_col = "collision_year" if "collision_year" in c.columns else "accident_year"

    ksi_rate = c[sev_col].isin([1, 2]).mean() * 100
    print(f"- Ty le KSI (1: Tu vong + 2: Nghiem trong) : {ksi_rate:.2f}%")
    print(f"- Ty le Tai nan nhe (3: Slight)            : {100 - ksi_rate:.2f}%")
    print("- So vu tai nan theo tung nam:")
    for yr, cnt in c[yr_col].value_counts().sort_index().items():
        print(f"    + Nam {yr}: {cnt:,} vu")

    print("\n=================================================================")
    print("5. THONG KE DU LIEU THIEU (NaN & MA -1 DAC THU STATS19)")
    print("=================================================================")
    for name, df in [("COLLISION", c), ("VEHICLE", v), ("CASUALTY", s)]:
        nan_total = df.isna().sum().sum()
        minus1_total = (df == -1).sum().sum()
        print(f"- {name:<9}: NaN = {nan_total:,} o | Ma (-1) = {minus1_total:,} o")

        # Liet ke top 5 cot co ty le ma (-1) cao nhat
        minus1_pct = ((df == -1).mean() * 100)
        top_minus1 = minus1_pct[minus1_pct > 0].sort_values(ascending=False).head(5)
        for col_name, pct in top_minus1.items():
            print(f"    * {col_name:<45}: {pct:>6.2f}% ma (-1)")

    print("\n[OK] HOAN TAT XAC THUC DU LIEU TUAN 1 - SAN SANG CHO EDA (TUAN 2)!")


if __name__ == "__main__":
    main()