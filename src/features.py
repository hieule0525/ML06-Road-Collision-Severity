"""
src/features.py
Module tạo và kiểm chứng đặc trưng cho dự án ML06 (STATS19 2021-2025).
Chỉ chứa các hàm thuần, không phụ thuộc đường dẫn Google Drive.
"""

import numpy as np
import pandas as pd

# Nhóm mã phương tiện theo DfT STATS20 2024, mục 2.5
MOTO_CODES = [2, 3, 4, 5, 23, 97]
CYCLE_CODES = [1]
GOODS_CODES = [19, 20, 21, 98]
CAR_TAXI_CODES = [8, 9]
BUS_COACH_CODES = [10, 11]
PPT_MOBILITY_CODES = [22, 33]

# Mã phương tiện thiếu hoặc không xác định
UNKNOWN_VEHICLE_CODES = [-1, 99]

VEHICLE_GROUP_MAP = {
    **{c: "Xe dap" for c in CYCLE_CODES},
    **{c: "Xe may / mo to" for c in MOTO_CODES},
    **{c: "O to con / Taxi" for c in CAR_TAXI_CODES},
    **{c: "Xe buyt / Khach" for c in BUS_COACH_CODES},
    **{c: "Xe tai / Cho hang" for c in GOODS_CODES},
    **{c: "PPT / Xe lan dien" for c in PPT_MOBILITY_CODES},
}

POST_EVENT_COLS = [
    "number_of_casualties",
    "did_police_officer_attend_scene_of_accident",
    "enhanced_severity_collision",
    "collision_adjusted_severity_serious",
    "collision_adjusted_severity_slight",
]

EXCLUDE_FROM_MODEL = POST_EVENT_COLS + [
    "collision_severity",
    "is_ksi",
    "local_authority_district",
    "lsoa_of_accident_location",
    "lsoa_of_accident_location_2021",
]


def map_vehicle_group(vehicle_type: pd.Series) -> pd.Series:
    """Ánh xạ mã vehicle_type thành các nhóm phương tiện."""

    vehicle_type = pd.to_numeric(vehicle_type, errors="coerce")

    missing = (
        vehicle_type.isna()
        | vehicle_type.isin(UNKNOWN_VEHICLE_CODES)
    )

    groups = vehicle_type.map(VEHICLE_GROUP_MAP)

    groups = groups.fillna("Phuong tien khac")

    groups.loc[missing] = "Khong ro"

    return groups


def check_vehicle_codes_by_year(
    vehicle: pd.DataFrame,
    collision: pd.DataFrame,
    years: tuple[int, ...] = (2021, 2023),
) -> pd.DataFrame:
    """Đối chiếu tần suất mã vehicle_type giữa các năm Train."""

    yr_col = (
        "collision_year"
        if "collision_year" in collision.columns
        else "accident_year"
    )

    v_tmp = vehicle[
        ["collision_index", "vehicle_type"]
    ].merge(
        collision[["collision_index", yr_col]],
        on="collision_index",
        how="left",
        validate="many_to_one"
    )

    v_tmp = v_tmp[v_tmp[yr_col].isin(years)].copy()

    v_tmp["vehicle_type"] = (
        pd.to_numeric(v_tmp["vehicle_type"], errors="coerce")
        .fillna(-1)
    )

    ct = pd.crosstab(
        v_tmp["vehicle_type"],
        v_tmp[yr_col]
    )

    ct["nhom_chuan"] = map_vehicle_group(
        ct.index.to_series()
    )

    return ct.sort_index()


def aggregate_vehicle_features(
    vehicle: pd.DataFrame
) -> pd.DataFrame:
    """Gom bảng Vehicle về đúng một dòng trên mỗi collision_index."""

    assert vehicle["collision_index"].notna().all()

    assert not vehicle.duplicated(
        subset=["collision_index", "vehicle_reference"]
    ).any(), "Phát hiện phương tiện trùng khóa!"

    v = vehicle[
        ["collision_index", "vehicle_type", "age_of_driver"]
    ].copy()

    # Chuẩn hóa mã loại phương tiện
    v["vehicle_type_clean"] = pd.to_numeric(
        v["vehicle_type"],
        errors="coerce"
    ).replace(UNKNOWN_VEHICLE_CODES, np.nan)

    # Chuẩn hóa tuổi tài xế
    v["driver_age_clean"] = pd.to_numeric(
        v["age_of_driver"],
        errors="coerce"
    )

    v.loc[
        v["driver_age_clean"] <= 0,
        "driver_age_clean"
    ] = np.nan

    # Tạo các cờ phương tiện
    v["has_motorcycle"] = (
        v["vehicle_type_clean"].isin(MOTO_CODES).astype("int8")
    )

    v["has_cycle"] = (
        v["vehicle_type_clean"].isin(CYCLE_CODES).astype("int8")
    )

    v["has_goods"] = (
        v["vehicle_type_clean"].isin(GOODS_CODES).astype("int8")
    )

    v["has_unknown_vehicle_type"] = (
        v["vehicle_type_clean"].isna().astype("int8")
    )

    v["veh_group"] = map_vehicle_group(
        v["vehicle_type_clean"]
    )

    # Tổng hợp về cấp độ vụ va chạm
    agg_df = (
        v.groupby("collision_index", as_index=False)
        .agg(
            has_motorcycle=("has_motorcycle", "max"),
            has_cycle=("has_cycle", "max"),
            has_goods=("has_goods", "max"),
            min_driver_age=("driver_age_clean", "min"),
            max_driver_age=("driver_age_clean", "max"),
            n_vehicle_types=("vehicle_type_clean", "nunique"),
            num_vehicles_veh=("vehicle_type", "size"),
            has_unknown_vehicle_type=("has_unknown_vehicle_type", "max"),
        )
    )

    return agg_df


def build_collision_with_vehicle(
    collision: pd.DataFrame,
    vehicle: pd.DataFrame,
    expected_rows: int = None,
) -> pd.DataFrame:
    """Ghép đặc trưng Vehicle vào Collision và kiểm tra toàn vẹn."""

    assert collision["collision_index"].notna().all()
    assert collision["collision_index"].is_unique

    veh_agg = aggregate_vehicle_features(vehicle)

    assert veh_agg["collision_index"].is_unique

    assert veh_agg["collision_index"].isin(
        collision["collision_index"]
    ).all()

    # Ghép trái hai bảng
    merged = collision.merge(
        veh_agg,
        on="collision_index",
        how="left",
        validate="one_to_one"
    )

    # Kiểm tra số dòng và khóa
    assert len(merged) == len(collision)

    if expected_rows is not None:
        assert len(merged) == expected_rows

    assert merged["collision_index"].is_unique

    # Kiểm tra vụ va chạm thiếu thông tin phương tiện
    assert merged["num_vehicles_veh"].notna().all(), \
        "Có vụ va chạm không có bản ghi phương tiện!"

    # Kiểm tra số lượng phương tiện giữa hai bảng
    if "number_of_vehicles" in merged.columns:
        assert (
            merged["number_of_vehicles"]
            == merged["num_vehicles_veh"]
        ).all(), "Số lượng phương tiện giữa hai bảng không khớp!"

    return merged
