"""
Module xây dựng đặc trưng không gian cho dự án ML06.
Hỗ trợ mã hóa theo lịch sử thời gian và chống Data Leakage.
"""

import numpy as np
import pandas as pd


def build_spatial_grid(
    df: pd.DataFrame,
    grid_size: float = 0.1
) -> pd.Series:
    """Tạo mã ô lưới địa lý không sử dụng nhãn."""

    if grid_size <= 0:
        raise ValueError("grid_size phải lớn hơn 0!")

    lat = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    lon = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    valid = (
        lat.between(49, 62)
        & lon.between(-9, 3)
    )

    grid_id = pd.Series(
        pd.NA,
        index=df.index,
        dtype="string",
        name="spatial_grid_id"
    )

    lat_bin = np.floor(
        lat.loc[valid] / grid_size
    ).astype(int)

    lon_bin = np.floor(
        lon.loc[valid] / grid_size
    ).astype(int)

    grid_id.loc[valid] = (
        "g_"
        + lat_bin.astype(str)
        + "_"
        + lon_bin.astype(str)
    )

    return grid_id


def fit_spatial_history(
    history: pd.DataFrame,
    alpha: float = 20.0
):
    """Tính thống kê lịch sử và tỷ lệ KSI có làm mượt."""

    if alpha <= 0:
        raise ValueError("alpha phải lớn hơn 0!")

    if history.empty:
        empty_stats = pd.DataFrame(
            columns=[
                "spatial_history_count",
                "spatial_ksi_rate"
            ]
        )

        return empty_stats, np.nan

    assert history["is_ksi"].isin([0, 1]).all()

    prior = history["is_ksi"].mean()

    stats = (
        history.dropna(subset=["spatial_grid_id"])
        .groupby("spatial_grid_id")["is_ksi"]
        .agg(
            spatial_history_count="size",
            ksi_count="sum"
        )
    )

    stats["spatial_ksi_rate"] = (
        stats["ksi_count"] + alpha * prior
    ) / (
        stats["spatial_history_count"] + alpha
    )

    return stats[
        ["spatial_history_count", "spatial_ksi_rate"]
    ], prior


def transform_spatial_history(
    df: pd.DataFrame,
    stats: pd.DataFrame,
    prior: float
) -> pd.DataFrame:
    """Ánh xạ thống kê lịch sử sang dữ liệu cần tạo đặc trưng."""

    result = pd.DataFrame(index=df.index)

    grid = df["spatial_grid_id"]

    result["spatial_history_count"] = (
        grid.map(stats["spatial_history_count"])
        .fillna(0)
        .astype(int)
    )

    result["spatial_ksi_rate"] = pd.to_numeric(
        grid.map(stats["spatial_ksi_rate"]),
        errors="coerce"
    )

    # Chỉ điền tỷ lệ nền khi tồn tại dữ liệu lịch sử
    if pd.notna(prior):
        result["spatial_ksi_rate"] = (
            result["spatial_ksi_rate"].fillna(prior)
        )

    result["spatial_grid_missing"] = (
        grid.isna().astype("int8")
    )

    return result


def build_temporal_spatial_features(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    year_col: str = "collision_year",
    alpha: float = 20.0
):
    """
    Tạo đặc trưng không gian cho Train theo lịch sử từng năm.
    Tập evaluation chỉ nhận thống kê từ Train.
    """

    assert train["collision_index"].is_unique
    assert evaluation["collision_index"].is_unique

    assert train.index.is_unique
    assert evaluation.index.is_unique

    assert train[year_col].notna().all()
    assert evaluation[year_col].notna().all()

    assert train[year_col].max() < evaluation[year_col].min()

    assert set(train["collision_index"]).isdisjoint(
        set(evaluation["collision_index"])
    )

    train_parts = []

    # Tạo đặc trưng cho từng năm Train
    for year in sorted(train[year_col].unique()):

        history = train[
            train[year_col] < year
        ]

        current = train[
            train[year_col] == year
        ]

        stats, prior = fit_spatial_history(
            history,
            alpha=alpha
        )

        current_features = transform_spatial_history(
            current,
            stats,
            prior
        )

        train_parts.append(current_features)

    train_features = pd.concat(
        train_parts
    ).reindex(train.index)

    # Evaluation sử dụng toàn bộ lịch sử từ Train
    stats, prior = fit_spatial_history(
        train,
        alpha=alpha
    )

    evaluation_features = transform_spatial_history(
        evaluation,
        stats,
        prior
    )

    return train_features, evaluation_features
