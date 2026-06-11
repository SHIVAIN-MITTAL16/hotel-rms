import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── 1. Demand Score (0–1 composite) ──────────────────────────────────────
    # Weights: occupancy is the strongest signal, boosted by events/holidays/weekends
    df["demand_score"] = (
        df["occupancy_rate"] * 0.50
        + df["is_weekend"]   * 0.15
        + df["is_holiday"]   * 0.20
        + df["is_event"]     * 0.15
    ).clip(0, 1).round(4)

    # ── 2. Event Impact Score ─────────────────────────────────────────────────
    df["event_impact_score"] = (
        df["is_event"]   * 0.60
        + df["is_holiday"] * 0.30
        + df["is_weekend"] * 0.10
    ).round(4)

    # ── 3. Competitor Gap Ratio  (positive = we're cheaper) ──────────────────
    df["competitor_gap_ratio"] = (
        (df["competitor_price"] - df["adr"]) / df["competitor_price"]
    ).round(4)

    # ── 4. Revenue Index (hotel's revpar vs its own rolling 30d mean) ─────────
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["hotel_id", "room_type", "date"])
    df["revenue_index"] = (
        df.groupby(["hotel_id", "room_type"])["revpar"]
          .transform(lambda x: x / x.rolling(30, min_periods=7).mean())
    ).fillna(1.0).round(4)

    # ── 5. Booking Momentum (rooms_sold rolling 7d trend) ────────────────────
    df["booking_momentum"] = (
        df.groupby(["hotel_id", "room_type"])["rooms_sold"]
          .transform(lambda x: x.rolling(7, min_periods=3).mean())
    ).fillna(df["rooms_sold"]).round(2)

    # ── 6. Lead Time Bucket ──────────────────────────────────────────────────
    df["lead_time_bucket"] = pd.cut(
        df["lead_time_days"],
        bins=[-1, 3, 14, 45, 180],
        labels=["Last-minute", "Short", "Medium", "Long"]
    ).astype(str)

    # ── 7. Occupancy Band (human-readable) ───────────────────────────────────
    df["occupancy_band"] = pd.cut(
        df["occupancy_rate"],
        bins=[0, 0.40, 0.65, 0.80, 1.0],
        labels=["Low", "Medium", "High", "Peak"]
    ).astype(str)

    # ── 8. Price Floor & Ceiling (per hotel × room type) ────────────────────
    price_stats = df.groupby(["hotel_id", "room_type"])["adr"].agg(
        price_floor=lambda x: x.quantile(0.10),
        price_ceiling=lambda x: x.quantile(0.95),
    ).reset_index()
    df = df.merge(price_stats, on=["hotel_id", "room_type"], how="left")

    # ── 9. Month sin/cos encoding (for cyclical seasonality) ─────────────────
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12).round(4)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12).round(4)

    return df
