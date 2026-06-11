import numpy as np
import pandas as pd
from datetime import date, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
HOTELS = [
    {"id": "H001", "name": "Grand Horizon",    "city": "Mumbai",    "stars": 5, "rooms": 200, "base_adr": 7500},
    {"id": "H002", "name": "Comfort Suites",   "city": "Delhi",     "stars": 4, "rooms": 150, "base_adr": 4500},
    {"id": "H003", "name": "City Inn",         "city": "Bangalore", "stars": 3, "rooms": 100, "base_adr": 2800},
    {"id": "H004", "name": "Beach Paradise",   "city": "Goa",       "stars": 4, "rooms": 120, "base_adr": 5200},
    {"id": "H005", "name": "Mountain Retreat", "city": "Shimla",    "stars": 3, "rooms": 80,  "base_adr": 3200},
]

ROOM_TYPES = {
    "Standard":  {"multiplier": 1.0,  "share": 0.40},
    "Deluxe":    {"multiplier": 1.35, "share": 0.30},
    "Suite":     {"multiplier": 2.10, "share": 0.20},
    "Executive": {"multiplier": 3.00, "share": 0.10},
}

SEASONS = {
    (12, 1, 2):   {"name": "Peak Winter",  "demand_boost": 0.30, "price_boost": 0.25},
    (3, 4, 5):    {"name": "Summer",       "demand_boost": -0.10,"price_boost": -0.05},
    (6, 7, 8):    {"name": "Monsoon",      "demand_boost": -0.25,"price_boost": -0.20},
    (9, 10, 11):  {"name": "Festive",      "demand_boost": 0.15, "price_boost": 0.12},
}

# Major Indian holidays & events (month, day)
HOLIDAYS = {
    (1, 26): "Republic Day",
    (8, 15): "Independence Day",
    (10, 2): "Gandhi Jayanti",
    (11, 1): "Diwali",        # approximate
    (12, 25): "Christmas",
    (1, 1):  "New Year",
    (3, 8):  "Holi",
    (4, 14): "Baisakhi",
}

# City-specific events (month, city)
EVENTS = {
    ("Mumbai",    1): "Film Festival",
    ("Delhi",     2): "Fashion Week",
    ("Bangalore", 3): "Tech Summit",
    ("Goa",       2): "Carnival",
    ("Goa",      12): "Sunburn Festival",
    ("Shimla",   12): "Winter Carnival",
    ("Mumbai",    9): "Ganesh Chaturthi",
    ("Delhi",    11): "Diwali Mela",
}


def get_season(month):
    for months, info in SEASONS.items():
        if month in months:
            return info["name"], info["demand_boost"], info["price_boost"]
    return "Off-season", 0.0, 0.0


def is_weekend(d):
    return d.weekday() >= 4  # Fri, Sat, Sun


def is_holiday(d):
    return (d.month, d.day) in HOLIDAYS


def has_event(d, city):
    return (city, d.month) in EVENTS


def get_event_name(d, city):
    return EVENTS.get((city, d.month), "")


def get_holiday_name(d):
    return HOLIDAYS.get((d.month, d.day), "")


def generate_records():
    records = []
    start = date(2022, 1, 1)
    end   = date(2024, 12, 31)
    delta = timedelta(days=1)

    for hotel in HOTELS:
        current = start
        while current <= end:
            season_name, demand_boost, price_boost = get_season(current.month)
            weekend   = is_holiday_flag = is_event_flag = 0

            if is_weekend(current):
                weekend = 1
                demand_boost += 0.12
                price_boost  += 0.08

            if is_holiday(current):
                is_holiday_flag = 1
                demand_boost += 0.20
                price_boost  += 0.18

            if has_event(current, hotel["city"]):
                is_event_flag = 1
                demand_boost += 0.25
                price_boost  += 0.22

            for rtype, rinfo in ROOM_TYPES.items():
                total_rooms = int(hotel["rooms"] * rinfo["share"])
                ooo         = max(0, int(total_rooms * np.random.beta(1, 20)))  # ~5% chance OOO
                available   = total_rooms - ooo

                base_occ    = 0.55 + demand_boost + np.random.normal(0, 0.07)
                occupancy   = float(np.clip(base_occ, 0.10, 0.99))
                rooms_sold  = max(1, int(available * occupancy))

                base_price  = hotel["base_adr"] * rinfo["multiplier"]
                price_mult  = 1 + price_boost + np.random.normal(0, 0.04)
                adr         = round(base_price * max(0.5, price_mult), 2)

                comp_gap    = np.random.normal(0, 0.08)
                comp_price  = round(adr * (1 + comp_gap), 2)

                revenue     = round(rooms_sold * adr, 2)
                revpar      = round(revenue / available, 2) if available > 0 else 0

                lead_time   = int(np.clip(np.random.exponential(18), 0, 180))
                cancel_rate = float(np.clip(
                    np.random.beta(2, 8) + (0.05 if lead_time > 60 else 0),
                    0.0, 0.45
                ))

                records.append({
                    "date":            current.isoformat(),
                    "hotel_id":        hotel["id"],
                    "hotel_name":      hotel["name"],
                    "city":            hotel["city"],
                    "stars":           hotel["stars"],
                    "room_type":       rtype,
                    "total_rooms":     total_rooms,
                    "ooo_rooms":       ooo,
                    "rooms_available": available,
                    "rooms_sold":      rooms_sold,
                    "occupancy_rate":  round(occupancy, 4),
                    "adr":             adr,
                    "revpar":          revpar,
                    "revenue":         revenue,
                    "competitor_price": comp_price,
                    "competitor_gap":  round(adr - comp_price, 2),
                    "lead_time_days":  lead_time,
                    "cancellation_rate": round(cancel_rate, 4),
                    "season":          season_name,
                    "month":           current.month,
                    "day_of_week":     current.weekday(),
                    "is_weekend":      weekend,
                    "is_holiday":      is_holiday_flag,
                    "holiday_name":    get_holiday_name(current),
                    "is_event":        is_event_flag,
                    "event_name":      get_event_name(current, hotel["city"]),
                    "year":            current.year,
                })
            current += delta

    return pd.DataFrame(records)


if __name__ == "__main__":
    print("Generating dataset...")
    df = generate_records()
    out = os.path.join(os.path.dirname(__file__), "hotel_data.csv")
    df.to_csv(out, index=False)
    print(f"Done. Shape: {df.shape}")
    print(df.head(3).to_string())
    print("\nColumns:", list(df.columns))
    print("\nOccupancy stats:\n", df["occupancy_rate"].describe())
    print("\nSeason dist:\n", df["season"].value_counts())
