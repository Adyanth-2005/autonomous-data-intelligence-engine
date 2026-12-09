"""Generate the five business-domain test datasets (100k+ rows each) plus a blind one.

Each dataset uses a different file format and data style, contains realistic
dirt (missing values, duplicates, inconsistent labels, outliers, bad dates) and
planted signals with known ground truth, written to <name>.truth.json:
anomaly dates and their root-cause segment, exact formulas, and the expected
direction and size of what-if effects.

    python scripts/generate_datasets.py            # writes into data/samples/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"


def _times_within_day(rng: np.random.Generator, days: np.ndarray, start_hour: int = 8, hours: int = 13) -> np.ndarray:
    seconds = rng.integers(start_hour * 3600, (start_hour + hours) * 3600, size=len(days))
    return days + seconds.astype("timedelta64[s]")


# --------------------------------------------------------------------------- 1. retail (CSV, $ prices)

def gen_retail(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    t = np.arange(len(days))
    dow, month = days.dayofweek.values, days.month.values
    rate = 175 * (1 + 0.15 * t / 365) * np.where(dow >= 5, 1.3, 1.0) * (1 + 0.35 * np.isin(month, [11, 12]))
    outage = (days >= "2023-08-10") & (days <= "2023-08-12")
    rate[outage] *= 0.08
    counts = rng.poisson(rate)
    day_index = np.repeat(np.arange(len(days)), counts)
    n = len(day_index)
    regions = np.array(["North", "South", "East", "West", "Central"])
    region = rng.choice(regions, n, p=[0.22, 0.2, 0.2, 0.23, 0.15])

    # planted spike: 2024-03-15, West region, ~4x its normal volume with larger baskets
    spike_day = int(np.where(days == pd.Timestamp("2024-03-15"))[0][0])
    extra = int(rate[spike_day] * 0.23 * 3.5)
    day_index = np.concatenate([day_index, np.full(extra, spike_day)])
    region = np.concatenate([region, np.full(extra, "West")])
    n = len(day_index)

    categories = np.array(["Electronics", "Grocery", "Clothing", "Home", "Sports", "Beauty"])
    cat_price = {"Electronics": 180, "Grocery": 6, "Clothing": 35, "Home": 60, "Sports": 45, "Beauty": 22}
    products = [(c, f"{c[:3].upper()}-{k:03d}", cat_price[c] * float(rng.lognormal(0, 0.5)))
                for c in categories for k in range(1, 51)]
    pidx = rng.integers(0, len(products), n)
    category = np.array([products[i][0] for i in pidx])
    product = np.array([products[i][1] for i in pidx])
    base_price = np.array([products[i][2] for i in pidx])
    quantity = 1 + rng.poisson(1.6, n)
    quantity[-extra:] += rng.poisson(3, extra)
    unit_price = np.round(base_price * rng.uniform(0.97, 1.03, n), 2)
    discount = rng.choice([0.0, 0.05, 0.1, 0.15, 0.2], n, p=[0.5, 0.2, 0.15, 0.1, 0.05])
    returns = rng.random(n) < 0.003
    quantity = np.where(returns, -quantity, quantity)
    bulk = rng.choice(n, 50, replace=False)
    quantity[bulk] = quantity[bulk] * 40
    revenue = np.round(quantity * unit_price * (1 - discount), 2)
    ts = _times_within_day(rng, days.values[day_index].astype("datetime64[s]"))
    customer = rng.integers(10001, 30001, n).astype(float)
    customer[rng.random(n) < 0.03] = np.nan
    disc = discount.astype(float)
    disc[rng.random(n) < 0.01] = np.nan
    df = pd.DataFrame({
        "order_id": [f"ORD-{i:07d}" for i in range(1, n + 1)],
        "order_date": pd.to_datetime(ts).strftime("%Y-%m-%d %H:%M:%S"),
        "region": region,
        "store_id": rng.integers(1, 41, n),
        "category": category,
        "product_code": product,
        "customer_id": customer,
        "quantity": quantity,
        "unit_price": [f"${p:,.2f}" for p in unit_price],
        "discount": disc,
        "revenue": revenue,
        "payment_method": rng.choice(["Card", "Cash", "UPI", "Wallet"], n, p=[0.45, 0.15, 0.3, 0.1]),
    })
    variants = rng.choice(n, int(n * 0.005), replace=False)
    df.loc[variants, "region"] = [rng.choice([r.lower(), r.upper(), f" {r}"]) for r in df.loc[variants, "region"]]
    df = df.sort_values("order_date").reset_index(drop=True)
    dups = df.sample(300, random_state=1)
    df = pd.concat([df, dups]).sort_values("order_date").reset_index(drop=True)
    truth = {
        "domain": "retail",
        "rows": int(len(df)),
        "time_anomalies": [
            {"date": "2024-03-15", "direction": "up", "root_cause": {"column": "region", "value": "West"}},
            {"date": "2023-08-10", "direction": "down"},
            {"date": "2023-08-11", "direction": "down"},
            {"date": "2023-08-12", "direction": "down"},
        ],
        "relationship": {"target": "revenue", "kind": "product_discount",
                         "inputs": ["quantity", "unit_price", "discount"]},
        "duplicate_rows": 300,
        "label_variant_column": "region",
        "negative_column": "quantity",
        "whatif": [{"column": "unit_price", "pct": 10, "target": "revenue", "expected_pct": 10.0, "tolerance": 0.5}],
    }
    return df, truth


# --------------------------------------------------------------------------- 2. SaaS (Excel, 4 sheets)

def gen_saas(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    months = pd.date_range("2021-01-01", "2024-12-01", freq="MS")
    n_acc = 4800
    signup = rng.integers(0, 40, n_acc)
    plans = np.array(["Basic", "Pro", "Enterprise"])
    plan = rng.choice(plans, n_acc, p=[0.5, 0.35, 0.15])
    price = {"Basic": 12.0, "Pro": 29.0, "Enterprise": 59.0}
    seats = np.maximum(1, np.round(rng.lognormal(np.select([plan == "Basic", plan == "Pro"], [1.2, 2.2], 3.4), 0.5)))
    region = rng.choice(["NA", "EMEA", "APAC", "LATAM"], n_acc, p=[0.4, 0.3, 0.2, 0.1])
    industry = rng.choice(["Fintech", "Healthcare", "Retail", "Education", "Manufacturing"], n_acc)
    active = np.zeros(n_acc, dtype=bool)
    churned = np.zeros(n_acc, dtype=bool)
    rows = []
    for m, month in enumerate(months):
        active |= (signup == m)
        active &= ~churned
        idx = np.where(active)[0]
        if len(idx) == 0:
            continue
        s = seats[idx] * (1 + 0.01 * (m - signup[idx]))
        s = np.maximum(1, np.round(s))
        tickets = rng.poisson(np.where(plan[idx] == "Basic", 1.4, 0.9) + 0.2 * (region[idx] == "LATAM"))
        usage = np.round(rng.gamma(4, 9, len(idx)) * s, 1)
        logit = -4.6 + 0.45 * tickets - 0.0009 * usage / np.maximum(1, s) * 10
        anomaly = (month == pd.Timestamp("2023-06-01")) & (region[idx] == "EMEA") & (plan[idx] == "Enterprise")
        p = 1 / (1 + np.exp(-logit)) + np.where(anomaly, 0.35, 0.0)
        ch = rng.random(len(idx)) < p
        satisfaction = np.clip(np.round(8.5 - 0.9 * tickets + rng.normal(0, 1, len(idx))), 1, 10)
        unit = np.array([price[p_] for p_ in plan[idx]])
        rows.append(pd.DataFrame({
            "Account ID": [f"ACC-{i:05d}" for i in idx],
            "Billing Month": month,
            "Plan": plan[idx],
            "Region": region[idx],
            "Industry": industry[idx],
            "Seats": s.astype(int),
            "Price Per Seat": unit,
            "MRR": np.round(s * unit, 2),
            "Usage Hours": usage,
            "Support Tickets": tickets,
            "Satisfaction Score": satisfaction.astype(int),
            "Churned": ch.astype(int),
        }))
        churned[idx[ch]] = True
    df = pd.concat(rows, ignore_index=True)
    miss = rng.random(len(df)) < 0.015
    df.loc[miss, "Satisfaction Score"] = np.nan
    truth = {
        "domain": "saas",
        "rows": int(len(df)),
        "time_anomalies": [{"date": "2023-06-01", "direction": "up", "measure": "Churned",
                            "root_cause": {"column": "region", "value": "EMEA"}}],
        "relationship": {"target": "mrr", "kind": "product", "inputs": ["seats", "price_per_seat"]},
        "whatif": [{"column": "seats", "pct": 10, "target": "mrr", "expected_pct": 10.0, "tolerance": 0.5}],
    }
    return df, truth


# --------------------------------------------------------------------------- 3. hospital (nested JSON)

def gen_hospital(rng: np.random.Generator) -> tuple[list[dict], dict]:
    n = 100_000
    days = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    doy = days.dayofyear.values
    w = 1 + 0.25 * np.cos(2 * np.pi * (doy - 15) / 365)
    w = w / w.sum()
    day_idx = rng.choice(len(days), n, p=w)
    depts = np.array(["Cardiology", "Orthopedics", "Neurology", "Oncology", "Emergency", "Pediatrics",
                      "General Surgery"])
    dept = rng.choice(depts, n, p=[0.15, 0.13, 0.1, 0.1, 0.27, 0.1, 0.15])
    outbreak = (days.values[day_idx] >= np.datetime64("2024-01-08")) & (days.values[day_idx] <= np.datetime64("2024-01-14"))
    extra_n = 1400
    extra_days = rng.choice(np.where((days >= "2024-01-08") & (days <= "2024-01-14"))[0], extra_n)
    day_idx = np.concatenate([day_idx, extra_days])
    dept = np.concatenate([dept, np.full(extra_n, "Emergency")])
    n = len(day_idx)
    diag = {"Cardiology": ["Heart failure", "Arrhythmia", "Chest pain"],
            "Orthopedics": ["Fracture", "Joint replacement", "Back pain"],
            "Neurology": ["Stroke", "Seizure", "Migraine"], "Oncology": ["Chemotherapy", "Tumor resection"],
            "Emergency": ["Respiratory infection", "Injury", "Abdominal pain", "Fever"],
            "Pediatrics": ["Bronchiolitis", "Asthma", "Dehydration"],
            "General Surgery": ["Appendectomy", "Hernia repair", "Cholecystectomy"]}
    los_mean = {"Cardiology": 5, "Orthopedics": 4, "Neurology": 6, "Oncology": 7, "Emergency": 1.6,
                "Pediatrics": 2.5, "General Surgery": 3.5}
    day_cost = {"Cardiology": 2400, "Orthopedics": 2100, "Neurology": 2600, "Oncology": 3100, "Emergency": 1500,
                "Pediatrics": 1300, "General Surgery": 2300}
    ages = np.where(dept == "Pediatrics", rng.integers(0, 17, n), np.clip(rng.normal(54, 18, n), 18, 98)).astype(int)
    los = np.maximum(1, np.round(rng.gamma(2.0, np.array([los_mean[d] for d in dept]) / 2.0) * (1 + (ages - 50) / 300)))
    dcost = np.round(np.array([day_cost[d] for d in dept]) * rng.uniform(0.85, 1.15, n), 2)
    total = np.round(los * dcost, 2)
    readm = rng.random(n) < (0.06 + 0.01 * los)
    ins_type = rng.choice(["Private", "Public", "Uninsured"], n, p=[0.48, 0.42, 0.10])
    providers = {"Private": ["Acme Health", "Unity Care", "Prime Shield"], "Public": ["State Plan"], "Uninsured": ["None"]}
    hours = rng.integers(0, 24 * 3600, n).astype("timedelta64[s]")
    ts = pd.to_datetime(days.values[day_idx].astype("datetime64[s]") + hours)
    order = np.argsort(ts.values)
    records = []
    for k, i in enumerate(order):
        age = None if rng.random() < 0.02 else int(ages[i])
        records.append({
            "admission_id": k + 1,
            "admit_time": ts[i].strftime("%Y-%m-%dT%H:%M:%S"),
            "department": str(dept[i]),
            "diagnosis_group": str(rng.choice(diag[dept[i]])),
            "patient": {"age": age, "gender": str(rng.choice(["F", "M"])),
                        "insurance": {"type": str(ins_type[i]),
                                      "provider": str(rng.choice(providers[ins_type[i]]))}},
            "length_of_stay_days": int(los[i]),
            "daily_cost": float(dcost[i]),
            "total_cost": float(total[i]),
            "readmitted_30d": bool(readm[i]),
        })
    truth = {
        "domain": "healthcare",
        "rows": len(records),
        "time_anomalies": [{"date": d.strftime("%Y-%m-%d"), "direction": "up",
                            "root_cause": {"column": "department", "value": "Emergency"}}
                           for d in pd.date_range("2024-01-08", "2024-01-14")],
        "relationship": {"target": "total_cost", "kind": "product", "inputs": ["length_of_stay_days", "daily_cost"]},
        "whatif": [{"column": "daily_cost", "pct": 10, "target": "total_cost", "expected_pct": 10.0, "tolerance": 0.5}],
    }
    return records, truth


# --------------------------------------------------------------------------- 4. logistics (; CSV, decimal comma)

def gen_logistics(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    n = 120_000
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    day_idx = np.sort(rng.integers(0, len(days), n))
    date = days.values[day_idx]
    carriers = np.array(["FastFreight", "BlueLine", "RoadRunner", "SkyCargo"])
    carrier = rng.choice(carriers, n, p=[0.3, 0.3, 0.25, 0.15])
    carrier_factor = {"FastFreight": 1.0, "BlueLine": 0.93, "RoadRunner": 0.88, "SkyCargo": 1.25}
    service = rng.choice(["Standard", "Express"], n, p=[0.7, 0.3])
    weight = np.round(rng.lognormal(2.6, 0.8, n), 1)
    distance = rng.integers(50, 2500, n)
    noise = rng.normal(1, 0.06, n)
    cost = np.round((15 + 0.9 * weight * distance / 100 * np.where(service == "Express", 1.6, 1.0)
                     * np.array([carrier_factor[c] for c in carrier])) * noise, 2)
    promised = np.ceil(distance / 600) + np.where(service == "Express", 1, 3)
    delivery = np.maximum(1, np.round(np.ceil(distance / 600) + np.where(service == "Express", 0.6, 2.4)
                                      + rng.normal(0, 0.9, n)))
    delay = (carrier == "FastFreight") & (date >= np.datetime64("2024-06-03")) & (date <= np.datetime64("2024-06-09"))
    delivery = delivery + np.where(delay, 4, 0)
    on_time = delivery <= promised
    dates = pd.to_datetime(date)
    date_str = dates.strftime("%d/%m/%Y").to_numpy(dtype=object)
    bad = rng.choice(n, 20, replace=False)
    date_str[bad] = [d.replace(d[-4:], "2031") for d in date_str[bad]]

    def comma(x: np.ndarray, decimals: int) -> list[str]:
        return [f"{v:.{decimals}f}".replace(".", ",") for v in x]

    df = pd.DataFrame({
        "shipment_id": [f"SHP{i:08d}" for i in range(1, n + 1)],
        "ship_date": date_str,
        "origin_hub": rng.choice(["Mumbai", "Delhi", "Chennai", "Kolkata", "Bengaluru", "Hyderabad"], n),
        "destination_zone": rng.choice(["Zone A", "Zone B", "Zone C", "Zone D", "Zone E"], n),
        "carrier": carrier,
        "service_level": service,
        "weight_kg": comma(weight, 1),
        "distance_km": distance,
        "freight_cost": comma(cost, 2),
        "promised_days": promised.astype(int),
        "delivery_days": delivery.astype(int),
        "on_time": np.where(on_time, "Yes", "No"),
    })
    truth = {
        "domain": "logistics",
        "rows": n,
        "time_anomalies": [{"date": d.strftime("%Y-%m-%d"), "direction": "up", "measure": "delivery_days",
                            "root_cause": {"column": "carrier", "value": "FastFreight"}}
                           for d in pd.date_range("2024-06-03", "2024-06-09")],
        "future_dates": 20,
        "whatif": [{"column": "weight_kg", "pct": 10, "target": "freight_cost", "expected_pct": 8.0,
                    "tolerance": 3.0}],
    }
    return df, truth


# --------------------------------------------------------------------------- 5. energy (JSON lines, hourly)

def gen_energy(rng: np.random.Generator) -> tuple[list[dict], dict]:
    hours = pd.date_range("2024-01-01 00:00", "2024-12-30 23:00", freq="h")
    sites = [f"SITE-{i:02d}" for i in range(1, 13)]
    types = ["Office", "Factory", "Retail", "Hospital"]
    site_type = {s: types[i % 4] for i, s in enumerate(sites)}
    site_region = {s: ("North" if i < 6 else "South") for i, s in enumerate(sites)}
    base = {"Office": 120, "Factory": 420, "Retail": 160, "Hospital": 300}
    h = hours.hour.values
    doy = hours.dayofyear.values
    dow = hours.dayofweek.values
    temp_base = 18 + 10 * np.sin(2 * np.pi * (doy - 110) / 365) + 5 * np.sin(2 * np.pi * (h - 9) / 24)
    heat = (hours >= "2024-07-20") & (hours < "2024-07-25")
    records = []
    for s in sites:
        typ = site_type[s]
        offset = 3 if site_region[s] == "South" else 0
        temp = np.round(temp_base + offset + 8 * heat + rng.normal(0, 1.2, len(hours)), 1)
        if typ == "Office":
            occ = np.where((dow < 5) & (h >= 8) & (h < 19), 85, 8)
        elif typ == "Factory":
            occ = np.where(h >= 6, 75, 40)
        elif typ == "Retail":
            occ = np.where((h >= 10) & (h < 21), 70, 5)
        else:
            occ = np.full(len(hours), 80)
        occ = np.clip(occ + rng.normal(0, 6, len(hours)), 0, 100).round(1)
        kwh = base[typ] * (0.4 + 0.6 * occ / 100) + 9 * np.maximum(0, temp - 22) + 6 * np.maximum(0, 15 - temp)
        kwh = kwh * rng.normal(1, 0.04, len(hours))
        if s == "SITE-07":
            fault = (hours >= "2024-08-14 10:00") & (hours <= "2024-08-14 15:00")
            kwh = np.where(fault, kwh * 5, kwh)
        kwh = np.round(kwh, 2)
        price = np.where((h >= 17) & (h < 21), 0.20, 0.12)
        cost = np.round(kwh * price, 2)
        for i in range(len(hours)):
            records.append({"timestamp": hours[i].strftime("%Y-%m-%d %H:%M:%S"), "site_id": s,
                            "building_type": typ, "region": site_region[s], "temperature_c": float(temp[i]),
                            "occupancy_pct": float(occ[i]), "kwh": float(kwh[i]), "price_per_kwh": float(price[i]),
                            "energy_cost": float(cost[i])})
    records.sort(key=lambda r: (r["timestamp"], r["site_id"]))
    truth = {
        "domain": "energy",
        "rows": len(records),
        "time_anomalies": [{"date": d.strftime("%Y-%m-%d"), "direction": "up"}
                           for d in pd.date_range("2024-07-20", "2024-07-24")]
                          + [{"date": "2024-08-14", "direction": "up", "root_cause": {"column": "site_id",
                                                                                       "value": "SITE-07"}}],
        "relationship": {"target": "energy_cost", "kind": "product", "inputs": ["kwh", "price_per_kwh"]},
        "row_anomalies": {"site_id": "SITE-07", "start": "2024-08-14 10:00:00", "end": "2024-08-14 15:00:00"},
        "whatif": [{"column": "kwh", "pct": 10, "target": "energy_cost", "expected_pct": 10.0, "tolerance": 0.5}],
    }
    return records, truth


# --------------------------------------------------------------------------- 6. blind (banking, awkward formats)

def gen_blind_banking(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    n = 110_000
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    day_idx = np.sort(rng.integers(0, len(days), n))
    channel = rng.choice(["Mobile", "Branch", "ATM", "Online"], n, p=[0.4, 0.15, 0.2, 0.25])
    mcc = rng.choice(["Groceries", "Travel", "Electronics", "Utilities", "Dining", "Fuel"], n)
    amount = np.round(rng.lognormal(7.2, 1.0, n), 2)
    fee = np.round(np.where(channel == "ATM", 20.0, np.where(channel == "Branch", 35.0, 0.0)) + amount * 0.002, 2)
    burst_day = int(np.where(days == pd.Timestamp("2024-09-21"))[0][0])
    fraud_p = np.where((day_idx == burst_day) & (channel == "Online"), 0.45, 0.004)
    fraud = rng.random(n) < fraud_p
    amount = np.where(fraud, np.round(amount * 6, 2), amount)
    net = np.round(amount - fee, 2)
    df = pd.DataFrame({
        "TransactionID": [f"TX{i:09d}" for i in range(1, n + 1)],
        "TxnDate": days[day_idx].strftime("%b %d, %Y"),
        "AccountType": rng.choice(["Savings", "Current", "Credit"], n, p=[0.5, 0.2, 0.3]),
        "Channel": channel,
        "MerchantCategory": mcc,
        "City": rng.choice(["Pune", "Jaipur", "Kochi", "Indore", "Lucknow", "Surat"], n),
        "Amount": [f"₹{v:,.2f}" for v in amount],
        "Fee": [f"₹{v:,.2f}" for v in fee],
        "NetAmount": [f"₹{v:,.2f}" for v in net],
        "IsFraud": np.where(fraud, "Y", "N"),
        "CustomerAge": rng.integers(18, 80, n),
    })
    truth = {
        "domain": "banking",
        "rows": n,
        "time_anomalies": [{"date": "2024-09-21", "direction": "up",
                            "root_cause": {"column": "channel", "value": "Online"}}],
        "relationship": {"target": "net_amount", "kind": "difference", "inputs": ["amount", "fee"]},
    }
    return df, truth


def main(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    df, truth = gen_retail(rng)
    df.to_csv(out / "retail_sales.csv", index=False)
    (out / "retail_sales.truth.json").write_text(json.dumps(truth, indent=2))
    print("retail_sales.csv", len(df))

    df, truth = gen_saas(rng)
    with pd.ExcelWriter(out / "saas_subscriptions.xlsx", engine="openpyxl") as writer:
        for year, part in df.groupby(df["Billing Month"].dt.year):
            part.to_excel(writer, sheet_name=str(year), index=False)
    (out / "saas_subscriptions.truth.json").write_text(json.dumps(truth, indent=2))
    print("saas_subscriptions.xlsx", len(df))

    records, truth = gen_hospital(rng)
    (out / "hospital_admissions.json").write_text(json.dumps(records))
    (out / "hospital_admissions.truth.json").write_text(json.dumps(truth, indent=2))
    print("hospital_admissions.json", len(records))

    df, truth = gen_logistics(rng)
    df.to_csv(out / "logistics_shipments.csv", index=False, sep=";")
    (out / "logistics_shipments.truth.json").write_text(json.dumps(truth, indent=2))
    print("logistics_shipments.csv", len(df))

    records, truth = gen_energy(rng)
    with open(out / "energy_consumption.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    (out / "energy_consumption.truth.json").write_text(json.dumps(truth, indent=2))
    print("energy_consumption.jsonl", len(records))

    blind = out.parent / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    df, truth = gen_blind_banking(np.random.default_rng(2024))
    df.to_csv(blind / "bank_transactions.csv", index=False, encoding="utf-8")
    (blind / "bank_transactions.truth.json").write_text(json.dumps(truth, indent=2))
    print("blind/bank_transactions.csv", len(df))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
