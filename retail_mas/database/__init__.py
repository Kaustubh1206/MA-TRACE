"""Load the synthetic fixture and prepare independent runtime copies."""

import json
from copy import deepcopy
from datetime import date
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "data" / "database" / "retail.json"


def load_fixture(path: Path = FIXTURE) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["orders"].keys() != data["payments"].keys():
        raise ValueError("Each order must have exactly one payment record.")
    for order_id, order in data["orders"].items():
        if order["customer_id"] not in data["customers"] or order["product_id"] not in data["products"]:
            raise ValueError(f"Unknown customer or product for {order_id}")
        payment = data["payments"][order_id]
        if not 0 <= payment["refunded_cents"] <= payment["paid_cents"] <= order["total_cents"]:
            raise ValueError(f"Invalid amounts for {order_id}")
        ordered = date.fromisoformat(order["ordered_on"])
        delivered = date.fromisoformat(order["delivered_on"]) if order["delivered_on"] else None
        if (order["status"] in {"delivered", "returned"}) != (delivered is not None):
            raise ValueError(f"Delivery date does not match the status of {order_id}")
        if delivered and delivered < ordered:
            raise ValueError(f"Delivery precedes order placement for {order_id}")
    return data


def fresh_database(baseline: dict | None = None) -> dict:
    db = deepcopy(load_fixture() if baseline is None else baseline)
    db["transactions"] = {}
    return db
