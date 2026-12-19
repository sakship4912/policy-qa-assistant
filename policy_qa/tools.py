"""The one tool the model may call: look up an annual premium in premiums.csv.

The CSV is illustrative sample data, not a real insurer's rate card.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

GET_PREMIUM_SCHEMA = {
    "name": "get_premium",
    "description": (
        "Look up the annual premium in INR for a policy type, the insured person's age "
        "and the sum insured in lakh. Use this for any question about price, cost or premium."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "policy_type": {
                "type": "string",
                "enum": ["health", "term_life", "personal_accident"],
                "description": "Type of policy",
            },
            "age": {"type": "integer", "description": "Age of the insured person in years"},
            "sum_insured_lakh": {
                "type": "integer",
                "description": "Sum insured in lakh rupees, e.g. 10 for 10 lakh",
            },
        },
        "required": ["policy_type", "age", "sum_insured_lakh"],
    },
}


class ToolError(ValueError):
    pass


def _band(age: int) -> str:
    for lo, hi in ((18, 25), (26, 35), (36, 45), (46, 60)):
        if lo <= age <= hi:
            return f"{lo}-{hi}"
    raise ToolError(f"age {age} is outside the rate table (18-60)")


class PremiumTable:
    def __init__(self, csv_path: Path) -> None:
        with open(csv_path, newline="") as f:
            self.rows = list(csv.DictReader(f))

    def get_premium(self, policy_type: str, age: int, sum_insured_lakh: int) -> dict:
        age, si = int(age), int(sum_insured_lakh)
        band = _band(age)
        options = sorted(
            {int(r["sum_insured_lakh"]) for r in self.rows if r["policy_type"] == policy_type}
        )
        if not options:
            raise ToolError(f"unknown policy_type {policy_type!r}")
        for r in self.rows:
            if (r["policy_type"], r["age_band"], int(r["sum_insured_lakh"])) == (
                policy_type, band, si
            ):
                return {
                    "policy_type": policy_type, "age_band": band, "sum_insured_lakh": si,
                    "annual_premium_inr": int(r["annual_premium_inr"]),
                    "source": "premiums.csv (illustrative sample rates)",
                }
        raise ToolError(
            f"no rate for {si} lakh {policy_type}; available sums insured: {options}"
        )


def make_registry(table: PremiumTable) -> dict[str, Callable[..., dict]]:
    return {"get_premium": table.get_premium}
