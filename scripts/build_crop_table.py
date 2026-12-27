"""Build data/crop_requirements.csv: EcoCrop climate and soil needs for the crops the field planner suggests.

Reads the full FAO EcoCrop database (data/raw/EcoCrop_DB.csv, from github.com/OpenCLIM/ecocrop)
and the crop list in src/agrismart/field/crop_list.py. Only needed after changing either one.
Usage: python scripts/build_crop_table.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from agrismart.config import CROP_TABLE_PATH, ECOCROP_DB  # noqa: E402
from agrismart.field.crop_list import CROPS  # noqa: E402

ECOCROP_COLUMNS = {
    "TMIN": "tmin", "TOPMN": "topmn", "TOPMX": "topmx", "TMAX": "tmax", "KTMP": "ktmp",
    "RMIN": "rmin", "ROPMN": "ropmn", "ROPMX": "ropmx", "RMAX": "rmax",
    "PHMIN": "phmin", "PHOPMN": "phopmn", "PHOPMX": "phopmx", "PHMAX": "phmax",
    "TEXT": "texture_best", "TEXTR": "texture_ok", "GMIN": "gmin", "GMAX": "gmax",
}


def build() -> pd.DataFrame:
    db = pd.read_csv(ECOCROP_DB, encoding="latin-1").set_index("ScientificName")
    rows = []
    for meta in CROPS:
        if meta.scientific_name not in db.index:
            raise SystemExit(f"{meta.scientific_name} is not in the EcoCrop database")
        eco = db.loc[meta.scientific_name]
        row = {"key": meta.key, "name": meta.name, "local_name": meta.local_name,
               "scientific_name": meta.scientific_name, "group": meta.group}
        row |= {new: eco[old] for old, new in ECOCROP_COLUMNS.items()}
        if meta.perennial:
            row["gmin"] = row["gmax"] = 365
        if meta.gmin is not None:
            row["gmin"] = meta.gmin
        if meta.gmax is not None:
            row["gmax"] = meta.gmax
        if meta.ktmp is not None:
            row["ktmp"] = meta.ktmp
        if not row["gmin"] or not row["gmax"] or pd.isna(row["gmin"]):
            raise SystemExit(f"{meta.name}: EcoCrop has no crop cycle; set gmin/gmax in crop_list.py")
        row |= {"perennial": meta.perennial, "needs_chill": meta.needs_chill, "paddy": meta.paddy,
                "kc_ini": meta.kc[0], "kc_mid": meta.kc[1], "kc_end": meta.kc[2]}
        rows.append(row)
    table = pd.DataFrame(rows)
    table[["gmin", "gmax"]] = table[["gmin", "gmax"]].astype(int)
    return table


if __name__ == "__main__":
    table = build()
    table.to_csv(CROP_TABLE_PATH, index=False)
    print(f"Wrote {len(table)} crops to {CROP_TABLE_PATH}")
