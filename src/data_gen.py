"""Synthetic B2B supplier & trade directory dataset with realistic entity duplication noise.

Simulates merging records from trade exhibition lists, buyer spreadsheets, and web
directories (legal suffix drift, unit numbers, phone formatting, typos, and shared gmail).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


ROOT_NAMES = [
    "Apex Footwear", "Bay Tannery", "Bengal Leathercraft", "Delta Shoe Industries",
    "Eastern Hide Export", "Falcon Sourcing", "Greenline Footwear", "Heritage Leather",
    "Indus Sole Tech", "Jamuna Tannery", "Karnaphuli Footwear", "Lotus Leather Goods",
    "Meghna Shoe Works", "Northern Hide Corp", "Orient Last & Mould", "Padma Footwear",
    "Quality Upper Mills", "Royal Craft Tannery", "Savar Export Shoes", "Surma Leather",
    "Teesta Footwear", "United Sole Polymers", "Vanguard Sourcing", "Zenith Leatherware",
    "Chittagong Hide Co", "Dhaka Artisan Shoes", "Gazipur Stitch Works", "Narayanganj Tanners",
    "Ashulia Footwear", "Tongi Leather Mills", "Mirpur Shoe Factory", "Uttara Trade Links",
    "Banani Sourcing Hub", "Motijheel Export House", "Tejgaon Polymer Soles", "Dhamrai Tannery",
    "Hemayetpur Leather", "Sreepur Footwear", "Kaliakoir Shoe Tech", "Mymensingh Hide",
    "Rajshahi Silk & Leather", "Khulna Export Craft", "Sylhet Footwear Co", "Comilla Shoe Works",
    "Bogra Leather Hub", "Jessore Hide Traders", "Barisal Footwear", "Rangpur Tannery",
    "Narsingdi Textile & Upper", "Manikganj Leather", "Munshiganj Footwear", "Faridpur Hide Co",
    "Tangail Craft Shoes", "Pabna Export Tannery", "Kushtia Leather Works", "Feni Footwear",
    "Noakhali Shoe Export", "Cox Trade Sourcing", "Brahmanbaria Leather", "Dinajpur Footwear",
    "Global Step Sourcing", "Prime Walk Exports", "Metro Sole Industries", "Stride Tech BD",
    "Craftline Footwear", "EcoTan Leather", "Pacific Shoe Makers", "Atlas Hide & Skin",
    "Summit Footwear", "Crown Leather Export", "Horizon Shoe Mills", "Pioneer Tannery",
    "Sterling Footwear", "Vertex Sourcing", "Beacon Leathercraft", "Meridian Shoes",
    "Crescent Tannery", "Starlight Footwear", "Imperial Leather", "Continental Shoes",
    "Monarch Hide Export", "Titan Sole Tech", "Aurora Footwear", "Sovereign Leather",
    "Paramount Shoes", "Vortex Sourcing", "Noble Tannery", "Classic Walk BD",
    "Precision Footwear", "Emerald Leather", "Sapphire Shoe Works", "Onyx Hide Corp",
    "Amber Tannery", "Ivory Footwear", "Cobalt Sole Mills", "Crimson Leather",
    "Silverline Shoes", "Goldstar Tannery", "Bronze Craft BD", "Platinum Footwear",
]

CITIES = ["Dhaka", "Gazipur", "Savar", "Chattogram", "Narayanganj", "Hemayetpur", "Ashulia", "Tongi"]
SUFFIXES = ["Ltd.", "Limited", "Pvt. Ltd.", "(BD) Ltd.", "Co.", "Industries Ltd.", ""]


def _typo(s: str, rng: np.random.Generator) -> str:
    if len(s) < 6:
        return s
    i = int(rng.integers(2, len(s) - 2))
    op = rng.choice(["swap", "drop", "case"])
    if op == "swap":
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if op == "drop":
        return s[:i] + s[i + 1:]
    return s.upper()


def generate_directory_records(n_entities: int = 100, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    rec_id = 1

    for ent_idx in range(min(n_entities, len(ROOT_NAMES))):
        base_name = ROOT_NAMES[ent_idx]
        city = str(rng.choice(CITIES))
        slug = "".join(ch for ch in base_name.lower() if ch.isalnum())[:12]
        domain = f"{slug}.com.bd"
        phone_core = f"17{rng.integers(10000000, 99999999)}"
        n_dups = int(rng.choice([1, 2, 3, 4], p=[0.22, 0.38, 0.28, 0.12]))

        for d in range(n_dups):
            name = base_name
            if d > 0 and rng.random() < 0.35:
                name = _typo(name, rng)
            suf = str(rng.choice(SUFFIXES))
            full_name = f"{name} {suf}".strip()
            if d > 0 and rng.random() < 0.25:
                full_name += f" (Unit-{rng.integers(1, 4)})"

            # Messy phone formatting or missing
            if rng.random() < 0.18:
                phone = ""
            else:
                fmt = rng.choice(["+880", "880", "0", "dashed"])
                if fmt == "+880":
                    phone = f"+880{phone_core}"
                elif fmt == "880":
                    phone = f"880-{phone_core[:4]}-{phone_core[4:]}"
                elif fmt == "0":
                    phone = f"0{phone_core}"
                else:
                    phone = f"0{phone_core[:4]} {phone_core[4:]}"

            # Corporate domain vs free gmail
            if rng.random() < 0.30:
                email = f"sales.{slug[:6]}{rng.integers(1,9)}@gmail.com"
            else:
                prefix = rng.choice(["info", "export", "sales", "md", "sourcing"])
                email = f"{prefix}@{domain}"

            rows.append({
                "record_id": f"REC-{rec_id:04d}",
                "entity_id": f"ENT-{ent_idx + 1:03d}",
                "company_name": full_name,
                "city": city if rng.random() < 0.85 else "Dhaka",
                "phone": phone,
                "email": email,
                "source": str(rng.choice(["trade_fair_2025", "directory_web", "buyer_excel", "invoice_crm"])),
            })
            rec_id += 1

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df
