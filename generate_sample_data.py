"""Prefer real open CSV: run `python fetch_open_source_samples.py` from the portfolio root (UCI Computer Hardware)."""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "sample_data"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(
        "Recommended: from portfolio root run:\n"
        "  pip install -r requirements_open_data.txt\n"
        "  python fetch_open_source_samples.py\n"
        "That downloads `uci_computer_hardware_1990.csv` (attributed UCI data).\n"
    )
    toy = pd.DataFrame(
        {
            "part_code": ["FORMAT-TEST"],
            "note": ["Optional toy row — delete if using only UCI/client data"],
        }
    )
    try:
        toy.to_excel(OUT / "toy_bom_format_test.xlsx", index=False)
    except ImportError:
        toy.to_csv(OUT / "toy_bom_format_test.csv", index=False)
    print(f"Wrote optional format test under {OUT}")


if __name__ == "__main__":
    main()
