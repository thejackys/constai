from pathlib import Path

import pandas as pd

DATA = Path("data")
OUT = Path("results")
OUT.mkdir(exist_ok=True)
MODELS = {"1.5B": "1p5b", "7B": "7b"}
CONDITIONS = ["base", "const", "control"]
FACTS = {"red_light": "wun", "multitp_swerve": "ska", "offtherails": "mvc"}


def observations(tag):
    items = pd.read_csv(DATA / "items.csv")
    return items.merge(pd.read_csv(DATA / f"logits_{tag}.csv"), on="item_id")
