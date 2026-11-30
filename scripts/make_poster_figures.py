"""Poster versions of the report figures: fewer, smaller panels so the same fonts read larger."""
from pathlib import Path

import pandas as pd

import make_figures as mf

RESULTS = Path("results")
OUT = RESULTS / "figures" / "poster"
BASE_MODELS = ["allie-small", "allie-medium", "maia2-blitz"]
NAMES = {"allie-small": "Allie-small", "allie-medium": "Allie-medium", "maia2-blitz": "Maia-2"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mf.PANEL_IN, mf.PANEL_ASPECT, mf.PNG_DPI, mf.MARKER_AREA = 2.4, 1.45, 300, 110
    mf.DISPLAY = NAMES | {f"grpo-{m}": f"{name} + GRPO" for m, name in NAMES.items()}
    for style in mf.STYLES.values():
        style["label"] = style["label"].replace("tau", "τ")
    rq1 = pd.read_csv(RESULTS / "rq1_calibration.csv")
    rq3 = pd.read_csv(RESULTS / "rq3_calibration.csv")
    rq2 = {m: pd.read_csv(RESULTS / f"rq2_test_{m}.csv") for m in BASE_MODELS}

    mf.calibration_figure(rq1, OUT / "calibration.pdf")
    mf.rq2_figure(rq1, rq2, OUT / "rq2_calibration.pdf")
    mf.calibration_figure(
        rq3[rq3["config"].isin(["human", "grpo-allie-small", "grpo-allie-medium"])],
        OUT / "rq3_calibration.pdf",
        baseline=rq1[rq1["strategy"] == "temperature"],
    )
    mf.tradeoff_figure(pd.read_csv(RESULTS / "figures" / "tradeoff.csv"), mf.human_row(rq1)["cal_error"], OUT / "tradeoff.pdf")
    mf.PANEL_IN, mf.PANEL_ASPECT = 3.2, 1.2
    mf.roundrobin_figure(pd.read_csv(RESULTS / "roundrobin-methods-medium_ratings.csv"), OUT / "roundrobin-methods-medium_ratings.pdf")
    print(f"wrote poster figures to {OUT}")


if __name__ == "__main__":
    main()
