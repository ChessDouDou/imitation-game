import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
make_figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_figures)


def rq3_row(config: str, strategy: str, cal: float, top: float) -> dict:
    return {"config": config, "strategy": strategy, "cal_error": cal, "elo_1100": 1000.0, "elo_2500": top}


def test_seed_summary_groups_seeds_under_their_base_config() -> None:
    rq3 = pd.DataFrame(
        [
            rq3_row("human", "human", 65, 2440),
            rq3_row("grpo-allie-medium", "temperature", 110, 2200),
            rq3_row("grpo-allie-medium-seed1", "temperature", 120, 2300),
            rq3_row("grpo-allie-medium-seed2", "temperature", 130, 2250),
            rq3_row("grpo-allie-small-exact", "temperature", 130, 2211),
        ]
    )
    out = make_figures.seed_summary(rq3).set_index("base")
    assert list(out.index) == ["grpo-allie-medium", "grpo-allie-small-exact"]
    medium = out.loc["grpo-allie-medium"]
    assert medium["n_seeds"] == 3
    assert medium["cal_error"] == pytest.approx(120)
    assert medium["cal_error_sd"] == pytest.approx(10)
    assert medium["top_elo"] == pytest.approx(2250)
    assert out.loc["grpo-allie-small-exact", "n_seeds"] == 1


def test_roundrobin_table_marks_missing_targets(tmp_path: Path) -> None:
    ratings = pd.DataFrame(
        [
            {"method": "greedy", "k": 1100, "rating": 1771.4, "ci_lo": 1700.2, "ci_hi": 1840.6},
            {"method": "greedy", "k": 2300, "rating": 1919.0, "ci_lo": 1850.0, "ci_hi": 1990.0},
            {"method": "grpo", "k": 2300, "rating": 1800.0, "ci_lo": 1750.0, "ci_hi": 1850.0},
        ]
    )
    make_figures.roundrobin_table(ratings, tmp_path / "t.tex")
    text = (tmp_path / "t.tex").read_text()
    assert "greedy & 1771 [1700, 1841] & 1919 [1850, 1990]" in text
    assert "GRPO (T=1) & -- & 1800 [1750, 1850]" in text


def test_tradeoff_points_take_one_point_per_model_and_method() -> None:
    rq1 = pd.DataFrame(
        [
            {"config": "human", "strategy": "human", "cal_error": 65.0, "move_match": float("nan")},
            {"config": "allie-small", "strategy": "greedy", "cal_error": 394.0, "move_match": 0.54},
            {"config": "allie-small", "strategy": "temperature", "cal_error": 177.0, "move_match": 0.42},
        ]
    )
    rq3 = pd.DataFrame(
        [
            {"config": "grpo-allie-small", "strategy": "greedy", "cal_error": 380.0, "move_match": 0.55},
            {"config": "grpo-allie-small", "strategy": "temperature", "cal_error": 154.0, "move_match": 0.44},
            {"config": "grpo-allie-small-seed1", "strategy": "temperature", "cal_error": 134.0, "move_match": 0.46},
            {"config": "grpo-allie-small-exact", "strategy": "temperature", "cal_error": 130.0, "move_match": 0.44},
        ]
    )
    sched = pd.DataFrame({"k": [1100, 2500], "implied_elo": [1150.0, 2400.0], "move_match_sampled": [0.4, 0.5]})
    points = make_figures.tradeoff_points(rq1, rq3, {"allie-small": sched, "grpo-allie-small-exact": sched})
    got = {(r.model, r.method): (r.cal_error, r.move_match) for r in points.itertuples()}
    assert got == {
        ("allie-small", "greedy"): (394.0, 0.54),
        ("allie-small", "temperature"): (177.0, 0.42),
        ("allie-small", "grpo"): (pytest.approx(144.0), pytest.approx(0.45)),
        ("allie-small", "schedule"): (75.0, 0.45),
        ("allie-small", "grpo-exact+schedule"): (75.0, 0.45),
    }
    grpo = points.set_index("method").loc["grpo"]
    assert grpo["n_seeds"] == 2
    assert grpo["cal_error_sd"] == pytest.approx(14.142, abs=1e-3)
    medium = make_figures.tradeoff_points(rq1.replace("allie-small", "allie-medium"), None, {"grpo-allie-medium": sched})
    assert "grpo+schedule" in set(medium["method"])


def test_grpo_run_names_model_and_seed() -> None:
    assert make_figures.grpo_run("grpo-allie-medium") == ("allie-medium", "seed 0")
    assert make_figures.grpo_run("grpo-allie-small-seed2") == ("allie-small", "seed 2")
    assert make_figures.grpo_run("grpo-allie-small-exact") == ("allie-small", "exact, seed 0")


def test_timing_rows_report_wall_time_hardware_and_kept_step(tmp_path: Path) -> None:
    pd.DataFrame(
        {"step": [0, 100, 200], "human_kl": [0.02, 0.01, 0.015], "config": "grpo-allie-small-seed1",
         "hardware": "NVIDIA A100-SXM4-40GB", "wall_time_s": 326.0}
    ).to_csv(tmp_path / "grpo-allie-small-seed1_log.csv", index=False)
    pd.DataFrame(
        {"config": ["human", "allie-small"], "strategy": ["human", "greedy"], "hardware": [None, "mps"],
         "wall_time_s": [None, 203.0], "n_positions": [20000, 20000]}
    ).to_csv(tmp_path / "rq1_calibration.csv", index=False)
    rows = make_figures.timing_rows(tmp_path).set_index("stage")
    assert len(rows) == 2
    grpo = rows.loc["GRPO training"]
    assert grpo["hardware"] == "NVIDIA A100-SXM4-40GB"
    assert grpo["detail"] == "200 steps, best val KL at 100"
    test = rows.loc["test eval"]
    assert (test["run"], test["hardware"], test["wall_time_s"]) == ("allie-small greedy", "Apple M5 (MPS)", 203.0)
