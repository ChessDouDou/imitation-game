import importlib.util
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_roundrobin", ROOT / "scripts/run_roundrobin.py")
run_roundrobin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_roundrobin)


def test_method_labels() -> None:
    label = run_roundrobin.method_label
    assert label({"model": "allie-small", "temperature": 0}) == "greedy"
    assert label({"model": "allie-small", "temperature": 1.0}) == "temperature"
    assert label({"model": "allie-small", "schedule": "x.csv"}) == "schedule"
    assert label({"grpo_config": "g.yaml", "temperature": 1.0}) == "grpo"
    assert label({"grpo_config": "g.yaml", "schedule": "x.csv"}) == "grpo+schedule"


def test_method_configs_point_at_existing_files_and_bins() -> None:
    for path in ("configs/roundrobin_methods.yaml", "configs/roundrobin_methods_medium.yaml"):
        cfg = yaml.safe_load((ROOT / path).read_text())
        names = [b["name"] for b in cfg["bots"]]
        assert len(names) == len(set(names)) == 16
        for bot in cfg["bots"]:
            for key in ("schedule", "grpo_config"):
                if key in bot:
                    assert (ROOT / bot[key]).exists()
            if "schedule" in bot:
                assert bot["k"] in set(pd.read_csv(ROOT / bot["schedule"])["k"])
