import argparse
import json
import shutil
from pathlib import Path

import chess
import pandas as pd

MODELS = ("small", "medium")
OPENING_PLIES = 6
BOT_FIELDS = ["bot", "k", "method", "temperature", "shift", "rating", "ci_lo", "ci_hi"]
PAGE = Path(__file__).resolve().parent / "demo" / "index.html"


def load_games(results: Path, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    stem = results / f"roundrobin-methods-{model}"
    return pd.read_csv(f"{stem}_games.csv"), pd.read_csv(f"{stem}_ratings.csv")


def head_to_head(games: pd.DataFrame) -> pd.DataFrame:
    as_white = pd.DataFrame({"a": games["white"], "b": games["black"], "score": games["result"]})
    as_black = pd.DataFrame({"a": games["black"], "b": games["white"], "score": 1 - games["result"]})
    rows = pd.concat([as_white, as_black])
    rows["wins"] = (rows["score"] == 1).astype(int)
    rows["draws"] = (rows["score"] == 0.5).astype(int)
    rows["losses"] = (rows["score"] == 0).astype(int)
    out = rows.groupby(["a", "b"], as_index=False)[["wins", "draws", "losses", "score"]].sum()
    return out.rename(columns={"score": "points"})


def expected_score(gap: float) -> float:
    return 1 / (1 + 10 ** (-gap / 400))


def final_placement(moves_uci: str) -> str:
    board = chess.Board()
    for move in moves_uci.split():
        board.push_uci(move)
    return board.board_fen()


def demo_json(games: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    bots = ratings[BOT_FIELDS].rename(columns={"bot": "name"})
    index = {name: i for i, name in enumerate(bots["name"])}
    rows = [
        [index[g.white], index[g.black], float(g.result), g.moves_uci, final_placement(g.moves_uci)]
        for g in games.itertuples()
    ]
    return {"opening_plies": OPENING_PLIES, "bots": bots.to_dict(orient="records"), "games": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the demo page (bot match replays) from round-robin results.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    results, out_dir = Path(args.results), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        if not (results / f"roundrobin-methods-{model}_games.csv").exists():
            continue
        data = demo_json(*load_games(results, model))
        path = out_dir / f"games-{model}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(f"wrote {path} ({len(data['games'])} games, {len(data['bots'])} bots)")
    shutil.copy(PAGE, out_dir / "index.html")
    print(f"wrote {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
