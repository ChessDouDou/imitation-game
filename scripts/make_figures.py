import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
STYLES = {
    "greedy": {"color": "#2a78d6", "marker": "o", "label": "greedy"},
    "temperature": {"color": "#eb6834", "marker": "s", "label": "sampling (T=1)"},
}
PAPER_MOVE_MATCH = {"allie-medium": 55.7}


def elo_columns(df: pd.DataFrame, prefix: str = "") -> list[tuple[int, str]]:
    cols = [c for c in df.columns if c.startswith(f"{prefix}elo_") and c[len(prefix) + 4 :].isdigit()]
    return sorted((int(c[len(prefix) + 4 :]), c) for c in cols)


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)


def calibration_figure(df: pd.DataFrame, out: Path, prefix: str = "") -> None:
    cols = elo_columns(df, prefix)
    ks = [k for k, _ in cols]
    human = df[df["config"] == "human"]
    configs = [c for c in df["config"].unique() if c != "human"]

    fig, axes = plt.subplots(1, len(configs), figsize=(3.2 * len(configs), 3.2), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, config in zip(axes[0], configs):
        style_axes(ax)
        ax.plot(ks, ks, color=AXIS, linewidth=1, linestyle=":", label="target (implied = k)")
        if not human.empty:
            ax.plot(ks, [human.iloc[0][c] for _, c in cols], color=MUTED, linewidth=2, label="humans (noise floor)")
        for _, row in df[df["config"] == config].iterrows():
            style = STYLES[row["strategy"]]
            ax.plot(
                ks,
                [row[c] for _, c in cols],
                color=style["color"],
                marker=style["marker"],
                markersize=5,
                linewidth=2,
                markeredgecolor=SURFACE,
                label=style["label"],
            )
        ax.set_xticks(ks[::2])
        ax.set_title(config, color=INK, fontsize=10)
        ax.set_xlabel("target rating k", color=INK_2, fontsize=9)
    axes[0][0].set_ylabel("implied Elo", color=INK_2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, facecolor=SURFACE)
    fig.savefig(out.with_suffix(".png"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def replication_table(results: Path, out: Path) -> None:
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Model & Paper & Ours & Positions \\", r"\midrule"]
    for name in ("allie-small", "allie-medium"):
        path = results / f"{name.replace('-', '_')}_movematch.csv"
        if not path.exists():
            continue
        row = pd.read_csv(path).set_index("bin").loc["all"]
        paper = f"{PAPER_MOVE_MATCH[name]:.1f}" if name in PAPER_MOVE_MATCH else "--"
        lines.append(f"{name} & {paper} & {100 * row['move_match']:.2f} & {int(row['n_positions']):,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build report figures and tables from results/ CSVs.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--calibration_csv", default="results/rq1_calibration.csv")
    parser.add_argument("--out_dir", default="results/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    replication_table(Path(args.results), out_dir / "replication_table.tex")
    print(f"wrote {out_dir / 'replication_table.tex'}")

    calib = Path(args.calibration_csv)
    if calib.exists():
        df = pd.read_csv(calib)
        calibration_figure(df, out_dir / "calibration.pdf")
        calibration_figure(df, out_dir / "calibration_blunder.pdf", prefix="blunder_")
        print(f"wrote {out_dir / 'calibration.pdf'} and calibration_blunder.pdf")


if __name__ == "__main__":
    main()
