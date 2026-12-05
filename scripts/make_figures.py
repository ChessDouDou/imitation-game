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
    "schedule": {"color": "#1baf7a", "marker": "^", "label": "per-bin tau(k), g(k)"},
    "grpo": {"color": "#eda100", "marker": "D", "label": "GRPO (T=1)"},
    "grpo+schedule": {"color": "#e87ba4", "marker": "v", "label": "GRPO + tau(k), g(k)"},
    "grpo-exact+schedule": {"color": "#e87ba4", "marker": "P", "label": "GRPO (exact) + tau(k), g(k)"},
}
BASELINE = {"color": "#eb6834", "marker": "s", "label": "base model, sampling (T=1)", "linestyle": "--", "alpha": 0.55}
NAMES = {"allie-small": "Allie-small", "allie-medium": "Allie-medium", "maia2-blitz": "Maia-2"}
DISPLAY = NAMES | {f"grpo-{m}": f"{n} + GRPO" for m, n in NAMES.items()} | {"grpo-allie-small-exact": "Allie-small + GRPO (exact)"}
MARKER_AREA = 40
PAPER_MOVE_MATCH = {"allie-medium": 55.7}
PANEL_IN = 3.2
PANEL_ASPECT = 1.0
PNG_DPI = 200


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


def new_figure(n_panels: int, sharey: bool = True):
    fig, axes = plt.subplots(1, n_panels, figsize=(PANEL_IN * n_panels, PANEL_IN * PANEL_ASPECT), sharey=sharey, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes[0]:
        style_axes(ax)
    return fig, axes[0]


def plot_series(ax, ks, values, style: dict) -> None:
    ax.plot(
        ks, values, color=style["color"], marker=style["marker"], markersize=5, linewidth=2,
        markeredgecolor=SURFACE, label=style["label"], linestyle=style.get("linestyle", "-"), alpha=style.get("alpha", 1),
    )


def plot_band(ax, ks, row: pd.Series, color: str) -> None:
    lo, hi = [f"ci_lo_elo_{k}" for k in ks], [f"ci_hi_elo_{k}" for k in ks]
    if all(c in row.index and pd.notna(row[c]) for c in lo + hi):
        ax.fill_between(ks, [row[c] for c in lo], [row[c] for c in hi], color=color, alpha=0.15, linewidth=0)


def plot_reference(ax, ks, human: pd.Series | None, cols) -> None:
    ax.plot(ks, ks, color=AXIS, linewidth=1, linestyle=":", label="target (implied = k)")
    if human is not None:
        plot_band(ax, ks, human, MUTED)
        ax.plot(ks, [human[c] for _, c in cols], color=MUTED, linewidth=2, label="humans (noise floor)")


def label_panel(ax, title: str, ks, ylabel: str | None = None) -> None:
    ax.set_xticks(list(ks) if len(ks) <= 5 else list(ks)[::2])
    ax.set_title(DISPLAY.get(title, title), color=INK, fontsize=10)
    ax.set_xlabel("target rating k", color=INK_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def save(fig, axes, out: Path, max_ncol: int | None = None) -> None:
    handles, labels = {}, []
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    labels = list(handles)
    ncol = min(len(labels), 2 * len(axes), int(fig.get_figwidth() / 1.6)) if len(axes) > 1 else 2
    if max_ncol is not None:
        ncol = min(ncol, max_ncol)
    rows = -(-len(labels) // ncol)
    fig.legend([handles[l] for l in labels], labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0.07 * rows, 1, 1))
    fig.savefig(out, facecolor=SURFACE, metadata={"CreationDate": None})
    fig.savefig(out.with_suffix(".png"), dpi=PNG_DPI, facecolor=SURFACE)
    plt.close(fig)


def schedule_method(name: str) -> str:
    """Method of an RQ2 schedule run, named after the model or GRPO config it searched on."""
    if not name.startswith("grpo-"):
        return "schedule"
    return "grpo-exact+schedule" if name.endswith("-exact") else "grpo+schedule"


def human_row(df: pd.DataFrame) -> pd.Series | None:
    human = df[df["config"] == "human"]
    return None if human.empty else human.iloc[0]


def calibration_figure(df: pd.DataFrame, out: Path, prefix: str = "", baseline: pd.DataFrame | None = None) -> None:
    """With baseline rows, each grpo-<model> panel also shows <model>'s own line for comparison."""
    if prefix:
        df = df.drop(columns=[c for c in df.columns if c.startswith("ci_")])
    cols = elo_columns(df, prefix)
    ks = [k for k, _ in cols]
    configs = [c for c in df["config"].unique() if c != "human"]
    fig, axes = new_figure(len(configs))
    for ax, config in zip(axes, configs):
        plot_reference(ax, ks, human_row(df), cols)
        if baseline is not None:
            for _, row in baseline[baseline["config"] == config.removeprefix("grpo-")].iterrows():
                plot_series(ax, ks, [row[c] for _, c in cols], BASELINE)
        for _, row in df[df["config"] == config].iterrows():
            plot_band(ax, ks, row, STYLES[row["strategy"]]["color"])
            plot_series(ax, ks, [row[c] for _, c in cols], STYLES[row["strategy"]])
        label_panel(ax, config, ks, "implied Elo" if ax is axes[0] else None)
    save(fig, axes, out)


def rq2_figure(rq1: pd.DataFrame, rq2: dict[str, pd.DataFrame], out: Path) -> None:
    cols = elo_columns(rq1)
    ks = [k for k, _ in cols]
    fig, axes = new_figure(len(rq2))
    for ax, (model, sched) in zip(axes, rq2.items()):
        plot_reference(ax, ks, human_row(rq1), cols)
        for _, row in rq1[rq1["config"] == model].iterrows():
            plot_band(ax, ks, row, STYLES[row["strategy"]]["color"])
            plot_series(ax, ks, [row[c] for _, c in cols], STYLES[row["strategy"]])
        sched = sched.sort_values("k")
        plot_series(ax, sched["k"], sched["implied_elo_sampled"], STYLES[schedule_method(model)])
        label_panel(ax, model, ks, "implied Elo (test)" if ax is axes[0] else None)
    save(fig, axes, out)


def schedule_figure(rq2: dict[str, pd.DataFrame], out: Path) -> None:
    fig, axes = new_figure(2, sharey=False)
    styles = list(STYLES.values())
    for (model, sched), style in zip(rq2.items(), styles):
        sched = sched.sort_values("k")
        for ax, col in zip(axes, ("tau", "shift")):
            plot_series(ax, sched["k"], sched[col], {**style, "label": DISPLAY.get(model, model)})
    ks = sorted(next(iter(rq2.values()))["k"])
    label_panel(axes[0], "chosen temperature tau(k)", ks, "tau (0 = greedy)")
    label_panel(axes[1], "chosen Elo shift g(k)", ks, "shift (Elo)")
    axes[1].axhline(0, color=AXIS, linewidth=1)
    save(fig, axes, out)


def roundrobin_figure(ratings: pd.DataFrame, out: Path) -> None:
    fig, axes = new_figure(1)
    ax = axes[0]
    ks = sorted(ratings["k"].unique())
    ax.plot(ks, ks, color=AXIS, linewidth=1, linestyle=":", label="target (rating = k)")
    if "method" not in ratings:
        ratings = ratings.assign(method=["greedy" if t == 0 else "temperature" for t in ratings["temperature"]])
    for method in [m for m in STYLES if m in set(ratings["method"])]:
        group = ratings[ratings["method"] == method].sort_values("k")
        if "ci_lo" in group:
            ax.fill_between(group["k"], group["ci_lo"], group["ci_hi"], color=STYLES[method]["color"], alpha=0.15, linewidth=0)
        plot_series(ax, group["k"], group["rating"], STYLES[method])
    label_panel(ax, "bot round-robin (Bradley-Terry)", ks, "relative rating")
    save(fig, axes, out)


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


def fmt(value: float, digits: int = 0) -> str:
    return "--" if pd.isna(value) else f"{value:.{digits}f}"


def results_table(frames: list[pd.DataFrame], rq2: dict[str, pd.DataFrame], out: Path) -> None:
    """One row per method: calibration error (mean loss and blunder rate), move-match, ms/move."""
    labels = {"greedy": "greedy", "temperature": "T=1"}
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Cal.\ error & Cal.\ error (blunders) & Move-match (\%) & ms/move \\",
        r"\midrule",
    ]
    seen_human = False
    for df in frames:
        for _, row in df.iterrows():
            if row["config"] == "human":
                if seen_human:
                    continue
                seen_human = True
                name = "Humans (noise floor)"
            else:
                name = f"{row['config']} {labels[row['strategy']]}"
            lines.append(
                f"{name} & {fmt(row['cal_error'])} & {fmt(row['blunder_cal_error'])} & "
                f"{fmt(100 * row['move_match'], 1)} & {fmt(row.get('ms_per_move'), 2)} \\\\"
            )
    for model, sched in rq2.items():
        cal = (sched["implied_elo_sampled"] - sched["k"]).abs().mean()
        lines.append(f"{model} per-bin tau(k), g(k) & {fmt(cal)} & -- & {fmt(100 * sched['move_match_sampled'].mean(), 1)} & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def seed_summary(rq3: pd.DataFrame) -> pd.DataFrame:
    """GRPO rows grouped across seeds (configs named <base>-seed<n>): mean and sd of calibration
    error and of the top bin's implied Elo."""
    rows = rq3[rq3["config"].str.startswith("grpo")].assign(base=lambda d: d["config"].str.replace(r"-seed\d+$", "", regex=True))
    top = elo_columns(rows)[-1][1]
    out = rows.groupby(["base", "strategy"]).agg(
        n_seeds=("config", "nunique"),
        cal_error=("cal_error", "mean"),
        cal_error_sd=("cal_error", "std"),
        top_elo=(top, "mean"),
        top_elo_sd=(top, "std"),
    )
    return out.reset_index()


def seed_table(summary: pd.DataFrame, out: Path) -> None:
    labels = {"greedy": "greedy", "temperature": "T=1"}
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"GRPO run & Seeds & Cal.\ error & Top-bin Elo \\", r"\midrule"]
    for _, row in summary.iterrows():
        sd = lambda col: "" if row["n_seeds"] < 2 else f" $\\pm$ {fmt(row[col + '_sd'])}"
        lines.append(
            f"{row['base']} {labels[row['strategy']]} & {row['n_seeds']} & {fmt(row['cal_error'])}{sd('cal_error')} & "
            f"{fmt(row['top_elo'])}{sd('top_elo')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def roundrobin_table(ratings: pd.DataFrame, out: Path) -> None:
    """Bradley-Terry rating [95% interval] per method (rows) and target k (columns)."""
    ks = sorted(ratings["k"].unique())
    methods = [m for m in STYLES if m in set(ratings["method"])]
    lines = [r"\begin{tabular}{l" + "c" * len(ks) + "}", r"\toprule", "Bot & " + " & ".join(f"$k={k}$" for k in ks) + r" \\", r"\midrule"]
    for method in methods:
        by_k = ratings[ratings["method"] == method].set_index("k")
        cells = [
            f"{by_k.loc[k, 'rating']:.0f} [{by_k.loc[k, 'ci_lo']:.0f}, {by_k.loc[k, 'ci_hi']:.0f}]" if k in by_k.index else "--"
            for k in ks
        ]
        label = STYLES[method]["label"].replace("tau(k), g(k)", r"$\tau(k), g(k)$")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def tradeoff_points(rq1: pd.DataFrame, rq3: pd.DataFrame | None, rq2: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Calibration error (expected loss for schedules, as in the RQ2 selection) against move-match
    of the moves actually played, one point per model and method on the test split. GRPO points are
    the mean over its seeds, with the seed sd."""
    points = []
    for _, row in rq1[rq1["config"] != "human"].iterrows():
        points.append((row["config"], row["strategy"], row["cal_error"], row["move_match"]))
    if rq3 is not None:
        runs = rq3[rq3["strategy"] == "temperature"].assign(base=lambda d: d["config"].str.replace(r"-seed\d+$", "", regex=True))
        for base, group in runs[runs["base"].isin("grpo-" + rq1["config"])].groupby("base", sort=False):
            points.append((base.removeprefix("grpo-"), "grpo", group["cal_error"].mean(), group["move_match"].mean(),
                           len(group), group["cal_error"].std(), group["move_match"].std()))
    for name, sched in rq2.items():
        model = name.removeprefix("grpo-").removesuffix("-exact")
        points.append((model, schedule_method(name), (sched["implied_elo"] - sched["k"]).abs().mean(), sched["move_match_sampled"].mean()))
    columns = ["model", "method", "cal_error", "move_match", "n_seeds", "cal_error_sd", "move_match_sd"]
    return pd.DataFrame([p + (float("nan"),) * (len(columns) - len(p)) for p in points], columns=columns)


def tradeoff_figure(points: pd.DataFrame, noise_floor: float | None, out: Path) -> None:
    models = list(dict.fromkeys(points["model"]))
    fig, axes = new_figure(len(models))
    for ax, model in zip(axes, models):
        if noise_floor is not None:
            ax.axvline(noise_floor, color=MUTED, linewidth=1, linestyle="--", label="noise floor")
        for method in [m for m in STYLES if m in set(points["method"])]:
            p = points[(points["model"] == model) & (points["method"] == method)]
            if p.empty:
                continue
            style = STYLES[method]
            label = style["label"]
            if method == "grpo" and p["n_seeds"].max() > 1:
                label += f", mean of {int(p['n_seeds'].max())} seeds"
                ax.errorbar(
                    p["cal_error"], 100 * p["move_match"], xerr=p["cal_error_sd"], yerr=100 * p["move_match_sd"],
                    fmt="none", ecolor=style["color"], elinewidth=1.2, capsize=3, zorder=2,
                )
            ax.scatter(
                p["cal_error"], 100 * p["move_match"], color=style["color"], marker=style["marker"], s=MARKER_AREA,
                edgecolors=SURFACE, linewidths=1, label=label, zorder=3,
            )
        ax.set_xlim(left=0)
        ax.set_title(DISPLAY.get(model, model), color=INK, fontsize=10)
        ax.set_xlabel("calibration error (Elo)", color=INK_2, fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("move-match (%)", color=INK_2, fontsize=9)
    save(fig, axes, out, max_ncol=4)


HARDWARE = {"mps": "Apple M5 (MPS)"}
RUN_COLORS = {"seed 0": "#2a78d6", "seed 1": "#eb6834", "seed 2": "#1baf7a", "exact, seed 0": "#eda100"}


def grpo_run(config: str) -> tuple[str, str]:
    """grpo-allie-small-seed1 -> (allie-small, seed 1); grpo-allie-small-exact -> (allie-small, exact, seed 0)."""
    name = config.removeprefix("grpo-")
    model, _, seed = name.partition("-seed")
    if model.endswith("-exact"):
        return model.removesuffix("-exact"), "exact, seed 0"
    return model, f"seed {seed or 0}"


def timing_rows(results: Path) -> pd.DataFrame:
    """Wall time and hardware of every logged run, as each script recorded them."""
    rows = []
    for path in sorted(results.glob("*_movematch.csv")):
        d = pd.read_csv(path).iloc[0]
        rows.append(("move-match replication", path.stem.removesuffix("_movematch"), d["hardware"], d["wall_time_s"], f"{d['n_games']} games"))
    sweep = results / "global_sweep_dev.csv"
    if sweep.exists():
        d = pd.read_csv(sweep)
        rows.append(("global sweep (dev)", d["config"].iloc[0], d["hardware"].iloc[0], d["wall_time_s"].sum(), f"{len(d)} settings"))
    for name in ("rq1_calibration", "rq3_calibration", "rq3_seeds"):
        path = results / f"{name}.csv"
        if path.exists():
            for _, d in pd.read_csv(path).dropna(subset=["wall_time_s"]).iterrows():
                rows.append(("test eval", f"{d['config']} {d['strategy']}", d["hardware"], d["wall_time_s"], f"{d['n_positions']} positions"))
    for path in sorted(results.glob("rq2_test_*.csv")):
        d = pd.read_csv(path)
        rows.append(("per-bin search (dev grid, then test)", d["model"].iloc[0], d["hardware"].iloc[0], d["wall_time_s"].iloc[0], f"{len(d)} bins"))
    for path in sorted(results.glob("grpo-*_log.csv")):
        log = pd.read_csv(path)
        best = int(log.loc[log["human_kl"].idxmin(), "step"])
        rows.append(("GRPO training", log["config"].iloc[0], log["hardware"].iloc[0], log["wall_time_s"].iloc[0], f"{log['step'].max()} steps, best val KL at {best}"))
    for path in sorted(results.glob("*_ratings.csv")):
        d = pd.read_csv(path)
        rows.append(("round-robin", d["config"].iloc[0], d["hardware"].iloc[0], d["wall_time_s"].iloc[0], f"{d['n_games'].iloc[0]} games, {len(d)} bots"))
    out = pd.DataFrame(rows, columns=["stage", "run", "hardware", "wall_time_s", "detail"])
    return out.assign(hardware=out["hardware"].replace(HARDWARE))


def timing_table(rows: pd.DataFrame, out: Path) -> None:
    lines = [r"\begin{tabular}{lllrl}", r"\toprule", r"Stage & Run & Hardware & Minutes & Detail \\", r"\midrule"]
    for _, row in rows.iterrows():
        lines.append(f"{row['stage']} & {row['run']} & {row['hardware']} & {row['wall_time_s'] / 60:.1f} & {row['detail']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def convergence_figure(logs: dict[str, pd.DataFrame], out: Path) -> None:
    """Validation KL(q_k || p_k) over GRPO steps, one panel per model, one line per run; the dot
    marks the kept checkpoint (lowest validation KL)."""
    runs = {config: grpo_run(config) for config in logs}
    models = list(dict.fromkeys(model for model, _ in runs.values()))
    fig, axes = new_figure(len(models))
    for ax, model in zip(axes, models):
        for config, (run_model, run) in sorted(runs.items(), key=lambda item: item[1][1]):
            if run_model != model:
                continue
            log, color = logs[config], RUN_COLORS[run]
            ax.plot(log["step"], log["human_kl"], color=color, linewidth=2, label=run)
            best = log.loc[log["human_kl"].idxmin()]
            ax.scatter([best["step"]], [best["human_kl"]], color=color, s=40, edgecolors=SURFACE, linewidths=1, zorder=3)
        ax.set_title(DISPLAY.get(model, model), color=INK, fontsize=10)
        ax.set_xlabel("GRPO step", color=INK_2, fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel(r"validation KL($q_k \| p_k$)", color=INK_2, fontsize=9)
    axes[0].set_ylim(bottom=0)
    save(fig, axes, out)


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

    results = Path(args.results)
    calib = Path(args.calibration_csv)
    rq1 = pd.read_csv(calib) if calib.exists() else None
    if rq1 is not None:
        calibration_figure(rq1, out_dir / "calibration.pdf")
        calibration_figure(rq1, out_dir / "calibration_blunder.pdf", prefix="blunder_")
        print(f"wrote {out_dir / 'calibration.pdf'} and calibration_blunder.pdf")

    rq3 = results / "rq3_calibration.csv"
    if rq3.exists():
        calibration_figure(pd.read_csv(rq3), out_dir / "rq3_calibration.pdf")
        seeds = seed_summary(pd.concat([pd.read_csv(p) for p in sorted(results.glob("rq3*.csv"))], ignore_index=True))
        seeds.to_csv(out_dir / "grpo_seeds.csv", index=False)
        seed_table(seeds, out_dir / "grpo_seeds.tex")
        print(f"wrote {out_dir / 'rq3_calibration.pdf'}, grpo_seeds.csv, grpo_seeds.tex")

    rq2 = {p.stem.removeprefix("rq2_test_"): pd.read_csv(p) for p in sorted(results.glob("rq2_test_*.csv"))}
    if rq2:
        schedule_figure(rq2, out_dir / "rq2_schedule.pdf")
        print(f"wrote {out_dir / 'rq2_schedule.pdf'}")
        if rq1 is not None:
            rq2_figure(rq1, rq2, out_dir / "rq2_calibration.pdf")
            print(f"wrote {out_dir / 'rq2_calibration.pdf'}")

    for path in sorted(results.glob("*_ratings.csv")):
        ratings = pd.read_csv(path)
        roundrobin_figure(ratings, out_dir / f"{path.stem}.pdf")
        print(f"wrote {out_dir / path.stem}.pdf")
        if "ci_lo" in ratings:
            roundrobin_table(ratings, out_dir / f"{path.stem}.tex")
            print(f"wrote {out_dir / path.stem}.tex")

    if rq1 is not None:
        grpo_runs = [pd.read_csv(p) for p in sorted(results.glob("rq3*.csv"))]
        points = tradeoff_points(rq1, pd.concat(grpo_runs, ignore_index=True) if grpo_runs else None, rq2)
        points.to_csv(out_dir / "tradeoff.csv", index=False)
        human = human_row(rq1)
        tradeoff_figure(points, None if human is None else human["cal_error"], out_dir / "tradeoff.pdf")
        print(f"wrote {out_dir / 'tradeoff.pdf'} and tradeoff.csv")

    logs = {p.stem.removesuffix("_log"): pd.read_csv(p) for p in sorted(results.glob("grpo-*_log.csv"))}
    if logs:
        convergence_figure(logs, out_dir / "grpo_convergence.pdf")
        print(f"wrote {out_dir / 'grpo_convergence.pdf'}")

    timing = timing_rows(results)
    timing.to_csv(out_dir / "timing.csv", index=False)
    timing_table(timing, out_dir / "timing.tex")
    print(f"wrote {out_dir / 'timing.csv'} and timing.tex")

    frames = [pd.read_csv(p) for p in (calib, rq3) if p.exists()]
    if frames or rq2:
        results_table(frames, rq2, out_dir / "results_table.tex")
        print(f"wrote {out_dir / 'results_table.tex'}")


if __name__ == "__main__":
    main()
