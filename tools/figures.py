"""Draw Figure 2 (possession) and Figure 3 (CLUTRR) from ``results/runs.csv``.

Every drawn point is the mean over an experiment's final seeds of its restricted
accuracy, and every band is one standard deviation across those seeds. Run from the
repository root::

    PYTHONPATH=src uv run --group figures python tools/figures.py

The figures are written to ``figures/`` as PDF and PNG.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import pyplot
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.ticker import MultipleLocator, NullLocator, ScalarFormatter

import tasks.clutrr
import tasks.possession
from experiments import results_io

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures"

# Paul Tol's bright qualitative scheme (https://sronpersonalpages.nl/~pault/), which
# stays distinguishable under colour-blindness. Each model also has its own marker.
BLUE, RED, GREEN, YELLOW, CYAN, PURPLE = (
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
    "#AA3377",
)
GREY = "#555555"
BAND_ALPHA = 0.2
REFERENCE_DASH = (0, (4, 3))
REFERENCE_WIDTH = 0.9
FOOTNOTE_SIZE = 7.3
LEGEND_SIZE = 7.0
SMALL_LABEL_SIZE = 7.5

WIDTH_INCHES = 3.9
PANEL_HEIGHT_INCHES = 1.9
KEY_HEIGHT_INCHES = 0.58
PERCENT = 100.0
SHOWN_ITEMS = (5, 100)
DEPTHS = (2, 5, 10, 20, 40)


class Curve(NamedTuple):
    """One drawn curve: its experiment, its learning rate, its cells, and its look."""

    experiment: str
    learning_rate: float
    training_names: bool
    label: str
    colour: str
    marker: str


# The text transformer is drawn on the cells with the training names, which it can answer with.
POSSESSION_CURVES = (
    Curve("possession/fhm", 5e-3, False, "FHM", BLUE, "o"),
    Curve("possession/text-transformer", 1e-4, True, "Transformer, text", RED, "s"),
    Curve("possession/event-transformer", 1e-4, False, "Transformer, events", PURPLE, "v"),
    Curve(
        "possession/event-transformer-randomized-positions",
        1e-4,
        False,
        "Transformer, randomized positions",
        GREEN,
        "P",
    ),
    Curve("possession/deltanet", 1e-3, False, "DeltaNet, 10⁻³", YELLOW, "D"),
    Curve("possession/deltanet", 3e-4, False, "DeltaNet, 3·10⁻⁴", CYAN, "^"),
)

# Each CLUTRR panel: its title, chance over its answers, and its two curves.
CLUTRR_PANELS = (
    (
        "Net generation count",
        1 / 5,
        (
            Curve("clutrr-count/fhm", 3e-3, False, "FHM", BLUE, "o"),
            Curve("clutrr-count/transformer", 1e-4, False, "Transformer, text", RED, "s"),
        ),
    ),
    (
        "Full label",
        1 / 20,
        (
            Curve("clutrr-label/fhm", 3e-3, False, "FHM", BLUE, "o"),
            Curve("clutrr-label/transformer", 3e-4, False, "Transformer, text", RED, "s"),
        ),
    ),
)


class Series(NamedTuple):
    """A curve's points: where it is drawn, its means, and its spreads across seeds."""

    xs: tuple[int, ...]
    means: tuple[float, ...]
    spreads: tuple[float, ...]


def depth_at(items: int, training_names: bool) -> Callable[[str], int | None]:
    """A possession cell's depth when it has ``items`` items and the wanted names, else None."""

    def parse(cell: str) -> int | None:
        if cell.endswith("-train") != training_names:
            return None
        depth, size = cell.removesuffix("-train").split("-")
        return int(depth[1:]) if int(size[1:]) == items else None

    return parse


def length_of(cell: str) -> int | None:
    """A CLUTRR cell's story length, or None for any other cell."""
    return int(cell.removeprefix("length")) if cell.startswith("length") else None


def aggregate(
    rows: Sequence[results_io.CellRow], curve: Curve, x_of: Callable[[str], int | None]
) -> Series:
    """The mean and spread across final seeds of a curve's restricted accuracy at each x."""
    values: dict[int, list[float]] = {}
    for row in rows:
        if (row.experiment, row.stage, row.metric) != (curve.experiment, "final", "restricted"):
            continue
        if row.learning_rate != curve.learning_rate:
            continue
        x = x_of(row.cell)
        if x is not None:
            values.setdefault(x, []).append(row.value)
    if not values:
        message = f"no final rows for {curve.experiment} at rate {curve.learning_rate:g}"
        raise ValueError(message)
    xs = tuple(sorted(values))
    means = tuple(statistics.mean(values[x]) for x in xs)
    spreads = tuple(statistics.stdev(values[x]) if len(values[x]) > 1 else 0.0 for x in xs)
    return Series(xs, means, spreads)


def apply_defaults() -> None:
    """Install the plotting defaults: serif type to match the paper, no top or right spine."""
    pyplot.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.5,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.5,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )


def draw_series(axes: Axes, curve: Curve, series: Series, label: str | None) -> None:
    """Draw one curve with its band."""
    axes.plot(
        series.xs,
        [mean * PERCENT for mean in series.means],
        color=curve.colour,
        marker=curve.marker,
        label=label,
        zorder=3 if curve.label == "FHM" else 2,
    )
    pairs = list(zip(series.means, series.spreads, strict=True))
    axes.fill_between(
        series.xs,
        [max(0.0, mean - spread) * PERCENT for mean, spread in pairs],
        [min(1.0, mean + spread) * PERCENT for mean, spread in pairs],
        color=curve.colour,
        alpha=BAND_ALPHA,
        linewidth=0,
        zorder=1,
    )


def footnote(figure: Figure, text: str, x_label: str) -> None:
    """Write the x-axis label and the note under a figure, reserving room for both."""
    height = float(figure.get_size_inches()[1])
    reserve = (text.count("\n") + 1) * FOOTNOTE_SIZE * 1.4 / 72.0 / height + 0.012
    figure.supxlabel(x_label, y=reserve + 0.004, va="bottom")
    reserve += 10.0 * 1.5 / 72.0 / height
    engine = figure.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(rect=(0.0, reserve, 1.0, 1.0 - reserve))
    figure.text(0.5, 0.006, text, ha="center", va="bottom", fontsize=FOOTNOTE_SIZE, color=GREY)


def percent_axis(axes: Axes, chance: float) -> None:
    """Scale an accuracy axis from 0 to 100% and mark chance with a dashed grey line."""
    axes.set_ylim(0.0, 104.0)
    axes.yaxis.set_major_locator(MultipleLocator(20))
    axes.yaxis.set_minor_locator(MultipleLocator(5))
    axes.axhline(
        chance * PERCENT, color=GREY, linestyle=REFERENCE_DASH, linewidth=REFERENCE_WIDTH, zorder=1
    )


def figure_possession(rows: Sequence[results_io.CellRow]) -> Figure:
    """Figure 2: possession accuracy against chain depth, at 5 and at 100 items."""
    figure = pyplot.figure(figsize=(WIDTH_INCHES, PANEL_HEIGHT_INCHES + 1.46))
    grid = figure.add_gridspec(2, 2, height_ratios=(KEY_HEIGHT_INCHES, PANEL_HEIGHT_INCHES))
    key = figure.add_subplot(grid[0, :])
    key.axis("off")
    left = figure.add_subplot(grid[1, 0])
    right = figure.add_subplot(grid[1, 1], sharey=left)
    right.tick_params(labelleft=False)
    for panel, items in zip((left, right), SHOWN_ITEMS, strict=True):
        for curve in POSSESSION_CURVES:
            series = aggregate(rows, curve, depth_at(items, curve.training_names))
            draw_series(panel, curve, series, curve.label if panel is left else None)
        panel.set_xscale("log")
        panel.set_xlim(DEPTHS[0] * 0.72, DEPTHS[-1] * 1.35)
        panel.set_xticks(DEPTHS)
        panel.xaxis.set_major_formatter(ScalarFormatter())
        panel.xaxis.set_minor_locator(NullLocator())
        percent_axis(panel, 1 / tasks.possession.STORY_PEOPLE)
        panel.set_title(f"{items} items", fontsize=SMALL_LABEL_SIZE)
    left.set_ylabel("Accuracy (%)")
    deepest = tasks.possession.TRAIN_DEPTH_RANGE[1]
    handles, labels = left.get_legend_handles_labels()
    key.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=LEGEND_SIZE,
        handlelength=1.4,
        columnspacing=1.0,
        labelspacing=0.75,
    )
    footnote(
        figure,
        f"Restricted readout. Trained at depths 1\u2013{deepest} with "
        f"up to\n{tasks.possession.TRAIN_DISTRACT_RANGE[1]} distractors; held-out names, except "
        "the text transformer's\non the training names it can answer with. "
        "Dashed grey: the four-person\nchance of 25%. Bands: ±1 s.d. across seeds.",
        "Chain depth (transfers)",
    )
    return figure


def figure_clutrr(rows: Sequence[results_io.CellRow]) -> Figure:
    """Figure 3: CLUTRR accuracy against story length, for the count and for the label."""
    figure, (left, right) = pyplot.subplots(
        1, 2, sharey=True, figsize=(WIDTH_INCHES, PANEL_HEIGHT_INCHES + 0.75)
    )
    for panel, (title, chance, curves) in zip((left, right), CLUTRR_PANELS, strict=True):
        lengths: set[int] = set()
        for curve in curves:
            series = aggregate(rows, curve, length_of)
            draw_series(panel, curve, series, curve.label if panel is left else None)
            lengths.update(series.xs)
        panel.set_xlim(min(lengths) - 0.35, max(lengths) + 0.35)
        panel.xaxis.set_major_locator(MultipleLocator(1))
        percent_axis(panel, chance)
        panel.set_title(title, fontsize=SMALL_LABEL_SIZE)
    left.set_ylabel("Accuracy (%)")
    handles, labels = left.get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside upper center", ncol=2, handlelength=1.6, columnspacing=1.0
    )
    shortest, longest = tasks.clutrr.CLUTRR_TRAIN_LENGTHS
    footnote(
        figure,
        f"Trained on {shortest}- and {longest}-fact stories. Bands: ±1 s.d. across seeds.\n"
        "Dashed grey: chance, 20% over five counts and 5% over twenty labels.",
        "Facts in the story",
    )
    return figure


def main() -> None:
    """Draw both figures from the results files."""
    apply_defaults()
    rows = results_io.ResultsStore(RESULTS).read_cells()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, draw in (("fig2_possession", figure_possession), ("fig3_clutrr", figure_clutrr)):
        figure = draw(rows)
        figure.savefig(OUTPUT / f"{name}.pdf")
        figure.savefig(OUTPUT / f"{name}.png", dpi=200)
        pyplot.close(figure)
        print(f"wrote {OUTPUT / name}.pdf and .png")


if __name__ == "__main__":
    main()
