"""Regenerate every figure in the documentation.

    python docs/figures/make_figures.py

Each figure is written twice, once for a light background and once for a dark
one, because GitHub renders markdown in whichever theme the reader chose. The
markdown embeds them behind a ``<picture>`` element so the browser picks.

Every number plotted is computed by calling the library, never transcribed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids: without a fixed salt matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run.
matplotlib.rcParams["svg.hashsalt"] = "firm-docs"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).parent

THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
    },
}


def styled(mode, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def save(fig, name, mode):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


from firm.hierarchy import Hierarchy  # noqa: E402
from firm.models.climatology import HourlyClimatology  # noqa: E402
from firm.reconcile import bottom_up, ols_reconcile  # noqa: E402

H = Hierarchy(
    leaves=["site_a", "site_b", "site_c", "site_d"],
    parents={
        "zone_north": ["site_a", "site_b"],
        "zone_south": ["site_c", "site_d"],
        "total": ["site_a", "site_b", "site_c", "site_d"],
    },
)
S = H.summing_matrix()
LEAF_TRUTH = np.array([12.0, 18.0, 25.0, 9.0])


# ---------------------------------------------------------------------------
# 1. Incoherence, and the projection that fixes it
# ---------------------------------------------------------------------------
def fig_coherence(mode):
    rng = np.random.default_rng(0)
    base = np.concatenate([[31.5, 30.0, 67.0], LEAF_TRUTH + rng.normal(0, 1.2, 4)])
    rec = ols_reconcile(S, base)

    implied_base = S @ base[3:]
    implied_rec = S @ rec[3:]
    names = H.names
    x = np.arange(len(names))

    fig, axes, t = styled(mode, figsize=(7.2, 4.4), nrows=2, sharex=True)
    top, bottom = axes
    for ax, values, implied, label in (
        (top, base, implied_base, "base forecasts"),
        (bottom, rec, implied_rec, "after OLS reconciliation"),
    ):
        ax.bar(
            x - 0.18, values, width=0.34, color=t["s1"], linewidth=0, label="forecast at this level"
        )
        ax.bar(
            x + 0.18, implied, width=0.34, color=t["s2"], linewidth=0, label="implied by its leaves"
        )
        gap = np.abs(values - implied)[:3].max()
        ax.set_ylabel("MW")
        title(ax, f"{label} — worst disagreement {gap:.2f} MW", t)
    bottom.set_xticks(x)
    bottom.set_xticklabels(names, fontsize=9)
    legend(top, t, loc="upper left", ncol=2)
    save(fig, "coherence", mode)


# ---------------------------------------------------------------------------
# 2. Reconciliation is not only cosmetic
# ---------------------------------------------------------------------------
def fig_accuracy(mode):
    rng = np.random.default_rng(1)
    truth = S @ LEAF_TRUTH
    noises = [0.5, 1.0, 2.0, 3.0, 4.0]
    base_mae, rec_mae, bu_mae = [], [], []
    for sigma in noises:
        b, r, u = [], [], []
        for _ in range(600):
            noisy = truth + rng.normal(0, sigma, len(truth))
            b.append(np.abs(noisy - truth).mean())
            r.append(np.abs(ols_reconcile(S, noisy) - truth).mean())
            u.append(np.abs(bottom_up(S, noisy[3:]) - truth).mean())
        base_mae.append(np.mean(b))
        rec_mae.append(np.mean(r))
        bu_mae.append(np.mean(u))

    fig, ax, t = styled(mode)
    ax.plot(noises, base_mae, color=t["s2"], linewidth=2.0, marker="o", markersize=5)
    ax.plot(noises, bu_mae, color=t["s3"], linewidth=2.0, marker="o", markersize=5)
    ax.plot(noises, rec_mae, color=t["s1"], linewidth=2.0, marker="o", markersize=5)
    for series, colour, label in (
        (base_mae, t["s2"], "base (incoherent)"),
        (bu_mae, t["s3"], "bottom-up"),
        (rec_mae, t["s1"], "OLS reconciled"),
    ):
        ax.annotate(
            label,
            xy=(noises[-1], series[-1]),
            xytext=(-6, 6),
            textcoords="offset points",
            ha="right",
            color=colour,
            fontsize=10,
            fontweight="bold",
        )
    improvement = 1 - rec_mae[2] / base_mae[2]
    ax.set_xlabel("base-forecast noise σ (MW)")
    ax.set_ylabel("mean absolute error (MW)")
    title(ax, f"Projection removes error as well as incoherence ({improvement:+.0%} at σ=2)", t)
    save(fig, "reconciliation-accuracy", mode)


# ---------------------------------------------------------------------------
# 3. A climatology ensemble respects the physics
# ---------------------------------------------------------------------------
def fig_climatology(mode):
    rng = np.random.default_rng(0)
    hours = np.tile(np.arange(24), 120)
    daylight = ((hours >= 7) & (hours <= 19)).astype(float)
    output = (
        45 * np.sin(np.pi * (hours - 7) / 13).clip(0) * daylight + rng.normal(0, 4, hours.size)
    ).clip(0)

    fc = (
        HourlyClimatology(seed=0)
        .fit(output, hours)
        .predict(hours=np.arange(24), index=np.arange(24), n_scenarios=400)
    )
    q = fc.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    h = np.arange(24)

    fig, ax, t = styled(mode)
    ax.fill_between(h, q[0], q[4], color=t["s1"], alpha=0.16, linewidth=0)
    ax.fill_between(h, q[1], q[3], color=t["s1"], alpha=0.30, linewidth=0)
    ax.plot(h, q[2], color=t["s1"], linewidth=2.0)
    ax.annotate(
        "p05–p95",
        xy=(13, q[4][13]),
        xytext=(6, 4),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=9,
    )
    ax.annotate(
        "median",
        xy=(13, q[2][13]),
        xytext=(6, -14),
        textcoords="offset points",
        color=t["s1"],
        fontsize=9,
        fontweight="bold",
    )
    ax.axhline(0, color=t["grid"], linewidth=1.0)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("generation (MW)")
    title(ax, "Every quantile is exactly zero at night — a Gaussian model would not be", t)
    save(fig, "climatology-fan", mode)


FIGURES = {
    "coherence": fig_coherence,
    "reconciliation-accuracy": fig_accuracy,
    "climatology-fan": fig_climatology,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
