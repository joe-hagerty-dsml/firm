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


from filt import crps_ensemble  # noqa: E402

from firm.calibration import (  # noqa: E402
    crps_decomposition,
    pit_histogram,
    pit_shape,
)
from firm.hierarchy import Hierarchy  # noqa: E402
from firm.models.analog import AnalogEnsemble  # noqa: E402
from firm.models.climatology import HourlyClimatology  # noqa: E402
from firm.probabilistic import probabilistic_study  # noqa: E402
from firm.reconcile import METHODS, bottom_up, ols_reconcile, shrink_covariance  # noqa: E402
from firm.simulate import simulate_fleet  # noqa: E402
from firm.study import reconciliation_study  # noqa: E402

# One simulated fleet, shared by every figure that needs one, so the numbers in
# the documentation all describe the same experiment.
FLEET = dict(n_zones=3, sites_per_zone=4, periods=24 * 90)
METHOD_LABEL = {
    "bottom_up": "bottom-up",
    "ols": "OLS",
    "wls_struct": "WLS-struct",
    "wls_var": "WLS-var",
    "mint_shrink": "MinT",
}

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
    for series, shade, label in (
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
            color=shade,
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


# ---------------------------------------------------------------------------
# 4. The ladder, level by level, out of sample
# ---------------------------------------------------------------------------
def fig_ladder(mode):
    sim = simulate_fleet(seed=0, **FLEET)
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base)
    levels = sorted(study.base.by_level, reverse=True)
    labels = [f"level {lv}" if lv else "sites" for lv in levels]

    fig, ax, t = styled(mode, figsize=(7.6, 4.3))
    x = np.arange(len(levels))
    width = 0.15
    series = [("base", study.base)] + [(m, study.scores[m]) for m in METHODS]
    shades = [t["ink2"], t["s3"], t["s1"], "#9b8ec4", "#c9a227", t["s2"]]

    for i, ((name, score), shade) in enumerate(zip(series, shades, strict=True)):
        heights = [score.by_level[lv].rmse for lv in levels]
        ax.bar(
            x + (i - 2.5) * width,
            heights,
            width=width,
            color=shade,
            linewidth=0,
            label=METHOD_LABEL.get(name, name),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("out-of-sample RMSE (MW)")
    skill = study.scores["mint_shrink"].skill_vs_base
    top_bu = study.scores["bottom_up"].by_level[levels[0]].rmse
    top_base = study.base.by_level[levels[0]].rmse
    title(
        ax,
        f"MinT {skill:+.0%} against base; bottom-up is {top_bu / top_base:.1f}x worse at the top",
        t,
    )
    legend(ax, t, loc="upper right", ncol=3)
    save(fig, "reconciliation-ladder", mode)


# ---------------------------------------------------------------------------
# 5. Every method is right somewhere
# ---------------------------------------------------------------------------
def fig_regime(mode):
    """Skill against the base forecast as the aggregate models get worse.

    The x axis is how much of each aggregate's error is its own rather than
    inherited from its sites. At the left the aggregate models are the
    informative ones and discarding them is catastrophic; at the right they
    are noise and bottom-up is the best method on the board.
    """
    shares = np.array([0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.96, 0.99])
    curves = {m: [] for m in METHODS}
    for share in shares:
        sim = simulate_fleet(seed=0, aggregate_error_share=float(share), **FLEET)
        scores = reconciliation_study(sim.hierarchy, sim.truth, sim.base).scores
        for m in METHODS:
            curves[m].append(100 * scores[m].skill_vs_base)

    fig, ax, t = styled(mode, figsize=(7.4, 4.3))
    shades = {
        "bottom_up": t["s3"],
        "ols": t["s1"],
        "wls_struct": "#9b8ec4",
        "wls_var": "#c9a227",
        "mint_shrink": t["s2"],
    }
    for m in METHODS:
        ax.plot(
            shares,
            curves[m],
            color=shades[m],
            linewidth=2.0,
            marker="o",
            markersize=4,
            label=METHOD_LABEL[m],
        )
    ax.axhline(0, color=t["ink2"], linewidth=1.0, linestyle=":")

    # Interpolate the zero crossing rather than reporting the first grid point
    # past it - the grid is coarse and the rounded number ends up in the title.
    bu = np.array(curves["bottom_up"])
    above = int(np.argmax(bu > 0))
    crossing = np.interp(0.0, [bu[above - 1], bu[above]], [shares[above - 1], shares[above]])

    ax.set_xlabel("share of aggregate error that is the aggregate model's own")
    ax.set_ylabel("RMSE skill against base (%)")
    title(ax, f"Bottom-up stops being harmful past a share of about {crossing:.2f}", t)
    legend(ax, t, loc="upper left", ncol=2)
    save(fig, "reconciliation-regimes", mode)


# ---------------------------------------------------------------------------
# 6. What shrinkage does, and when
# ---------------------------------------------------------------------------
def fig_shrinkage(mode):
    rng = np.random.default_rng(0)
    sizes = np.array([6, 10, 16, 25, 40, 70, 120, 250, 600, 1500])
    n_series, n_reps = 12, 25

    independent, correlated = [], []
    for T in sizes:
        a, b = [], []
        for _ in range(n_reps):
            a.append(shrink_covariance(rng.standard_normal((int(T), n_series)))[1])
            common = rng.standard_normal((int(T), 1))
            corr = 0.7 * common + np.sqrt(1 - 0.7**2) * rng.standard_normal((int(T), n_series))
            b.append(shrink_covariance(corr)[1])
        independent.append(np.mean(a))
        correlated.append(np.mean(b))

    fig, ax, t = styled(mode)
    ax.semilogx(sizes, independent, color=t["s2"], linewidth=2.0, marker="o", markersize=5)
    ax.semilogx(sizes, correlated, color=t["s1"], linewidth=2.0, marker="o", markersize=5)
    for series, shade, label, idx, dy in (
        (independent, t["s2"], "independent errors - discarded entirely", 3, -22),
        (correlated, t["s1"], "correlated errors (rho = 0.7) - kept once measurable", 5, 18),
    ):
        ax.annotate(
            label,
            xy=(sizes[idx], series[idx]),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            color=shade,
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("residual observations used to estimate the covariance")
    ax.set_ylabel("estimated shrinkage intensity")
    title(
        ax,
        "Shrinkage keeps correlations it can measure and discards the rest",
        t,
    )
    save(fig, "shrinkage-intensity", mode)


# ---------------------------------------------------------------------------
# 7. Four PIT histograms, four diagnoses
# ---------------------------------------------------------------------------
def fig_pit(mode):
    rng = np.random.default_rng(0)
    n, m = 4000, 51
    latent = rng.normal(0.0, 1.0, n)
    observed = latent + rng.normal(0.0, 1.0, n)
    cases = {
        "calibrated": latent[None, :] + rng.normal(0.0, 1.0, (m, n)),
        "overconfident": latent[None, :] + rng.normal(0.0, 0.35, (m, n)),
        "underconfident": latent[None, :] + rng.normal(0.0, 2.5, (m, n)),
        "biased": latent[None, :] - 1.1 + rng.normal(0.0, 1.0, (m, n)),
    }

    fig, axes, t = styled(mode, figsize=(7.6, 4.6), nrows=2, ncols=2)
    for ax, (name, ensemble) in zip(axes.ravel(), cases.items(), strict=True):
        hist = pit_histogram(ensemble, observed, bins=12)
        centers = 0.5 * (hist["edges"][:-1] + hist["edges"][1:])
        good = name == "calibrated"
        ax.bar(
            centers,
            100 * hist["frequency"],
            width=1 / 12 * 0.9,
            color=t["s1"] if good else t["s2"],
            linewidth=0,
        )
        ax.axhline(100 / 12, color=t["ink"], linewidth=1.2, linestyle="--")
        ax.set_ylim(0, 1.12 * max(27.0, 100 * hist["frequency"].max()))
        ax.set_xticks([0, 0.5, 1.0])
        verdict = pit_shape(hist).split(" (")[0].split(":")[0]
        title(ax, f"{name} -> {verdict}", t)
        if ax in axes[:, 0]:
            ax.set_ylabel("share of cases (%)")
    for ax in axes[1, :]:
        ax.set_xlabel("probability integral transform")
    save(fig, "pit-histograms", mode)


# ---------------------------------------------------------------------------
# 8. Where the score goes
# ---------------------------------------------------------------------------
def fig_decomposition(mode):
    rng = np.random.default_rng(1)
    n, m = 4000, 51
    latent = rng.normal(0.0, 1.0, n)
    observed = latent + rng.normal(0.0, 1.0, n)
    cases = {
        "climatology": np.tile(rng.permutation(observed)[:m][:, None], (1, n)),
        "biased": latent[None, :] - 1.1 + rng.normal(0.0, 1.0, (m, n)),
        "overconfident": latent[None, :] + rng.normal(0.0, 0.35, (m, n)),
        "calibrated": latent[None, :] + rng.normal(0.0, 1.0, (m, n)),
    }
    decomposed = {k: crps_decomposition(v, observed) for k, v in cases.items()}

    fig, ax, t = styled(mode, figsize=(7.4, 4.0))
    y = np.arange(len(cases))
    reliability = [d.reliability for d in decomposed.values()]
    potential = [d.potential_crps for d in decomposed.values()]
    ax.barh(y, potential, color=t["s1"], linewidth=0, label="potential CRPS (needs a better model)")
    ax.barh(
        y,
        reliability,
        left=potential,
        color=t["s2"],
        linewidth=0,
        label="reliability (removable by recalibration)",
    )
    for i, d in enumerate(decomposed.values()):
        ax.annotate(
            f"{d.crps:.2f}  skill {d.skill:+.2f}",
            xy=(d.crps, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=t["ink2"],
            fontsize=9,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(list(cases), fontsize=9)
    ax.set_xlim(0, max(d.crps for d in decomposed.values()) * 1.35)
    ax.set_xlabel("CRPS")
    ax.grid(False, axis="y")
    title(ax, "The orange part is free to remove; the blue part is not", t)
    legend(ax, t, loc="upper center", bbox_to_anchor=(0.55, -0.16), ncol=2)
    save(fig, "crps-decomposition", mode)


# ---------------------------------------------------------------------------
# 9. The analog ensemble widens where the physics is steep
# ---------------------------------------------------------------------------
def fig_analog(mode):
    rng = np.random.default_rng(0)
    n = 24 * 220
    hours = np.arange(n) % 24
    latent = np.empty(n)
    v = 0.0
    for i in range(n):
        v = 0.93 * v + np.sqrt(1 - 0.93**2) * rng.standard_normal()
        latent[i] = v
    speed = 9.0 + 3.0 * latent + 0.8 * np.sin(2 * np.pi * hours / 24)
    power = np.where(speed < 3.0, 0.0, 150.0 / (1.0 + np.exp(-(speed - 9.0) / 1.8)))
    forecast_speed = speed + 0.9 * rng.standard_normal(n)

    cut = 24 * 180
    held_out = np.zeros(n, dtype=bool)
    held_out[cut:] = True
    model = AnalogEnsemble(n_members=40, window=1).fit(forecast_speed[:, None], power, hours)

    window = slice(cut, cut + 96)
    fc = model.predict(forecast_speed[window, None], hours[window], exclude=held_out)
    q = np.quantile(fc.values, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    h = np.arange(96)

    # The whole held-out window, for the width-against-output relationship -
    # 96 hours is too few points to show a shape rather than noise.
    whole = slice(cut, n)
    fc_all = model.predict(forecast_speed[whole, None], hours[whole], exclude=held_out)
    q_all = np.quantile(fc_all.values, [0.05, 0.5, 0.95], axis=0)
    width_all = q_all[2] - q_all[0]

    fig, axes, t = styled(mode, figsize=(7.6, 5.4), nrows=2, height_ratios=[2, 1.5])
    ax, ax2 = axes
    ax.fill_between(h, q[0], q[4], color=t["s1"], alpha=0.16, linewidth=0, label="p05-p95")
    ax.fill_between(h, q[1], q[3], color=t["s1"], alpha=0.32, linewidth=0, label="p25-p75")
    ax.plot(h, q[2], color=t["s1"], linewidth=1.8, label="median")
    ax.plot(h, power[window], color=t["ink"], linewidth=1.6, label="observed")
    ax.set_ylabel("generation (MW)")
    ax.set_xlabel("hour of the held-out window")
    ax.set_ylim(top=1.28 * float(max(q[4].max(), power[window].max())))
    crps = crps_ensemble(power[window], fc.values)
    title(ax, f"Analog ensemble, 40 members, held out - CRPS {crps:.1f} MW", t)
    legend(ax, t, loc="upper left", ncol=4)

    # Bin the width by forecast level so the inverted-U is visible rather than
    # asserted: narrow when the turbine is off, narrow when it is at rated,
    # widest in the steep middle of the power curve.
    edges = np.linspace(0.0, 150.0, 16)
    centers = 0.5 * (edges[:-1] + edges[1:])
    binned = np.array(
        [
            width_all[(q_all[1] >= lo) & (q_all[1] < hi)].mean()
            if ((q_all[1] >= lo) & (q_all[1] < hi)).sum() > 10
            else np.nan
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    ax2.scatter(q_all[1], width_all, s=4, color=t["s1"], alpha=0.12, linewidth=0)
    ax2.plot(centers, binned, color=t["s2"], linewidth=2.2, marker="o", markersize=4)
    ax2.set_xlabel("median forecast (MW)")
    ax2.set_ylabel("p05-p95 width (MW)")
    peak = centers[int(np.nanargmax(binned))]
    title(
        ax2,
        f"Widest near {peak:.0f} MW, the steep part of the curve; narrow at both ends",
        t,
    )
    save(fig, "analog-ensemble", mode)


# ---------------------------------------------------------------------------
# 10. Quantiles do not add up
# ---------------------------------------------------------------------------
def fig_quantile_additivity(mode):
    """Adding quantiles is the same as assuming the sites all peak together.

    The sum of per-site quantiles equals the quantile of the sum *only* under
    comonotonicity - perfect rank dependence. Re-coupling the draws so the
    sites are comonotonic reproduces the summed-quantile curve exactly, which
    is the proof rather than an illustration of it.
    """
    sim = simulate_fleet(seed=0, **FLEET)
    hier = sim.hierarchy
    fit, test = sim.split(0.7)
    ens = sim.base_ensembles(500, fit=fit, target=test, seed=1)

    top = hier.index_of(hier.names[0])
    leaves = ens[:, :, -hier.n_leaves :]
    weights = hier.summing_matrix()[top]
    levels = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])

    # Comonotonic re-coupling: sort each site's draws independently, so draw k
    # is the kth smallest everywhere and the sites peak in lockstep.
    comonotonic = np.sort(leaves, axis=0)

    summed_q = np.array([np.quantile(leaves, lv, axis=0).dot(weights).mean() for lv in levels])
    joint_q = np.array([np.quantile(leaves @ weights, lv, axis=0).mean() for lv in levels])
    comono_q = np.array([np.quantile(comonotonic @ weights, lv, axis=0).mean() for lv in levels])

    # Which one is right: how often does the realized fleet output actually
    # exceed each claimed p90?
    realized = sim.truth[test, top]
    p90_joint = np.quantile(leaves @ weights, 0.90, axis=0)
    p90_summed = np.quantile(leaves, 0.90, axis=0) @ weights
    exceed_joint = 100 * float((realized > p90_joint).mean())
    exceed_summed = 100 * float((realized > p90_summed).mean())

    fig, ax, t = styled(mode, figsize=(7.6, 4.4))
    ax.plot(
        100 * levels,
        summed_q,
        color=t["s2"],
        linewidth=2.2,
        marker="o",
        markersize=5,
        label="sum of the sites' quantiles",
    )
    ax.plot(
        100 * levels,
        comono_q,
        color=t["ink"],
        linewidth=1.4,
        linestyle="--",
        label="quantile of the sum, sites forced to peak together",
    )
    ax.plot(
        100 * levels,
        joint_q,
        color=t["s1"],
        linewidth=2.2,
        marker="o",
        markersize=5,
        label="quantile of the sum, actual dependence",
    )
    ax.set_xlabel("quantile of fleet output (%)")
    ax.set_ylabel("MW")
    title(
        ax,
        f"Adding quantiles assumes perfect dependence: it overstates p99 by "
        f"{summed_q[-1] / joint_q[-1] - 1:.0%}",
        t,
    )
    ax.annotate(
        f"realized output exceeds the claimed p90 in {exceed_joint:.1f}% of hours (joint)\n"
        f"against {exceed_summed:.1f}% (summed); nominal is 10%. The joint interval is\n"
        f"mildly overconfident - the summed one is not a p90 at all.",
        xy=(0.03, 0.93),
        xycoords="axes fraction",
        va="top",
        color=t["ink2"],
        fontsize=9,
    )
    legend(ax, t, loc="lower right")
    save(fig, "quantile-additivity", mode)


# ---------------------------------------------------------------------------
# 11. Sharpness bought honestly, and not
# ---------------------------------------------------------------------------
def fig_sharpness(mode):
    sim = simulate_fleet(seed=0, **FLEET)
    fit, test = sim.split(0.7)
    ens = sim.base_ensembles(300, fit=fit, target=test, seed=2)
    study = probabilistic_study(sim.hierarchy, sim.truth[test], ens, sim.residuals[fit])
    top = sim.hierarchy.depth

    points = {"base": study.base[top]}
    points.update({m: study.scores[m][top] for m in METHODS})
    shades = {
        "base": t_lookup(mode, "ink2"),
        "bottom_up": t_lookup(mode, "s3"),
        "ols": t_lookup(mode, "s1"),
        "wls_struct": "#9b8ec4",
        "wls_var": "#c9a227",
        "mint_shrink": t_lookup(mode, "s2"),
    }

    fig, ax, t = styled(mode, figsize=(7.4, 4.4))
    ax.axvline(80.0, color=t["ink"], linewidth=1.2, linestyle="--")
    for name, score in points.items():
        ax.scatter(
            100 * score.coverage_80,
            score.width_80,
            s=90,
            color=shades[name],
            zorder=3,
            linewidth=0,
        )
        ax.annotate(
            METHOD_LABEL.get(name, name),
            xy=(100 * score.coverage_80, score.width_80),
            xytext=(8, 4),
            textcoords="offset points",
            color=shades[name],
            fontsize=9,
            fontweight="bold",
        )
    ax.annotate(
        "nominal 80%",
        xy=(80.0, 0.02),
        xycoords=("data", "axes fraction"),
        xytext=(6, 0),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_xlabel("empirical coverage of the nominal 80% interval (%)")
    ax.set_ylabel("mean interval width at the fleet total (MW)")

    # State the winner from the data: narrowest interval among those that do
    # not undershoot nominal coverage. Anything to the left of the line bought
    # its sharpness by covering less often, which is not an improvement.
    honest = {k: v for k, v in points.items() if v.coverage_80 >= 0.80}
    best = min(honest, key=lambda k: honest[k].width_80)
    shrink = 1 - honest[best].width_80 / points["base"].width_80
    title(
        ax,
        f"{METHOD_LABEL.get(best, best)} is {shrink:.0%} narrower than the base forecast "
        f"without dropping below nominal",
        t,
    )
    save(fig, "sharpness-calibration", mode)


def t_lookup(mode, key):
    return THEME[mode][key]


FIGURES = {
    "coherence": fig_coherence,
    "reconciliation-accuracy": fig_accuracy,
    "climatology-fan": fig_climatology,
    "reconciliation-ladder": fig_ladder,
    "reconciliation-regimes": fig_regime,
    "shrinkage-intensity": fig_shrinkage,
    "pit-histograms": fig_pit,
    "crps-decomposition": fig_decomposition,
    "analog-ensemble": fig_analog,
    "quantile-additivity": fig_quantile_additivity,
    "sharpness-calibration": fig_sharpness,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
