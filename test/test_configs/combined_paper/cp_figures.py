"""Figures of the combined paper (called by cp_results.make_all). One consistent style for every figure:

  * colour by training method (colour-blind safe, Okabe & Ito): parallel persistent = blue, homogeneous persistent =
    green, FSSTS-LSTM = orange, MTS-LSTM = purple; a model without state carry = the same hue, lighter, dashed,
    open markers;
  * two-column width (7.2 in), sans-serif text of 7-9 pt, open frames, outward ticks, frameless legends, bold panel
    letters; every figure as PNG (400 dpi) and PDF (fonts embedded);
  * every panel says what is plotted, over which basins, and what the bands or bars are.
A figure whose results do not exist yet is skipped.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cp_setup as S

BLUE, SKY, NAVY = "#0072B2", "#56B4E9", "#003C66"
GREEN, MINT = "#009E73", "#7ED3B7"
ORANGE, PURPLE, VERMILION, GREY = "#E69F00", "#CC79A7", "#D55E00", "#6E6E6E"

STYLE = {
    "parallel": {"color": BLUE, "ls": "-", "marker": "o", "label": "Parallel persistent LSTM"},
    "parallel-nocarry": {"color": SKY, "ls": "--", "marker": "o", "label": "Parallel, no state carry", "open": True},
    "parallel-burnin": {"color": NAVY, "ls": "-.", "marker": "P", "label": "Parallel + burn-in"},
    "homogeneous": {"color": GREEN, "ls": "-", "marker": "s", "label": "Homogeneous persistent LSTM"},
    "homogeneous-nocarry": {"color": MINT, "ls": "--", "marker": "s", "label": "Homogeneous, no state carry",
                            "open": True},
    "fssts": {"color": ORANGE, "ls": "-", "marker": "^", "label": "FSSTS-LSTM"},
    "mts": {"color": PURPLE, "ls": "-", "marker": "D", "label": "MTS-LSTM"},
}
RES_LABEL = {"daily": "Daily", "hourly": "Hourly"}
TEST_LABEL = {"gauged": "gauged basins", "ungauged": "held-out (ungauged) basins"}


def style_of(model_id: str) -> dict:
    return STYLE[S.parse_model(model_id).family]


def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 2.2, "legend.borderaxespad": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "axes.titlelocation": "left",
        "axes.titlepad": 6, "axes.labelpad": 3, "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333", "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
        "ps.fonttype": 42, "figure.dpi": 100, "axes.grid": False, "errorbar.capsize": 0,
    })


def panel(ax, letter: str, title: str = None):
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    if title:
        ax.set_title(title, fontsize=8, loc="left", x=-0.02, pad=6)


def plain_log(ax, axis="x"):
    """Log axis labelled with plain numbers (1, 10, 100) instead of powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}" if v >= 0.01 else f"{v:.0e}")
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    target.set_major_formatter(fmt)
    target.set_minor_formatter(NullFormatter())


def light_grid(ax, axis="y"):
    ax.grid(True, axis=axis, color="#E6E6E6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def shared_legend(fig, axes, ncol: int = 4, extra=None, top: float = 1.0):
    """One legend above all panels (no legend inside the data); `extra` = [(handle, label)] added at the end."""
    seen, handles, labels = set(), [], []
    for ax in np.ravel(axes):
        if not ax.get_visible():
            continue
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen and not l.startswith("_"):
                seen.add(l)
                handles.append(h)
                labels.append(l)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    for h, l in (extra or []):
        handles.append(h)
        labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, top), ncol=ncol, fontsize=7,
                   frameon=False, columnspacing=1.6, handlelength=2.4)


def save(fig, ctx, name: str) -> list:
    out = []
    if ctx.cfg.get("_smoke"):
        fig.text(0.5, 0.5, "SMOKE TEST – NOT RESULTS", ha="center", va="center", rotation=25, fontsize=26,
                 color="#C00000", alpha=0.13, zorder=100)
    for fmt in ctx.cfg["figures"]["formats"]:
        path = ctx.res_dir / "figures" / f"{name}.{fmt}"
        fig.savefig(path, dpi=int(ctx.cfg["figures"]["dpi"]))
        out.append(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def line_kw(model_id: str, **extra) -> dict:
    st = style_of(model_id)
    kw = {"color": st["color"], "ls": st["ls"], "marker": st["marker"], "label": st["label"]}
    if st.get("open"):
        kw.update({"mfc": "white", "mec": st["color"], "mew": 1.0})
    kw.update(extra)
    return kw


# ======================================================================================================================
def make_figures(ctx, res: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    apply_style()
    figures = []
    for fn in (fig_state_age_samplers, fig_main_cdf, fig_depth_carry, fig_staleness, fig_memory, fig_train_deploy,
               fig_cost, fig_where, fig_synthetic, fig_ordering, fig_seeds, fig_hydrographs, fig_missing,
               fig_regime_map, fig_regime_gains, fig_seasonal_gains, fig_accuracy_vs_cost, fig_tuning):
        try:
            figures += fn(ctx, res) or []
        except Exception as err:  # noqa: BLE001 - one figure must not stop the others
            import traceback
            traceback.print_exc()
            ctx.notes.append(f"figure {fn.__name__}: {type(err).__name__}: {err}")
    return figures


# ----------------------------------------------------------------------------------------------------------------------
def fig_state_age_samplers(ctx, res):
    import matplotlib.pyplot as plt
    df = res.get("sampler")
    if df is None or df.empty:
        return []
    counts = sorted(df["n_train"].unique())
    fig, ax = plt.subplots(figsize=(3.5, 2.6 + 0.25 * (len(counts) - 1)))
    study = ctx.n_train
    for n in counts:
        d = df[df["n_train"] == n]
        par = d[d["strategy"] == "parallel"].sort_values("basins_per_batch")
        hom = d[d["strategy"] == "homogeneous"].iloc[0]
        x = par["basins_per_batch"].to_numpy()
        solid = n == study or len(counts) == 1
        ls, mk = ("-", "o") if solid else ("--", "s")
        tag = f"{n} basins" + (" (this study)" if n == study and len(counts) > 1 else "")
        if solid:
            ax.fill_between(x, par["p05"], par["p95"], color=BLUE, alpha=0.15, lw=0)
            ax.axhspan(hom["p05"], hom["p95"], color=GREEN, alpha=0.12, lw=0)
        ax.plot(x, par["mean"], color=BLUE, ls=ls, marker=mk, ms=3.5, mfc=BLUE if solid else "white",
                label=f"Parallel, {tag}")
        ax.axhline(hom["mean"], color=GREEN, lw=1.5, ls=ls, label=f"Homogeneous, {tag}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    plain_log(ax, "x")
    plain_log(ax, "y")
    ax.set_xlabel("Basins per batch (parallel strategy)")
    ax.set_ylabel("State age (optimizer updates)")
    if len(counts) > 1:      # below the axes: the lines of the larger basin count run across the upper part
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6, frameon=False)
    else:
        ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("How stale is a carried state? (12-day segments; mean, band 5-95 %)", fontsize=7.5)
    return save(fig, ctx, "fig01_state_age_of_samplers")


def fig_main_cdf(ctx, res):
    import matplotlib.pyplot as plt
    pb = res.get("main", {}).get("per_basin")
    summ = res.get("main", {}).get("summary")
    if pb is None or pb.empty:
        return []
    panels = [(r, t) for r in ("daily", "hourly") for t in ("gauged", "ungauged")
              if not pb[(pb["resolution"] == r) & (pb["tag"] == t)].empty]
    if not panels:
        return []
    ncol = 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.7 * nrow), squeeze=False)
    for k, (ax, (r, t)) in enumerate(zip(axes.flat, panels)):
        sub = pb[(pb["resolution"] == r) & (pb["tag"] == t)]
        order = sorted(sub["model"].unique(), key=lambda m: ["par", "homog", "mts", "fssts"].index(m.split("-")[0]))
        for model in order:
            v = np.sort(sub.loc[sub["model"] == model, "NSE"].dropna().to_numpy())
            if v.size == 0:
                continue
            y = np.arange(1, v.size + 1) / v.size
            st = style_of(model)
            med = np.median(v)
            minutes = summ.loc[(summ["model"] == model) & (summ["resolution"] == r) & (summ["test"] == t),
                               "train_minutes"] if summ is not None and not summ.empty else pd.Series(dtype=float)
            extra = f", {minutes.iloc[0]:.0f} min" if len(minutes) and np.isfinite(minutes.iloc[0]) else ""
            ax.step(v, y, where="post", color=st["color"], ls=st["ls"], lw=1.5,
                    label=f"{st['label']} ({med:.2f}{extra})")
        q10 = sub.groupby("model")["NSE"].quantile(0.10).min()
        xmin = 0.0 if not np.isfinite(q10) or q10 >= 0 else max(-1.0, np.floor(q10 * 5) / 5)
        ax.set_xlim(xmin, 1)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="#BBBBBB", lw=0.5, zorder=0)
        ax.set_xlabel("NSE")
        ax.set_ylabel("Fraction of basins")
        light_grid(ax, "x")
        ax.legend(loc="upper left", fontsize=6.5, title="median NSE, training time", title_fontsize=6.5)
        panel(ax, "abcd"[k], f"{RES_LABEL[r]}, {TEST_LABEL[t]} (n = {sub['basin'].nunique()})")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout(w_pad=2.5, h_pad=2.0)
    return save(fig, ctx, "fig02_main_comparison_cdf")


def fig_depth_carry(ctx, res):
    import matplotlib.pyplot as plt
    d = res.get("depth", {})
    s, g = d.get("summary"), d.get("gains")
    if s is None or s.empty:
        return []
    rows = [r for r in ("daily", "hourly") if not s[(s["resolution"] == r) & (s["test"] == "ungauged")].empty]
    fig, axes = plt.subplots(len(rows), 2, figsize=(7.2, 2.8 * len(rows)), squeeze=False)
    letters = iter("abcdef")
    for i, r in enumerate(rows):
        ax = axes[i, 0]
        sub = s[(s["resolution"] == r) & (s["test"] == "ungauged")]
        for fam in ("fssts", "homogeneous-nocarry", "homogeneous", "parallel-nocarry", "parallel"):
            f = sub[sub["family"] == fam].sort_values("depth_days")
            if f.empty:
                continue
            st = STYLE[fam]
            kw = {"color": st["color"], "ls": st["ls"], "marker": st["marker"], "label": st["label"]}
            if st.get("open"):
                kw.update({"mfc": "white", "mec": st["color"], "mew": 1.0})
            x = f["depth_days"].to_numpy()
            ax.errorbar(x, f["median"], yerr=[f["median"] - f["ci_low"], f["ci_high"] - f["median"]], lw=1.3,
                        elinewidth=0.8, **kw)
        ax.set_xscale("log")
        plain_log(ax)
        ax.set_xlabel("Gradient depth (days): FSSTS window, segment × batch, or segment")
        ax.set_ylabel("Median NSE (held-out basins)")
        light_grid(ax)
        ax.legend(fontsize=6.3, loc="lower right")
        panel(ax, next(letters), f"{RES_LABEL[r]}: accuracy against truncation length")
        ax = axes[i, 1]
        gg = g[(g["resolution"] == r) & (g["test"] == "ungauged")] if g is not None and not g.empty else pd.DataFrame()
        if not gg.empty:
            for strategy, color, marker in (("parallel", BLUE, "o"), ("homogeneous", GREEN, "s")):
                f = gg[gg["strategy"] == strategy].sort_values("depth_days")
                if f.empty:
                    continue
                pos = f["depth_days"].to_numpy()
                data = [np.array(list(json.loads(p).values()), float) for p in f["per_basin"]]
                widths = pos * 0.28
                bp = ax.boxplot(data, positions=pos, widths=widths, showfliers=False, patch_artist=True,
                                medianprops={"color": color, "lw": 1.4}, whiskerprops={"color": color, "lw": 0.7},
                                capprops={"color": color, "lw": 0.7}, boxprops={"lw": 0.7, "edgecolor": color})
                for b in bp["boxes"]:
                    b.set_facecolor(color)
                    b.set_alpha(0.18)
                ax.plot(pos, f["median_diff"], color=color, marker=marker, lw=1.2,
                        label=f"{STYLE[strategy]['label'].split(' persistent')[0]} strategy")
                for x, p, vals in zip(pos, f["p_holm"], data):
                    if np.isfinite(p) and p < 0.05 and vals.size:
                        ax.text(x, np.nanquantile(vals, 0.9), "*", ha="center", va="bottom", color=color,
                                fontsize=9)
            ax.axhline(0, color="#444444", lw=0.7)
            ax.set_xscale("log")
            plain_log(ax)
            ax.set_xlabel("Gradient depth (days)  (* Holm-corrected p < 0.05)")
            ax.set_ylabel("NSE gain from carrying the state")
            light_grid(ax)
            panel(ax, next(letters), f"{RES_LABEL[r]}: carry minus no carry, per basin")
        else:
            ax.set_visible(False)
    for ax in axes[:, 1]:
        for line in ax.get_lines():
            line.set_label("_")
    shared_legend(fig, axes[:, 0], ncol=3)
    fig.tight_layout(w_pad=2.5, h_pad=2.2, rect=(0, 0, 1, 0.945 if len(rows) > 1 else 0.88))
    return save(fig, ctx, "fig03_carry_by_gradient_depth")


def binned(x, y, bins):
    idx = np.digitize(x, bins)
    out = []
    for k in range(1, len(bins)):
        v = y[idx == k]
        if v.size >= 3:
            out.append((np.sqrt(bins[k - 1] * bins[k]), np.median(v), np.quantile(v, 0.25), np.quantile(v, 0.75)))
    return np.array(out)


def stale_color(model_id: str, n_train: int) -> str:
    """Homogeneous: greens; parallel: blues, darker = more basins per batch (fresher states); burn-in: purples."""
    s = S.parse_model(model_id)
    if s.strategy == "homogeneous":
        return GREEN if s.length * s.batch < 1000 else "#005A3C"
    if s.burn_in:
        return {1: "#9E7BB5", 4: "#5B2A86"}.get(s.burn_in, "#7F3C8D")
    n = n_train if s.n_basins is None else s.n_basins
    frac = np.log(max(n, 1)) / np.log(max(n_train, 2))
    import matplotlib.colors as mc
    return mc.to_hex(mc.LinearSegmentedColormap.from_list("b", ["#9ECAE1", "#08306B"])(min(1.0, frac)))


def fig_staleness(ctx, res):
    import matplotlib.pyplot as plt
    sa = res.get("state_age", {})
    d, perf = sa.get("diagnostics"), sa.get("performance")
    if (d is None or d.empty) and (perf is None or perf.empty):
        return []
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    if d is not None and not d.empty:
        d = d[np.isfinite(d["h_gap"]) & (d["resolution"] == "daily")]
    if d is not None and not d.empty:
        order = lambda m: (S.parse_model(m).strategy != "homogeneous", S.parse_model(m).burn_in,  # noqa: E731
                           -(S.parse_model(m).n_basins or ctx.n_train))
        models = sorted(d["model"].unique(), key=order)
        colors = {m: stale_color(m, ctx.n_train) for m in models}
        bins = np.unique(np.round(np.logspace(0, np.log10(max(2, d["state_age"].max()) + 1), 14)))
        for ax, col, ylabel, letter, title, logy in (
                (axes[0, 0], "h_gap", "Relative gap, cached vs fresh h", "a", "Gap between cached and fresh state",
                 True),
                (axes[0, 1], "grad_cos", "Cosine of cached and fresh gradient", "b", "Direction of the gradient",
                 False)):
            for m in models:
                sub = d[d["model"] == m]
                if sub["burn_in"].iloc[0]:
                    continue
                b = binned(sub["state_age"].to_numpy(float), sub[col].to_numpy(float), bins)
                if b.size == 0:
                    ax.plot(sub["state_age"], sub[col], "o", color=colors[m], ms=2.5, alpha=0.5, label=short(m))
                    continue
                ax.fill_between(b[:, 0], b[:, 2], b[:, 3], color=colors[m], alpha=0.15, lw=0)
                ax.plot(b[:, 0], b[:, 1], color=colors[m], marker="o", ms=3, label=short(m))
            ax.set_xscale("log")
            plain_log(ax)
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel("State age (optimizer updates)")
            ax.set_ylabel(ylabel)
            light_grid(ax)
            panel(ax, letter, title + " (median, IQR)")
        ax = axes[1, 0]
        for m in models:
            sub = d[d["model"] == m]
            e = sub.groupby("epoch")["h_gap"].median()
            burn = int(sub["burn_in"].iloc[0])
            ax.plot(e.index, e.values, color=colors[m], lw=1.3, ls="-." if burn else "-",
                    marker={0: "o", 1: "P", 4: "X"}.get(burn, "D"), ms=2.5 if not burn else 5, label=short(m))
        lr = d.groupby("epoch")["lr"].first()
        for x in lr.index[lr.diff() < 0]:
            ax.axvline(x - 0.5, color="#999999", lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch (dotted: learning-rate drop)")
        ax.set_ylabel("Median relative state gap")
        light_grid(ax)
        panel(ax, "c", "Staleness during training")
    else:
        for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
            ax.set_visible(False)
    ax = axes[1, 1]
    if perf is not None and not perf.empty:
        p = perf[(perf["resolution"] == "daily") & (perf["strategy"] == "parallel")]
        f = p[p["burn_in"] == 0].sort_values("basins_per_batch")
        if not f.empty:
            ax.errorbar(f["basins_per_batch"], f["median"], yerr=[f["median"] - f["ci_low"], f["ci_high"] - f["median"]],
                        color=BLUE, marker="o", lw=1.3, elinewidth=0.8, label="_")
        for burn in sorted(p["burn_in"].unique()):
            if burn == 0:
                continue
            g = p[p["burn_in"] == burn]
            ax.errorbar(g["basins_per_batch"], g["median"], yerr=[g["median"] - g["ci_low"], g["ci_high"] - g["median"]],
                        fmt="P" if burn == 1 else "X", color=stale_color(f"par-d12-8+burn{burn}", ctx.n_train), ms=6,
                        elinewidth=0.8, label="_")
        h = perf[(perf["resolution"] == "daily") & (perf["strategy"] == "homogeneous")]
        for k, (_, r) in enumerate(h.iterrows()):
            ax.axhline(r["median"], color=stale_color(r["model"], ctx.n_train), lw=1.0, ls=["--", ":"][k % 2],
                       label=short(r["model"]))
        ax.set_xscale("log", base=2)
        plain_log(ax)
        ax.set_xlabel("Basins per batch (state age ≈ training basins / basins per batch)")
        ax.set_ylabel("Median NSE (held-out basins)")
        light_grid(ax)
        panel(ax, "d", "Does staleness cost accuracy? (12-day segments)")
    else:
        ax.set_visible(False)
    shared_legend(fig, axes, ncol=3)
    fig.tight_layout(w_pad=2.5, h_pad=2.2, rect=(0, 0, 1, 0.9))
    return save(fig, ctx, "fig04_staleness_of_reused_states")


def short(model_id: str) -> str:
    s = S.parse_model(model_id)
    unit = "d" if s.resolution == "daily" else "h"
    extra = (f", LR ×{s.lr_x}" if s.lr_x > 1 else "") + (f", LR ÷{s.lr_d}" if s.lr_d > 1 else "") \
        + (f", ≥{s.upd}k updates" if s.upd else "")
    if s.strategy == "homogeneous":
        return f"Homogeneous, {s.length} {unit} × {s.batch}" + (", no carry" if s.nocarry else "") + extra
    if s.strategy == "parallel":
        txt = f"Parallel, {s.length} {unit}, {'all basins' if s.n_basins is None else f'{s.n_basins} basins'}/batch"
        return txt + (f", burn-in {s.burn_in}" if s.burn_in else "") + (", no carry" if s.nocarry else "") + extra
    if s.strategy == "fssts":
        return f"FSSTS-LSTM, {s.length} {unit} window" + extra
    return S.describe(s)


def fig_memory(ctx, res):
    import matplotlib.pyplot as plt
    mh = res.get("memory", {})
    h, imp, curves = mh.get("horizon"), mh.get("impulse"), mh.get("impulse_curves")
    if h is None or h.empty:
        return []
    out = []
    for r in ("daily", "hourly"):
        hr = h[h["resolution"] == r]
        if hr.empty:
            continue
        unit, per_day = ("days", 1) if r == "daily" else ("hours", 24)
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
        for ax, kind, letter, title, xlabel in (
                (axes[0, 0], "context", "a", "Persistent models run as window models", f"Input window K ({unit})"),
                (axes[0, 1], "warmup", "b", "Warm-up before the test period", f"Warm-up ({unit})")):
            for model in hr["model"].unique():
                f = hr[(hr["model"] == model) & (hr["kind"] == kind)].sort_values("steps")
                nat = hr[(hr["model"] == model) & (hr["kind"] == "native")]
                if f.empty:
                    if kind == "context" and not nat.empty and model.startswith("fssts"):
                        L = S.parse_model(model).length
                        ax.errorbar([L], nat["median"], yerr=[nat["median"] - nat["ci_low"], nat["ci_high"] - nat["median"]],
                                    fmt="^", color=ORANGE, ms=6, label=f"FSSTS-LSTM, {L}-{unit[:-1]} window")
                    continue
                kw = line_kw(model)
                kw["label"] = short(model)
                x = f["steps"].to_numpy(float)
                xplot = np.where(x == 0, x[x > 0].min() / 3 if (x > 0).any() else 1, x)
                ax.errorbar(xplot, f["median"], yerr=[f["median"] - f["ci_low"], f["ci_high"] - f["median"]],
                            elinewidth=0.8, **kw)
                if not nat.empty:
                    ax.axhline(nat["median"].iloc[0], color=kw["color"], lw=0.8, ls=":")
            ax.set_xscale("log")
            plain_log(ax)
            ax.set_xlabel(xlabel + ("; 0 drawn at the left" if kind == "warmup" else ""))
            ax.set_ylabel("Median NSE (held-out basins)")
            light_grid(ax)
            panel(ax, letter, title)
        ax = axes[1, 0]
        cr = curves[curves["resolution"] == r] if curves is not None and not curves.empty else pd.DataFrame()
        for model in cr["model"].unique() if not cr.empty else []:
            c = cr[cr["model"] == model]
            c = c[c["median"] > 0]
            kw = line_kw(model)
            ax.fill_between(c["day"], c["q25"].clip(lower=1e-4), c["q75"], color=kw["color"], alpha=0.15, lw=0)
            lab = short(model) if not model.startswith("fssts") else \
                f"FSSTS-LSTM, {S.parse_model(model).length}-{unit[:-1]} window"
            ax.plot(c["day"], c["median"], color=kw["color"], ls=kw["ls"], lw=1.4, label=lab)
        if not cr.empty:
            ax.set_yscale("log")
            ax.axhline(0.05, color="#999999", lw=0.6, ls=":")
            ax.set_xlabel("Days after the perturbed water year")
            ax.set_ylabel("Relative change of flow")
            light_grid(ax)
            panel(ax, "c", "After one year of changed precipitation")
        else:
            ax.set_visible(False)
        ax = axes[1, 1]
        ir = imp[imp["resolution"] == r] if imp is not None and not imp.empty else pd.DataFrame()
        if not ir.empty:
            attrs, _ = S.attribute_table(Path(ctx.cfg["data"]["data_dir"]).expanduser(), ["baseflow_index"])
            ir = ir.merge(attrs, left_on="basin", right_index=True, how="left")
            for model in ir["model"].unique():
                f = ir[ir["model"] == model]
                kw = line_kw(model)
                ax.scatter(f["baseflow_index"], f["memory_days"] / 365, s=10, color=kw["color"], marker=kw["marker"],
                           alpha=0.75, lw=0, label=short(model))
                cens = f[f["censored"]]
                ax.scatter(cens["baseflow_index"], cens["memory_days"] / 365, s=20, facecolors="none",
                           edgecolors=kw["color"], lw=0.6)
            ax.axhline(1, color=ORANGE, lw=0.7, ls=":")
            ax.text(1.0, 1, "365-day window ", fontsize=6, color=ORANGE, va="bottom", ha="right",
                    transform=ax.get_yaxis_transform())
            for coll in ax.collections:
                coll.set_label("_")
            ax.set_xlabel("Baseflow index (CAMELS)")
            ax.set_ylabel("Memory length (years)")
            light_grid(ax)
            panel(ax, "d", "Memory length per basin (ring: beyond the test)")
        else:
            ax.set_visible(False)
        from matplotlib.lines import Line2D
        shared_legend(fig, axes, ncol=4, extra=[(Line2D([], [], color="#555555", ls=":", lw=1.0),
                                                 "same model, continuous state (as trained)")])
        fig.tight_layout(w_pad=2.5, h_pad=2.2, rect=(0, 0, 1, 0.945))
        out += save(fig, ctx, f"fig05_memory_horizon_{r}")
    return out


def fig_train_deploy(ctx, res):
    import matplotlib.pyplot as plt
    s = res.get("train_deploy", {}).get("summary")
    if s is None or s.empty:
        return []
    rows = [r for r in ("daily", "hourly") if not s[s["resolution"] == r].empty]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.6 * len(rows), 2.8), squeeze=False)
    modes = ["windowed", "continuous_warm", "continuous_cold"]
    mode_label = {"windowed": "Fresh window\nper prediction", "continuous_warm": "Continuous,\nwarmed up",
                  "continuous_cold": "Continuous,\ncold start"}
    for k, (ax, r) in enumerate(zip(axes.flat, rows)):
        sub = s[s["resolution"] == r]
        for j, model in enumerate(sub["model"].unique()):
            f = sub[sub["model"] == model].set_index("mode").reindex(modes)
            kw = line_kw(model)
            x = np.arange(len(modes)) + (j - 1) * 0.06
            ax.plot(x, f["median"], color=kw["color"], ls="-", lw=1.2, label=short(model), zorder=2)
            ax.errorbar(x, f["median"], yerr=[f["median"] - f["ci_low"], f["ci_high"] - f["median"]], fmt="none",
                        ecolor=kw["color"], elinewidth=0.8, zorder=2)
            for xi, (_, row) in zip(x, f.iterrows()):
                if np.isfinite(row["median"]):
                    filled = bool(row["native"])
                    ax.plot(xi, row["median"], marker=kw["marker"], ms=6, color=kw["color"],
                            mfc=kw["color"] if filled else "white", mew=1.0, zorder=3)
        ax.set_xticks(range(len(modes)), [mode_label[m] for m in modes])
        ax.set_xlim(-0.4, len(modes) - 0.6)
        ax.set_ylabel("Median NSE (held-out basins)")
        light_grid(ax)
        panel(ax, "ab"[k], f"{RES_LABEL[r]}: one trained model, run three ways")
    from matplotlib.lines import Line2D
    handles = []
    for fam in ("fssts", "homogeneous", "parallel"):
        if any(style_of(m)["label"] == STYLE[fam]["label"] for m in s["model"]):
            handles.append((Line2D([], [], color=STYLE[fam]["color"], marker=STYLE[fam]["marker"], ms=5),
                            STYLE[fam]["label"]))
    handles += [(Line2D([], [], ls="none", marker="o", color="#555555", ms=5), "as trained"),
                (Line2D([], [], ls="none", marker="o", color="#555555", mfc="white", ms=5), "run differently")]
    for ax in axes.flat:
        for line in ax.get_lines():
            line.set_label("_")
    shared_legend(fig, axes, ncol=5, extra=handles)
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.9))
    return save(fig, ctx, "fig06_train_deploy_consistency")


def fig_cost(ctx, res):
    import matplotlib.pyplot as plt
    m = res.get("main", {})
    summ, curves = m.get("summary"), m.get("curves")
    c = res.get("cost", {})
    mb, sc = c.get("microbenchmark"), c.get("scaling")
    have = [summ is not None and not summ.empty, curves is not None and not curves.empty,
            mb is not None and not mb.empty, sc is not None and not sc.empty]
    if not any(have):
        return []
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    ax = axes[0, 0]
    if have[0]:
        sub = summ[summ["test"] == "ungauged"]
        for _, r in sub.iterrows():
            kw = line_kw(r["model"])
            filled = r["resolution"] == "daily"
            ax.plot(r["train_minutes"] / 60, r["NSE_median"], marker=kw["marker"], ms=7, color=kw["color"],
                    mfc=kw["color"] if filled else "white", mew=1.2, ls="none", label="_")
        ax.set_xscale("log")
        plain_log(ax)
        ax.set_xlabel("Training time per run (GPU hours)")
        ax.set_ylabel("Median NSE (held-out basins)")
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], ls="none", marker=STYLE[f]["marker"], color=STYLE[f]["color"], ms=6,
                          label=STYLE[f]["label"]) for f in ("parallel", "homogeneous", "fssts", "mts")
                   if any(style_of(m)["label"] == STYLE[f]["label"] for m in sub["model"])]
        handles += [Line2D([], [], ls="none", marker="o", color="#555555", ms=6, label="daily"),
                    Line2D([], [], ls="none", marker="o", color="#555555", mfc="white", ms=6, label="hourly")]
        ax.legend(handles=handles, fontsize=6.2, loc="best")
        light_grid(ax)
        panel(ax, "a", "Accuracy against training time")
    else:
        ax.set_visible(False)
    ax = axes[0, 1]
    if have[1]:
        cd = curves[curves["resolution"] == "daily"]
        for model in cd["model"].unique():
            f = cd[cd["model"] == model]
            g = f.groupby("epoch")[["minutes", "NSE"]].median()
            kw = line_kw(model)
            ax.plot(g["minutes"] / 60, g["NSE"], color=kw["color"], ls=kw["ls"], marker=kw["marker"], ms=3,
                    label=style_of(model)["label"])
        ax.set_xscale("log")
        plain_log(ax)
        ax.set_xlabel("Training time (GPU hours)")
        ax.set_ylabel("Median validation NSE")
        light_grid(ax)
        ax.legend(fontsize=6.3, loc="lower right")
        panel(ax, "b", "Time to accuracy (daily, validation basins)")
    else:
        ax.set_visible(False)
    ax = axes[1, 0]
    if have[2]:
        res_order = ["daily", "hourly", "15min"]
        strat_col = {"fssts": ORANGE, "homogeneous": GREEN, "parallel": BLUE}
        offs = {"fssts": -0.25, "homogeneous": 0.0, "parallel": 0.25}
        ymax = np.nanmax(mb["minutes_per_epoch"]) if np.isfinite(mb["minutes_per_epoch"]).any() else 1
        for _, r in mb.iterrows():
            x = res_order.index(r["resolution"]) + offs[r["strategy"]]
            if r["status"] == "ok":
                ax.bar(x, r["minutes_per_epoch"], width=0.22, color=strat_col[r["strategy"]], alpha=0.85)
            else:
                ax.bar(x, ymax * 3, width=0.22, color="none", edgecolor=strat_col[r["strategy"]], hatch="///", lw=0.6)
                ax.text(x, ymax * 3.2, "out of\nmemory", ha="center", fontsize=5.5, color=VERMILION)
        ax.set_yscale("log")
        ax.set_xticks(range(3), ["Daily", "Hourly", "15-min"])
        ax.set_ylabel("Minutes per epoch (estimated)")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=col, alpha=0.85, label={"fssts": "FSSTS-LSTM", "homogeneous": "Homogeneous",
                                                               "parallel": "Parallel"}[s_])
                           for s_, col in strat_col.items()], fontsize=6.3, loc="upper left")
        light_grid(ax)
        n_ep = int(mb["epoch_basins"].iloc[0]) if "epoch_basins" in mb.columns else ctx.n_train
        panel(ax, "c", f"Epoch cost by resolution, {n_ep} training basins (timed updates × updates/epoch)")
    else:
        ax.set_visible(False)
    ax = axes[1, 1]
    if have[3]:
        for model in sc["model"].unique():
            f = sc[sc["model"] == model].sort_values("n_basins")
            kw = line_kw(model)
            ax.plot(f["n_basins"], f["minutes_per_epoch"], color=kw["color"], ls=kw["ls"], marker=kw["marker"],
                    label=short(model) if not model.startswith("fssts") else style_of(model)["label"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log(ax, "x")
        plain_log(ax, "y")
        ax.set_xlabel("Training basins")
        ax.set_ylabel("Minutes per epoch")
        light_grid(ax)
        ax.legend(fontsize=6.3, loc="upper left")
        panel(ax, "d", "Scaling with the number of basins (daily)")
    else:
        ax.set_visible(False)
    fig.tight_layout(w_pad=2.5, h_pad=2.2)
    return save(fig, ctx, "fig07_cost")


def fig_where(ctx, res):
    import matplotlib.pyplot as plt
    w = res.get("where", {})
    pb = w.get("per_basin")
    if pb is None or pb.empty:
        return []
    comps = pb[pb["resolution"] == "daily"]["comparison"].unique()[:2]
    attrs = [a for a in ("baseflow_index", "frac_snow", "aridity") if a in pb.columns]
    if not len(comps) or not attrs:
        return []
    fig, axes = plt.subplots(len(comps), len(attrs), figsize=(7.2, 2.4 * len(comps)), squeeze=False)
    letters = iter("abcdefghij")
    for i, comp in enumerate(comps):
        sub = pb[(pb["resolution"] == "daily") & (pb["comparison"] == comp)]
        a_model = comp.split(" vs ")[0]
        color = style_of(a_model)["color"] if "nocarry" not in comp else NAVY
        for j, attr in enumerate(attrs):
            ax = axes[i, j]
            f = sub[[attr, "dNSE"]].dropna()
            ax.scatter(f[attr], f["dNSE"].clip(-0.5, 0.5), s=7, color=color, alpha=0.45, lw=0)
            if len(f) >= 10:
                q = np.unique(np.quantile(f[attr], np.linspace(0, 1, 6)))
                b = pd.cut(f[attr], q, include_lowest=True)
                med = f.groupby(b, observed=True)["dNSE"].median()
                ax.plot([iv.mid for iv in med.index], med.values, color="#222222", lw=1.4, marker="o", ms=3)
            ax.axhline(0, color="#777777", lw=0.6)
            ax.set_xlabel(attr.replace("_", " "))
            if j == 0:
                ax.set_ylabel("ΔNSE per basin")
            light_grid(ax)
            panel(ax, next(letters))
    fig.tight_layout(w_pad=1.8, h_pad=3.0, rect=(0, 0, 1, 0.96))
    for i, comp in enumerate(comps):          # each row's comparison as a heading above the row
        a_id, b_id = comp.split(" vs ")
        top = max(a.get_position().y1 for a in axes[i])
        fig.text(0.5, top + 0.035, f"{short(a_id)}  minus  {short(b_id)}", ha="center", va="bottom", fontsize=8)
    return save(fig, ctx, "fig08_where_carrying_helps")


def fig_synthetic(ctx, res):
    import matplotlib.pyplot as plt
    s = res.get("synthetic", {}).get("summary")
    if s is None or s.empty:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for model in s["model"].unique():
        f = s[s["model"] == model].sort_values("tau")
        kw = line_kw(model)
        kw["label"] = short(model) if not model.startswith("fssts") else style_of(model)["label"]
        axes[0].errorbar(f["tau"], f["NSE"], yerr=f["NSE_sd"].fillna(0), elinewidth=0.8, **kw)
        axes[1].plot(f["tau"], f["R2_gw"], **kw)
    taus = sorted(s["tau"].unique())
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(taus, [f"{t:g}" for t in taus])
        ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
        ax.axvline(365, color=ORANGE, lw=0.6, ls=":")
        ax.text(365, 1.0, " 365 d", color=ORANGE, fontsize=6, va="top", transform=ax.get_xaxis_transform())
        ax.set_xlabel("Groundwater residence time (days)")
        light_grid(ax)
    axes[0].set_ylabel("Median NSE (test period)")
    axes[1].set_ylabel("Probe R² (groundwater storage)")
    panel(axes[0], "a", "Accuracy (mean ± sd over seeds)")
    panel(axes[1], "b", "Groundwater storage read from the cell state")
    shared_legend(fig, axes, ncol=3)
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.88))
    return save(fig, ctx, "fig09_synthetic_memory")


def fig_ordering(ctx, res):
    import matplotlib.pyplot as plt
    d = res.get("ordering", {}).get("per_year")
    if d is None or d.empty:
        return []
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    med = d.groupby(["model", "water_year"])["NSE"].median().reset_index()
    for model in med["model"].unique():
        f = med[med["model"] == model]
        kw = line_kw(model)
        ax.plot(f["water_year"], f["NSE"], color=kw["color"], ls=kw["ls"], marker=kw["marker"], ms=3,
                label=short(model) if not model.startswith("fssts") else style_of(model)["label"])
    ax.set_xlabel("Water year (training period)")
    ax.set_ylabel("Median NSE (training basins)")
    light_grid(ax)
    ax.legend(fontsize=6.3, loc="lower left")
    panel(ax, "", "Fit across the training years")
    fig.tight_layout()
    return save(fig, ctx, "fig10_ordering_within_epoch")


def fig_seeds(ctx, res):
    import matplotlib.pyplot as plt
    pb = res.get("main", {}).get("per_basin")
    if pb is None or pb.empty:
        return []
    sub = pb[pb["tag"] == "ungauged"]
    if sub.empty:
        return []
    cols = [c for c in sub.columns if c.startswith("NSE_seed")]
    rows = [r for r in ("daily", "hourly") if not sub[sub["resolution"] == r].empty]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.6 * len(rows), 2.6), squeeze=False)
    for k, (ax, r) in enumerate(zip(axes.flat, rows)):
        s = sub[sub["resolution"] == r]
        models = sorted(s["model"].unique(), key=lambda m: ["par", "homog", "mts", "fssts"].index(m.split("-")[0]))
        for i, model in enumerate(models):
            f = s[s["model"] == model]
            kw = line_kw(model)
            vals = [np.nanmedian(f[c]) for c in cols if f[c].notna().any()]
            ax.plot(np.full(len(vals), i) + np.linspace(-0.12, 0.12, max(1, len(vals))), vals, "o",
                    color=kw["color"], ms=4, alpha=0.8)
            ax.plot([i - 0.25, i + 0.25], [f["NSE"].median()] * 2, color="#222222", lw=1.6)
        ax.set_xticks(range(len(models)), [style_of(m)["label"].replace(" persistent LSTM", "\npersistent")
                                           for m in models], fontsize=6.5)
        ax.set_ylabel("Median NSE (held-out basins)")
        light_grid(ax)
        panel(ax, "ab"[k], f"{RES_LABEL[r]}: single seeds (dots) and seed ensemble (bar)")
    fig.tight_layout(w_pad=2.5)
    return save(fig, ctx, "figS1_seed_spread")


def fig_hydrographs(ctx, res):
    import matplotlib.pyplot as plt
    import cp_results as R
    pb = res.get("main", {}).get("per_basin")
    if pb is None or pb.empty:
        return []
    ref = ctx.cfg["statistics"]["reference"]
    out = []
    for r in ("daily", "hourly"):
        sub = pb[(pb["tag"] == "ungauged") & (pb["resolution"] == r)]
        if sub.empty or ref.get(r) not in set(sub["model"]):
            continue
        rs = sub[sub["model"] == ref[r]].dropna(subset=["NSE"])
        basin = rs.iloc[(rs["NSE"] - rs["NSE"].median()).abs().argsort().iloc[0]]["basin"]
        fig, ax = plt.subplots(figsize=(7.2, 2.5))
        obs, sel = None, None
        for model in sorted(sub["model"].unique(), key=lambda m: ["fssts", "mts", "homog", "par"].index(m.split("-")[0])):
            files = ctx.result_files("ungauged", S.parse_model(model))
            ens = R.ensemble(ctx, files, r)
            if basin not in ens:
                continue
            o, s_, _ = ens[basin]
            obs = o if obs is None else obs
            if r == "daily":
                wy = o.groupby(o.index.year + (o.index.month >= 10)).max().idxmax()
                sel = (s_.index >= f"{wy - 1}-10-01") & (s_.index < f"{wy}-10-01")
            else:
                peak = o.idxmax()
                sel = (s_.index >= peak - pd.Timedelta(days=5)) & (s_.index <= peak + pd.Timedelta(days=5))
            kw = line_kw(model)
            ax.plot(s_.index[sel], s_[sel], color=kw["color"], ls=kw["ls"], lw=1.1, label=style_of(model)["label"])
        if obs is None:
            plt.close(fig)
            continue
        ax.plot(obs.index[sel], obs[sel], color="#111111", lw=0.9, label="Observed", zorder=5)
        ax.set_ylabel(r"Discharge (mm h$^{-1}$)")
        light_grid(ax)
        ax.legend(fontsize=6.3, ncol=5, loc="upper right")
        panel(ax, "", f"{RES_LABEL[r]} hydrograph, held-out basin {basin} (median-NSE basin of the reference model)")
        fig.autofmt_xdate()
        fig.tight_layout()
        out += save(fig, ctx, f"figS2_hydrograph_{r}")
    return out


def fig_missing(ctx, res):
    import matplotlib.pyplot as plt
    d = res.get("missing", {}).get("per_basin")
    if d is None or d.empty:
        return []
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    groups = list(d.groupby(["test", "model", "eval_mode"]))
    for i, ((test, model, mode), g) in enumerate(groups):
        color = BLUE if mode == "carry" else VERMILION
        ax.boxplot([g["NSE"].dropna()], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": color, "alpha": 0.25, "edgecolor": color}, medianprops={"color": color})
    ax.set_xticks(range(len(groups)), [f"{t}\n{m}\n{e}" for (t, m, e), _ in groups], fontsize=5.5)
    ax.set_ylabel("NSE (synthetic basins)")
    light_grid(ax)
    panel(ax, "", "Missing forcing: carry (blue) vs reset (red)")
    fig.tight_layout()
    return save(fig, ctx, "figS3_missing_forcing")


# ----------------------------------------------------------------------------------------------------------------------
# Regime studies
# ----------------------------------------------------------------------------------------------------------------------
REGIME_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#6E6E6E", "#F0E442"]
REGIME_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def _regime_order(ctx):
    return ctx.regime_order or sorted(set(ctx.regimes.values()))


def fig_regime_map(ctx, res):
    """Where the basins of a regime study are (gauge coordinates from CAMELS), coloured by regime."""
    import matplotlib.pyplot as plt
    f = ctx.out / "basin_lists" / "regimes.csv"
    if not ctx.regimes or not f.is_file():
        return []
    df = pd.read_csv(f, dtype={"basin": str})
    if not {"gauge_lat", "gauge_lon"} <= set(df.columns):
        return []
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    pool = df[df["role"] == "not drawn"]
    ax.scatter(pool["gauge_lon"], pool["gauge_lat"], s=5, color="#D0D0D0", lw=0, label="not drawn", zorder=1)
    for i, regime in enumerate(_regime_order(ctx)):
        for role, filled in (("train", True), ("ungauged", False)):
            g = df[(df["regime"] == regime) & (df["role"] == role)]
            if g.empty:
                continue
            c = REGIME_COLORS[i % len(REGIME_COLORS)]
            ax.scatter(g["gauge_lon"], g["gauge_lat"], s=18, marker=REGIME_MARKERS[i % len(REGIME_MARKERS)],
                       facecolor=c if filled else "white", edgecolor=c, lw=0.9, zorder=3,
                       label=f"{regime.replace('_', ' ')} ({'training' if filled else 'held out'}, n = {len(g)})")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect(1.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6.5)
    panel(ax, "a", "Basins of the regime study: regimes from training-period data only")
    return save(fig, ctx, "fig11_regime_map")


def fig_regime_gains(ctx, res):
    """Median paired NSE difference (95 % bootstrap interval) of each comparison within each regime."""
    import matplotlib.pyplot as plt
    st = res.get("regimes", {}).get("stats")
    if st is None or st.empty:
        return []
    st = st[(st["metric"] == "NSE") & (st["source"] == "main")]
    panels = [(r, t) for r in ("daily", "hourly") for t in ("gauged", "ungauged")
              if not st[(st["resolution"] == r) & (st["test"] == t)].empty]
    if not panels:
        return []
    order = _regime_order(ctx)
    margin = ctx.cfg["statistics"].get("equivalence_margin")
    ncol = 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.3 * nrow + 0.5), squeeze=False)
    letters = iter("abcdefgh")
    for ax, (r, t) in zip(axes.ravel(), panels):
        sub = st[(st["resolution"] == r) & (st["test"] == t)]
        pairs = list(dict.fromkeys(zip(sub["model"], sub["against"])))
        off = np.linspace(-0.22, 0.22, len(pairs)) if len(pairs) > 1 else [0.0]
        if margin:
            ax.axvspan(-float(margin), float(margin), color="#EFEFEF", zorder=0, lw=0)
        ax.axvline(0, color="#777777", lw=0.6)
        for k, (a, b) in enumerate(pairs):
            st_a = style_of(a)
            g = sub[(sub["model"] == a) & (sub["against"] == b)].set_index("regime").reindex(order)
            y = np.arange(len(order)) + off[k]
            sig = (g["p_holm"] < 0.05).to_numpy()
            ax.hlines(y, g["ci_low"], g["ci_high"], color=st_a["color"], lw=1.1)
            ax.scatter(g["median_diff"], y, marker=st_a["marker"], s=22, zorder=3, edgecolor=st_a["color"],
                       facecolor=[st_a["color"] if s else "white" for s in sig], lw=1.0,
                       label=f"{short(a)} minus {short(b)}")
        ax.set_yticks(np.arange(len(order)))
        ns = sub.groupby("regime")["n_basins"].max().reindex(order)
        ax.set_yticklabels([f"{o.replace('_', ' ')} (n = {int(n) if np.isfinite(n) else 0})" for o, n in
                            zip(order, ns.to_numpy(float))])
        ax.invert_yaxis()
        ax.set_xlabel("ΔNSE (median over basins, 95 % CI)")
        light_grid(ax, "x")
        panel(ax, next(letters), f"{RES_LABEL[r]}, {TEST_LABEL[t]}")
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    extra = []
    if margin:
        from matplotlib.patches import Patch
        extra.append((Patch(color="#EFEFEF"), f"equivalence margin (±{margin:g})"))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2.0, h_pad=2.0)
    shared_legend(fig, axes, ncol=3, extra=extra, top=1.0)
    fig.text(0.5, 0.905, "filled: Holm-corrected Wilcoxon p < 0.05; open: not significant", ha="center", fontsize=6.5,
             color=GREY)
    return save(fig, ctx, "fig12_regime_gains")


def fig_seasonal_gains(ctx, res):
    """Median paired NSE difference by season (columns) and regime (rows), for the first comparison of each
    resolution: is a persistent model's gain where its memory should matter?"""
    import matplotlib.pyplot as plt
    se = res.get("seasonal", {}).get("by_season")
    if se is None or se.empty:
        return []
    se = se[se["test"] == "gauged"]
    cols = [r for r in ("daily", "hourly") if not se[se["resolution"] == r].empty]
    if not cols:
        return []
    fig, axes = plt.subplots(1, len(cols), figsize=(7.2, 0.42 * len(set(se["regime"])) + 1.6), squeeze=False,
                             sharey=True)
    seasons = ["DJF", "MAM", "JJA", "SON"]
    vmax = float(np.nanmax(np.abs(se["median_diff"]))) if np.isfinite(se["median_diff"]).any() else 0.1
    vmax = max(0.02, min(0.3, vmax))
    letters = iter("abcd")
    im = None
    for ax, r in zip(axes[0], cols):
        sub = se[se["resolution"] == r]
        a, b = next(iter(zip(sub["model"], sub["against"])))
        sub = sub[(sub["model"] == a) & (sub["against"] == b)]
        rows = [g for g in (["all"] + _regime_order(ctx) if ctx.regimes else ["all"]) if g in set(sub["regime"])]
        grid = sub.pivot_table(index="regime", columns="season", values="median_diff").reindex(index=rows,
                                                                                               columns=seasons)
        sig = sub.pivot_table(index="regime", columns="season", values="p_holm").reindex(index=rows, columns=seasons)
        im = ax.imshow(grid.to_numpy(float), cmap="PuOr", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(seasons)):
                v, p = grid.iat[i, j], sig.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.2f}{'*' if np.isfinite(p) and p < 0.05 else ''}", ha="center",
                            va="center", fontsize=6.5, color="white" if abs(v) > 0.6 * vmax else "#111111")
        ax.set_xticks(range(len(seasons)))
        ax.set_xticklabels(seasons)
        ax.set_yticks(range(len(rows)))
        if ax is axes[0][0]:
            ax.set_yticklabels([x.replace("_", " ") for x in rows])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        panel(ax, next(letters))
        ax.set_title(f"{RES_LABEL[r]}: {short(a)}\nminus {short(b)}", fontsize=7, loc="left", pad=5)
    fig.subplots_adjust(wspace=0.08, top=0.8)
    cb = fig.colorbar(im, ax=list(axes[0]), shrink=0.85, pad=0.02)
    cb.set_label("ΔNSE within the season (median over gauged basins)", fontsize=7)
    fig.text(0.01, -0.02, "* Holm-corrected Wilcoxon p < 0.05 (over regimes and seasons of the panel)", fontsize=6.5,
             color=GREY)
    return save(fig, ctx, "fig13_seasonal_gains")


def fig_accuracy_vs_cost(ctx, res):
    """Median test NSE (gauged basins) against training time of every trained model: the accuracy-cost frontier."""
    import matplotlib.pyplot as plt
    pts = []
    m = res.get("main", {}).get("summary")
    if m is not None and not m.empty:
        g = m[m["test"] == "gauged"]
        pts += [(r.resolution, r.model, r.NSE_median, r.train_minutes, "main") for r in g.itertuples()]
    d = res.get("depth", {}).get("summary")
    if d is not None and not d.empty:
        g = d[d["test"] == "gauged"]
        pts += [(r.resolution, r.model, r.median, r.train_minutes, "depth") for r in g.itertuples()]
    tv = res.get("tuning", {}).get("variants")
    if tv is not None and not tv.empty:
        pts += [(r.resolution, r.model, r.test_gauged_NSE, r.train_minutes, "tuning") for r in tv.itertuples()]
    df = pd.DataFrame(pts, columns=["resolution", "model", "NSE", "minutes", "source"]).dropna()
    df = df[df["minutes"] > 0].drop_duplicates(["resolution", "model"])
    if df.empty:
        return []
    cols = [r for r in ("daily", "hourly") if r in set(df["resolution"])]
    fig, axes = plt.subplots(1, len(cols), figsize=(7.2, 3.0), squeeze=False)
    letters = iter("ab")
    for ax, r in zip(axes[0], cols):
        sub = df[df["resolution"] == r].sort_values("minutes")
        for row in sub.itertuples():
            kw = line_kw(row.model)
            ax.scatter(row.minutes, row.NSE, marker=kw["marker"], s=26, edgecolor=kw["color"],
                       facecolor=kw.get("mfc", kw["color"]), lw=1.0, zorder=3, label=kw["label"])
            if row.source == "main":
                ax.annotate(short(row.model), (row.minutes, row.NSE), textcoords="offset points", xytext=(4, 3),
                            fontsize=6)
        best = -np.inf
        frontier = []
        for row in sub.itertuples():                      # cheapest model at each accuracy level
            if row.NSE > best:
                best = row.NSE
                frontier.append((row.minutes, row.NSE))
        if len(frontier) > 1:
            fx, fy = zip(*frontier)
            ax.step(fx, fy, where="post", color="#999999", lw=0.8, zorder=1, label="accuracy–cost frontier")
        ax.set_xscale("log")
        plain_log(ax)
        ax.set_xlabel("Training time per run (min, median over seeds)")
        ax.set_ylabel("Median NSE, gauged basins")
        light_grid(ax, "both")
        panel(ax, next(letters), f"{RES_LABEL[r]}: every trained model (n = {len(sub)})")
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.0)
    shared_legend(fig, axes, ncol=4)
    return save(fig, ctx, "fig14_accuracy_vs_cost")


def fig_tuning(ctx, res):
    """Validation NSE of every tuning variant, grouped by strategy; the chosen variant (best on validation) filled."""
    import matplotlib.pyplot as plt
    tv = res.get("tuning", {}).get("variants")
    if tv is None or tv.empty:
        return []
    cols = [r for r in ("daily", "hourly") if r in set(tv["resolution"])]
    fig, axes = plt.subplots(1, len(cols), figsize=(7.2 if len(cols) > 1 else 4.2, 0.28 * len(tv) / len(cols) + 1.4),
                             squeeze=False)
    letters = iter("ab")
    for ax, r in zip(axes[0], cols):
        sub = tv[tv["resolution"] == r].sort_values(["strategy", "validation_NSE"])
        y = np.arange(len(sub))
        for yi, row in zip(y, sub.itertuples()):
            kw = line_kw(row.model)
            ax.scatter(row.validation_NSE, yi, marker=kw["marker"], s=28, edgecolor=kw["color"],
                       facecolor=kw["color"] if row.chosen else "white", lw=1.0, zorder=3)
            ax.scatter(row.test_gauged_NSE, yi, marker="|", s=40, color="#555555", zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels([short(m) for m in sub["model"]], fontsize=6.5)
        ax.set_xlabel("Median NSE (markers: validation period; bars: test period)")
        light_grid(ax, "x")
        panel(ax, next(letters), f"{RES_LABEL[r]}: tuning variants (filled = chosen on validation)")
    fig.tight_layout()
    return save(fig, ctx, "fig15_tuning")
