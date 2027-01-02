"""Figures of the combined paper.

cp_results.make_all gathers what the figures need into a FigureContext and saves it, with the result tables, as
results/figure_data.pkl; `combined_paper.py figures --out-dir DIR` redraws every figure from that file alone (no data
directory and no runs are needed, so the figures can be restyled anywhere).

One style for every figure:
  * colour = training method (Okabe & Ito, colour-blind safe): parallel persistent blue, homogeneous persistent green,
    FSSTS-LSTM vermilion, MTS-LSTM reddish purple; every method also has its own marker; a model trained without
    state carry keeps its method's colour and marker, with a dashed line and open markers;
  * Liberation Sans (bundled in assets/fonts; metrics of Arial), three sizes: 8 pt for axis labels and panel titles,
    7 pt for tick labels, legends and annotations; panels labelled (a), (b), ... as Copernicus journals ask;
  * legends above the panels or in an empty corner, never on data; explanations in results/figures/CAPTIONS.md;
  * page width 7.2 in (183 mm) or one column 3.5 in (89 mm); PDF (fonts embedded) and PNG.
After drawing, every figure is checked: text that overlaps other text or lies on plotted data is reported in the
console and in RESULTS.md. A figure whose results do not exist is skipped.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import cp_setup as S

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
PAGE, COLUMN = 7.2, 3.5                        # inches: two-column and one-column width
TEXT_WIDTH = 6.3                               # inches: text width of the article (16 cm), for schematics
FS, FS_SMALL = 8, 7                            # axis labels, titles | ticks, legends, annotations

BLUE, GREEN, VERMILION, PURPLE = "#0072B2", "#009E73", "#D55E00", "#CC79A7"
NAVY, INK, GREY, LIGHT = "#00406B", "#222222", "#6B6B6B", "#C8C8C8"

STYLE = {
    "parallel": {"color": BLUE, "ls": "-", "marker": "o", "label": "Parallel persistent LSTM", "short": "Parallel"},
    "parallel-nocarry": {"color": BLUE, "ls": "--", "marker": "o", "open": True,
                         "label": "Parallel, no state carry", "short": "Parallel, no carry"},
    "parallel-burnin": {"color": NAVY, "ls": "-.", "marker": "P", "label": "Parallel + burn-in",
                        "short": "Parallel + burn-in"},
    "homogeneous": {"color": GREEN, "ls": "-", "marker": "s", "label": "Homogeneous persistent LSTM",
                    "short": "Homogeneous"},
    "homogeneous-nocarry": {"color": GREEN, "ls": "--", "marker": "s", "open": True,
                            "label": "Homogeneous, no state carry", "short": "Homogeneous, no carry"},
    "fssts": {"color": VERMILION, "ls": "-", "marker": "^", "label": "FSSTS-LSTM", "short": "FSSTS-LSTM"},
    "mts": {"color": PURPLE, "ls": "-", "marker": "D", "label": "MTS-LSTM", "short": "MTS-LSTM"},
}
FAMILY_ORDER = ["parallel", "parallel-nocarry", "parallel-burnin", "homogeneous", "homogeneous-nocarry", "mts",
                "fssts"]
RES_LABEL = {"daily": "Daily", "hourly": "Hourly"}
TEST_LABEL = {"gauged": "gauged basins", "ungauged": "held-out basins"}
REGIME_NAME = {"preselected_nonstationary": "Non-stationary (pre-selected)",
               "preselected_snow_pnw": "Pacific NW snow (pre-selected)",
               "multi_year": "Multi-year memory", "snow": "Snow", "groundwater": "Groundwater", "dry": "Dry",
               "flashy": "Flashy", "intermediate": "Intermediate", "all": "All basins"}
REGIME_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#000000", "#8C6D31"]
REGIME_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]


# ======================================================================================================================
# What the figures need (picklable, so that figures can be redrawn without the runs)
# ======================================================================================================================
class FigureContext:
    FIELDS = ("cfg", "n_train", "n_held", "regimes", "regime_order", "regime_table", "attributes", "hydrographs")

    def __init__(self, cfg, res_dir, n_train=0, n_held=0, regimes=None, regime_order=None, regime_table=None,
                 attributes=None, hydrographs=None):
        self.cfg, self.res_dir = cfg, Path(res_dir)
        self.n_train, self.n_held = int(n_train), int(n_held)
        self.regimes, self.regime_order = dict(regimes or {}), list(regime_order or [])
        self.regime_table, self.attributes = regime_table, attributes
        self.hydrographs = hydrographs or {}
        self.notes, self.captions = [], {}

    # -- built from the run directory (cp_results.Context) ----------------------------------------------------------
    @classmethod
    def gather(cls, ctx, res: dict):
        table = None
        f = ctx.out / "basin_lists" / "regimes.csv"
        if ctx.regimes and f.is_file():
            table = pd.read_csv(f, dtype={"basin": str})
        attrs = None
        if table is not None:
            attrs = table.set_index("basin")
        else:
            try:
                attrs = S.basin_attributes(ctx.cfg, ctx.train_basins + ctx.held_basins, ["baseflow_index"], ctx.out)
            except (Exception, SystemExit) as err:  # noqa: BLE001 - one attribute file must not stop the figures
                ctx.notes.append(f"figures: no basin attributes ({err})")
        out = cls(ctx.cfg, ctx.res_dir, ctx.n_train, len(ctx.held_basins), ctx.regimes, ctx.regime_order, table,
                  attrs, None)
        try:
            out.hydrographs = _gather_hydrographs(ctx, res)
        except Exception as err:  # noqa: BLE001
            ctx.notes.append(f"figures: no hydrographs ({type(err).__name__}: {err})")
        return out

    # -- saved with the result tables -------------------------------------------------------------------------------
    def dump(self, res: dict, path: Path = None) -> Path:
        path = Path(path or self.res_dir / "figure_data.pkl")
        state = {k: getattr(self, k) for k in self.FIELDS}
        with path.open("wb") as f:
            pickle.dump({"format": 1, "context": state, "results": res}, f, protocol=4)
        return path

    @classmethod
    def load(cls, path: Path, res_dir: Path = None):
        with Path(path).open("rb") as f:
            d = pickle.load(f)
        out = cls(res_dir=res_dir or Path(path).parent, **d["context"])
        return out, d["results"]


def _gather_hydrographs(ctx, res: dict) -> dict:
    """Seed-ensemble series of the held-out basin whose NSE is the median of the reference model, for every main
    model (only that basin is kept)."""
    import cp_results as R
    pb = res.get("main", {}).get("per_basin")
    if pb is None or pb.empty:
        return {}
    ref = ctx.cfg["statistics"]["reference"]
    out = {}
    for r in ("daily", "hourly"):
        sub = pb[(pb["tag"] == "ungauged") & (pb["resolution"] == r)]
        if sub.empty or ref.get(r) not in set(sub["model"]):
            continue
        rs = sub[sub["model"] == ref[r]].dropna(subset=["NSE"])
        if rs.empty:
            continue
        row = rs.iloc[(rs["NSE"] - rs["NSE"].median()).abs().argsort().iloc[0]]
        series = {}
        for model in sub["model"].unique():
            ens = R.ensemble(ctx, ctx.result_files("ungauged", S.parse_model(model)), r)
            if row["basin"] in ens:
                o, s = ens[row["basin"]][0], ens[row["basin"]][1]
                series[model] = pd.DataFrame({"obs": o, "sim": s}).astype("float32")
        out[r] = {"basin": row["basin"], "reference": ref[r], "nse": float(row["NSE"]), "series": series}
    # one gauged basin per regime (figures.hydrograph_regimes): the basin whose reference NSE is that regime's median
    want = (ctx.cfg.get("figures") or {}).get("hydrograph_regimes") or []
    regimes = ctx.regimes or {}
    r = "hourly"
    sub = pb[(pb["tag"] == "gauged") & (pb["resolution"] == r)]
    if want and not sub.empty and ref.get(r) in set(sub["model"]):
        rs = sub[sub["model"] == ref[r]].dropna(subset=["NSE"]).copy()
        rs["regime"] = rs["basin"].map(regimes)
        files = {m: ctx.result_files("gauged", S.parse_model(m)) for m in sub["model"].unique()}
        ens = {m: R.ensemble(ctx, f, r) for m, f in files.items()}
        for regime in want:
            g = rs[rs["regime"] == regime]
            if g.empty:
                continue
            row = g.iloc[(g["NSE"] - g["NSE"].median()).abs().argsort().iloc[0]]
            series = {}
            for model, e in ens.items():
                if row["basin"] in e:
                    o, sim = e[row["basin"]][0], e[row["basin"]][1]
                    series[model] = pd.DataFrame({"obs": o, "sim": sim}).astype("float32")
            nwm = nwm_series(ctx, row["basin"])
            out[f"regime_{regime}"] = {"basin": row["basin"], "regime": regime, "reference": ref[r],
                                       "nse": float(row["NSE"]), "series": series, "nwm": nwm}
    return out


def nwm_series(ctx, basin: str):
    """Hourly National Water Model flow of one basin (statistics.nwm_dir, written by nwm_reference.py), or None."""
    d = (ctx.cfg.get("statistics") or {}).get("nwm_dir")
    f = Path(d).expanduser() / f"{basin}.csv" if d else None
    if f is None or not f.is_file():
        return None
    return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0].astype("float32")


# ======================================================================================================================
# Style
# ======================================================================================================================
def apply_style():
    import matplotlib as mpl
    from cycler import cycler
    from matplotlib import font_manager
    for f in sorted((ASSETS / "fonts").glob("*.ttf")):
        try:
            font_manager.fontManager.addfont(str(f))
        except Exception:  # noqa: BLE001 - a font that cannot be read: fall back below
            pass
    have = {e.name for e in font_manager.fontManager.ttflist}
    main = next((n for n in ("Liberation Sans", "Arial", "Helvetica") if n in have), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [main, "DejaVu Sans"], "font.size": FS,
        "mathtext.fontset": "custom", "mathtext.rm": main, "mathtext.it": f"{main}:italic",
        "mathtext.bf": f"{main}:bold", "mathtext.sf": main, "mathtext.cal": main, "mathtext.tt": "DejaVu Sans Mono",
        "mathtext.default": "regular",
        "axes.titlesize": FS, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 4,
        "axes.labelsize": FS, "axes.labelpad": 2.5, "axes.linewidth": 0.6, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.unicode_minus": True, "axes.prop_cycle": cycler(color=[BLUE, GREEN, VERMILION, PURPLE, GREY]),
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3,
        "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.fontsize": FS_SMALL, "legend.title_fontsize": FS_SMALL, "legend.frameon": False,
        "legend.handlelength": 1.8, "legend.handletextpad": 0.5, "legend.columnspacing": 1.5,
        "legend.labelspacing": 0.35, "legend.borderaxespad": 0.4, "legend.borderpad": 0.2,
        "lines.linewidth": 1.2, "lines.markersize": 4, "lines.markeredgewidth": 0.8, "patch.linewidth": 0.6,
        "errorbar.capsize": 0, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 100,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def style_of(model_id: str) -> dict:
    return STYLE[S.parse_model(model_id).family]


def lighten(color, amount: float = 0.62):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def line_kw(model_id: str, **extra) -> dict:
    st = style_of(model_id)
    kw = {"color": st["color"], "ls": st["ls"], "marker": st["marker"], "label": st["label"]}
    if st.get("open"):
        kw.update({"mfc": "white", "mec": st["color"]})
    kw.update(extra)
    return kw


def handle(family=None, model=None, line=True, marker=True, **kw):
    """Legend handle of a method (family) or a model."""
    from matplotlib.lines import Line2D
    st = STYLE[family] if family else style_of(model)
    d = {"color": st["color"], "ls": st["ls"] if line else "none", "marker": st["marker"] if marker else None,
         "ms": 4.5, "label": st["label"]}
    if st.get("open"):
        d.update({"mfc": "white", "mec": st["color"]})
    d.update(kw)
    return Line2D([], [], **d)


def plain_handle(label, **kw):
    from matplotlib.lines import Line2D
    d = {"color": GREY, "ls": "none", "marker": "o", "ms": 4.5}
    d.update(kw)
    return Line2D([], [], label=label, **d)


def sig_handles():
    return [plain_handle("Holm-corrected Wilcoxon p < 0.05", mfc=GREY, mec=GREY),
            plain_handle("not significant", mfc=lighten(GREY), mec=GREY)]


def short(model_id: str) -> str:
    """Compact name of a model: method, segment or sequence length, basins per batch and options."""
    s = S.parse_model(model_id)
    if s.strategy == "mts":
        return "MTS-LSTM"
    L = f"{s.length // 24} d" if s.resolution == "hourly" and s.length % 24 == 0 else \
        f"{s.length} {'d' if s.resolution == 'daily' else 'h'}"
    extra = []
    if s.nocarry:
        extra.append("no carry")
    if s.strategy == "parallel" and s.burn_in:
        extra.append(f"burn-in {s.burn_in}")
    if s.lr_x > 1:
        extra.append(f"LR ×{s.lr_x:g}")
    if s.lr_d > 1:
        extra.append(f"LR ÷{s.lr_d:g}")
    if s.upd:
        extra.append(f"≥ {s.upd}k updates")
    if s.strategy == "homogeneous":
        base = f"Homogeneous, {L} × {s.batch}"
    elif s.strategy == "parallel":
        base = f"Parallel, {L}, {'all basins' if s.n_basins is None else f'{s.n_basins} basins'} per update"
    elif s.strategy == "fssts":
        base = f"FSSTS-LSTM, {L} sequence"
    else:
        return S.describe(s)
    return ", ".join([base] + extra)


def pair_label(a: str, b: str) -> str:
    return f"{style_of(a)['short']} − {style_of(b)['short']}"


def regime_label(r: str) -> str:
    r = S.group_name(r)
    return REGIME_NAME.get(r, r.replace("_", " ").capitalize())


def model_order(models) -> list:
    return sorted(models, key=lambda m: (FAMILY_ORDER.index(S.parse_model(m).family), m))


def fmt_nse(values) -> list:
    """Two decimals, three where two would print the same value for different numbers."""
    v = [float(x) for x in values]
    two = [f"{x:.2f}" for x in v]
    if len(set(two)) < len(set(np.round(v, 4))):
        return [f"{x:.3f}" for x in v]
    return two


def period_text(cfg, name: str) -> str:
    p = cfg["periods"][name]
    a, b = (p[0], p[1]) if isinstance(p, (list, tuple)) else (p["start"], p["end"])
    a, b = pd.to_datetime(str(a), dayfirst=True), pd.to_datetime(str(b), dayfirst=True)
    return f"{a:%b %Y}–{b:%b %Y}"


# ----------------------------------------------------------------------------------------------------------------------
# Axes helpers
# ----------------------------------------------------------------------------------------------------------------------
def figure(width, height, nrows=1, ncols=1, w_pad=0.04, h_pad=0.04, wspace=0.04, hspace=0.06, **kw):
    import matplotlib.pyplot as plt
    try:
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False, layout="constrained", **kw)
    except TypeError:                                   # matplotlib < 3.5
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False, constrained_layout=True, **kw)
    try:
        fig.get_layout_engine().set(w_pad=w_pad, h_pad=h_pad, wspace=wspace, hspace=hspace)
    except AttributeError:
        fig.set_constrained_layout_pads(w_pad=w_pad, h_pad=h_pad, wspace=wspace, hspace=hspace)
    return fig, axes


def panel(ax, letter: str, title: str = None):
    """Panel label (a), (b), ... and a short title naming what the axes do not."""
    ax.set_title(f"({letter})" + (f" {title}" if title else ""), loc="left", fontsize=FS)


def letters(n: int):
    return iter("abcdefghijklmnopqrstuvwxyz"[:n])


def log_axis(ax, axis="x", base=10, subs=(1.0, 2.0, 5.0)):
    """Log axis with plain tick labels (1, 2, 5, 10, ..., 1k, 10k)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    def plain(v, _):
        if v <= 0:
            return ""
        if v >= 1000:
            k = v / 1000
            return f"{k:g}k"
        if v >= 0.001:
            return f"{v:g}"
        m, e = f"{v:.1e}".split("e")
        return f"{float(m):g}×10$^{{{int(e)}}}$"
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log", base=base)
    a.set_major_locator(LogLocator(base=base, subs=subs if base == 10 else (1.0,)))
    a.set_major_formatter(FuncFormatter(plain))
    a.set_minor_formatter(NullFormatter())
    a._cp_plain_log = base                      # ticks thinned to the range once the limits are known


def _adapt_log_ticks(fig):
    """Plain-labelled log axes: 1-2-5 ticks within two decades, fewer over wider ranges (labels must not touch)."""
    from matplotlib.ticker import LogLocator
    for ax in fig.axes:
        for a in (ax.xaxis, ax.yaxis):
            base = getattr(a, "_cp_plain_log", None)
            if base != 10:
                continue
            lo, hi = sorted(a.get_view_interval())
            if not (lo > 0 and hi > lo):
                continue
            dec = np.log10(hi / lo)
            subs = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0) if dec < 0.8 else (1.0, 2.0, 5.0) if dec <= 1.7 else \
                (1.0, 3.0) if dec <= 2.6 else (1.0,)
            a.set_major_locator(LogLocator(base=10, subs=subs))
        for name, a in (("x", ax.xaxis), ("y", ax.yaxis)):
            if not getattr(a, "_cp_sci_log", False):
                continue
            dl = ax.dataLim
            lo, hi = sorted((dl.x0, dl.x1) if name == "x" else (dl.y0, dl.y1))
            if lo > 0 and hi > lo and np.log10(hi / lo) < 3.5:
                lims = (10 ** np.floor(np.log10(lo) + 1e-9), 10 ** np.ceil(np.log10(hi) - 1e-9))
                (ax.set_xlim if name == "x" else ax.set_ylim)(*lims)


def sci_log(ax, axis="y"):
    """Log axis labelled 10⁻⁶, 10⁻⁴, ... for quantities spanning many decades (limits widened to whole decades)."""
    from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(base=10, numticks=7))
    a.set_major_formatter(LogFormatterMathtext())
    a.set_minor_formatter(NullFormatter())
    a._cp_sci_log = True


def value_ticks(ax, values, axis="x", labels=None, minor=False):
    """Ticks at the tested values themselves (sequence lengths, depths, basin counts), labelled plainly."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
    pairs = sorted({float(v): (labels[k] if labels else f"{float(v):g}") for k, v in enumerate(values)}.items())
    a = ax.xaxis if axis == "x" else ax.yaxis
    a._cp_plain_log = None
    a.set_major_locator(FixedLocator([v for v, _ in pairs]))
    a.set_major_formatter(FixedFormatter([s for _, s in pairs]))
    if not minor:
        a.set_minor_locator(NullLocator())


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color="#E6E6E6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def zero_line(ax, axis="y", value=0.0):
    (ax.axhline if axis == "y" else ax.axvline)(value, color="#8C8C8C", lw=0.6, zorder=1)


def legend_above(fig, handles, ncol=None):
    """One legend for the whole figure, above the panels (placed once the layout is known)."""
    handles = [h for h in handles if h is not None]
    seen, keep = set(), []
    for h in handles:
        if h.get_label() not in seen and not h.get_label().startswith("_"):
            seen.add(h.get_label())
            keep.append(h)
    if keep:
        fig._cp_top = {"handles": keep, "ncol": ncol or len(keep)}


def legend_columns(fig, columns):
    """Legend above the panels with one column per group of handles (blank entries fill the shorter columns)."""
    from matplotlib.lines import Line2D
    columns = [[h for h in col if h is not None] for col in columns]
    columns = [c for c in columns if c]
    if not columns:
        return
    rows = max(len(c) for c in columns)
    flat = []
    for c in columns:
        flat += c + [Line2D([], [], ls="none", marker=None, label=" ") for _ in range(rows - len(c))]
    fig._cp_top = {"handles": flat, "ncol": len(columns), "fixed": True}


def corner_legend(ax, handles, labels, title=None, locs=("upper left", "lower right", "upper right", "lower left")):
    """A small legend (per-panel numbers) in the first corner of `locs` that holds no data (placed at the end)."""
    ax._cp_inner = {"handles": list(handles), "labels": list(labels), "title": title, "locs": locs}


def errorbar(ax, x, med, lo, hi, color, **kw):
    med, lo, hi = (np.asarray(v, float) for v in (med, lo, hi))
    yerr = np.vstack([np.clip(med - lo, 0, None), np.clip(hi - med, 0, None)])
    return ax.errorbar(x, med, yerr=np.nan_to_num(yerr), color=color, elinewidth=0.8, **kw)


# ======================================================================================================================
# Layout: freeze, place legends, check for text on data, save
# ======================================================================================================================
def _densify(xy, step=2.0):
    if len(xy) < 2:
        return xy
    d = np.hypot(*np.diff(xy, axis=0).T)
    n = np.maximum(1, np.ceil(d / step).astype(int))
    parts = [xy[:1]]
    for a, b, k in zip(xy[:-1], xy[1:], n):
        parts.append(a + (b - a) * (np.arange(1, k + 1)[:, None] / k))
    return np.vstack(parts)


def _samples(ax):
    """Display coordinates of what is drawn in `ax`: points (x, y, radius) and filled polygons."""
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    px = ax.figure.dpi / 72
    pts, polys = [], []
    box = ax.bbox

    def add(xy, r):
        xy = np.asarray(xy, float).reshape(-1, 2)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy):
            inside = (xy[:, 0] >= box.x0 - 1) & (xy[:, 0] <= box.x1 + 1) & (xy[:, 1] >= box.y0 - 1) & \
                     (xy[:, 1] <= box.y1 + 1)
            xy = xy[inside]
            if len(xy):
                pts.append(np.column_stack([xy, np.full(len(xy), r)]))

    for line in ax.get_lines():
        if not line.get_visible() or line.get_gid() == "nocheck":
            continue
        xy = line.get_transform().transform(np.asarray(line.get_xydata(), float))
        xy = xy[np.isfinite(xy).all(axis=1)]
        if line.get_linestyle() not in ("None", "none", "", " ") and len(xy) > 1:
            add(_densify(xy), line.get_linewidth() * px / 2)
        if str(line.get_marker()) not in ("None", "none", "", " "):
            add(xy, line.get_markersize() * px / 2)
    for c in ax.collections:
        if not c.get_visible() or c.get_gid() == "nocheck":
            continue
        if isinstance(c, LineCollection):
            tr = c.get_transform()
            for seg in c.get_segments():
                if len(seg):
                    add(_densify(tr.transform(np.asarray(seg, float))), max(c.get_linewidth()) * px / 2)
        elif isinstance(c, PathCollection):
            off = np.asarray(c.get_offsets(), float)
            if len(off):
                sizes = c.get_sizes()
                r = np.sqrt(sizes.max() if len(sizes) else 20.0) * px / 2
                add(c.get_offset_transform().transform(off), r)
        elif isinstance(c, PolyCollection):
            tr = c.get_transform()
            polys += [tr.transform_path(p) for p in c.get_paths()]
    return (np.vstack(pts) if pts else np.zeros((0, 3))), polys


def _hits(samples, bb, pad=0.5) -> int:
    pts, polys = samples
    n = 0
    if len(pts):
        x, y, r = pts[:, 0], pts[:, 1], pts[:, 2]
        n += int(np.sum((x >= bb.x0 + pad - r) & (x <= bb.x1 - pad + r) & (y >= bb.y0 + pad - r) &
                        (y <= bb.y1 - pad + r)))
    if polys:
        gx, gy = np.meshgrid(np.linspace(bb.x0 + 1, bb.x1 - 1, 8), np.linspace(bb.y0 + 1, bb.y1 - 1, 4))
        g = np.column_stack([gx.ravel(), gy.ravel()])
        for p in polys:
            n += int(p.contains_points(g).sum())
    return n


def _freeze(fig):
    try:
        fig.set_layout_engine("none")
    except Exception:  # noqa: BLE001 - matplotlib < 3.6
        try:
            fig.set_constrained_layout(False)
        except Exception:  # noqa: BLE001
            pass


def _finalize(fig):
    fig.canvas.draw()
    _adapt_log_ticks(fig)
    fig.canvas.draw()
    _freeze(fig)
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        spec = getattr(ax, "_cp_inner", None)
        if not spec:
            continue
        samples = _samples(ax)
        best = None
        for loc in spec["locs"]:
            leg = ax.legend(spec["handles"], spec["labels"], loc=loc, title=spec["title"], handlelength=1.6)
            leg._legend_box.align = "left"
            n = _hits(samples, leg.get_window_extent(renderer))
            if n == 0:
                best = None
                break
            if best is None or n < best[0]:
                best = (n, loc)
        if best is not None:
            leg = ax.legend(spec["handles"], spec["labels"], loc=best[1], title=spec["title"], handlelength=1.6)
            leg._legend_box.align = "left"
    spec = getattr(fig, "_cp_top", None)
    if spec:
        ncol, handles = min(spec["ncol"], len(spec["handles"])), spec["handles"]
        while True:
            leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                             bbox_transform=fig.transFigure, ncol=ncol, frameon=False, borderaxespad=0.3)
            if leg.get_window_extent(renderer).width <= fig.bbox.width * 0.99 or ncol == 1:
                break
            leg.remove()
            if spec.get("fixed"):                      # too wide in columns: fall back to rows without blanks
                handles, spec["fixed"] = [h for h in handles if h.get_label() != " "], False
            ncol -= 1


def _text_boxes(fig, renderer):
    """(name, bbox) of every visible text, legend counted as one box."""
    out = []

    def add(name, artist):
        try:
            if artist is None or not artist.get_visible():
                return
            if hasattr(artist, "get_text") and not artist.get_text().strip():
                return
            out.append((name, artist.get_window_extent(renderer)))
        except Exception:  # noqa: BLE001
            pass
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible() or not ax.axison and not ax.texts:
            continue
        tag = f"axes {i}"
        for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            add(f"{tag} title", t)
        add(f"{tag} x label", ax.xaxis.label)
        add(f"{tag} y label", ax.yaxis.label)
        box = ax.get_window_extent(renderer)
        for axis, labels in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            for t in labels:                       # matplotlib keeps labels of ticks outside the view: not drawn
                try:
                    bb = t.get_window_extent(renderer)
                except Exception:  # noqa: BLE001
                    continue
                c = (bb.x0 + bb.x1) / 2 if axis == "x" else (bb.y0 + bb.y1) / 2
                lo, hi = (box.x0, box.x1) if axis == "x" else (box.y0, box.y1)
                if lo - 1 <= c <= hi + 1:
                    add(f"{tag} tick '{t.get_text()}'", t)
        for t in ax.texts:
            if t.get_gid() != "cell":
                add(f"{tag} text '{t.get_text()[:30]}'", t)
        if ax.get_legend() is not None:
            out.append((f"{tag} legend", ax.get_legend().get_window_extent(renderer)))
    for leg in fig.legends:
        out.append(("figure legend", leg.get_window_extent(renderer)))
    for t in fig.texts:
        if t.get_gid() != "watermark":
            add(f"figure text '{t.get_text()[:30]}'", t)
    return out


def check_layout(fig) -> list:
    """Text that overlaps other text, or lies on plotted data (lines, markers, error bars, bands)."""
    renderer = fig.canvas.get_renderer()
    boxes = _text_boxes(fig, renderer)
    problems = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (na, a), (nb, b) = boxes[i], boxes[j]
            if a.x0 + 0.5 < b.x1 and b.x0 + 0.5 < a.x1 and a.y0 + 0.5 < b.y1 and b.y0 + 0.5 < a.y1:
                problems.append(f"{na} overlaps {nb}")
    samples = {i: _samples(ax) for i, ax in enumerate(fig.axes) if ax.get_visible()}
    for name, bb in boxes:
        if " tick " in name or name.endswith("label"):
            continue
        for i, ax in enumerate(fig.axes):
            if i in samples and bb.overlaps(ax.bbox) and _hits(samples[i], bb) > 0:
                problems.append(f"{name} lies on data of axes {i}")
    return problems


def save(fig, ctx, name: str, caption: str = "") -> list:
    import matplotlib.pyplot as plt
    _finalize(fig)
    for p in check_layout(fig):
        msg = f"figure {name}: {p}"
        print("    " + msg)
        ctx.notes.append(msg)
    if ctx.cfg.get("_smoke"):
        fig.text(0.5, 0.5, "SMOKE TEST – NOT RESULTS", ha="center", va="center", rotation=25, fontsize=26,
                 color="#C00000", alpha=0.13, zorder=100, gid="watermark")
    out = []
    for fmt in ctx.cfg["figures"]["formats"]:
        path = ctx.res_dir / "figures" / f"{name}.{fmt}"
        fig.savefig(path, dpi=int(ctx.cfg["figures"]["dpi"]), bbox_inches="tight", pad_inches=0.03)
        out.append(path)
    plt.close(fig)
    if caption:
        ctx.captions[name] = caption
    return out


# ======================================================================================================================
def make_figures(ctx, res: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    apply_style()
    (ctx.res_dir / "figures").mkdir(parents=True, exist_ok=True)
    figures = []
    for fn in (fig_training_strategies, fig_state_age_samplers, fig_main_cdf, fig_depth_carry, fig_staleness, fig_memory, fig_train_deploy,
               fig_cost, fig_where, fig_synthetic, fig_ordering, fig_regime_map, fig_regime_gains, fig_seasonal_gains,
               fig_accuracy_vs_cost, fig_tuning, fig_seeds, fig_hydrographs, fig_missing):
        try:
            figures += fn(ctx, res) or []
        except Exception as err:  # noqa: BLE001 - one figure must not stop the others
            import traceback
            traceback.print_exc()
            ctx.notes.append(f"figure {fn.__name__}: {type(err).__name__}: {err}")
    write_captions(ctx)
    return figures


def write_captions(ctx):
    if not ctx.captions:
        return
    L = ["# Figure captions", "", "Generated with the figures; the numbers come from the same result tables.", ""]
    for name in sorted(ctx.captions):
        L += [f"## {name}", "", ctx.captions[name], ""]
    (ctx.res_dir / "figures" / "CAPTIONS.md").write_text("\n".join(L))


# ======================================================================================================================
# 0. Schematic of the three training strategies (no data needed)
# ======================================================================================================================
def fig_training_strategies(ctx, res):
    """Schematic of the three strategies on one training record, with the same length L for a sequence and a segment
    (as in the study: 365 days or 4320 hours for both)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
    fig, axes = figure(TEXT_WIDTH, 4.5, 3, 1, hspace=0.1, gridspec_kw={"height_ratios": [1.45, 1.05, 0.95]})
    basins = ["Basin 1", "Basin 2", "Basin 3"]
    L, T = 8, 24                                     # steps per sequence or segment; steps in the record
    light = lighten(VERMILION, 0.55)

    def setup(ax, top, bottom, time_axis=False):
        for k in range(len(basins)):
            ax.plot([0, T], [k, k], color="#DDDDDD", lw=0.8, zorder=0, gid="nocheck")
        ax.set_xlim(-0.6, T + 0.6)
        ax.set_ylim(bottom, top)
        ax.set_yticks(range(len(basins)), basins)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        if time_axis:
            ax.annotate("", xy=(T + 0.6, bottom), xytext=(-0.6, bottom), xycoords="data",
                        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.6, "shrinkA": 0, "shrinkB": 0})
            ax.set_xlabel("Time (steps of the training record)")

    def cells(ax, x0, y, n, height, color, last_only=False):
        """n time steps from x0: all in the loss (solid), or only the last one (FSSTS)."""
        for i in range(n):
            scored = (not last_only) or i == n - 1
            ax.add_patch(Rectangle((x0 + i, y - height / 2), 1, height, facecolor=color if scored else light,
                                   edgecolor="white", lw=0.5, zorder=2))
        ax.add_patch(Rectangle((x0, y - height / 2), n, height, facecolor="none",
                               edgecolor=VERMILION if last_only else "white", lw=0.8 if last_only else 1.6, zorder=3))

    def zero(ax, x, y):
        ax.plot([x], [y], ls="none", marker="o", ms=4.0, mfc="white", mec=INK, mew=0.8, zorder=5)

    def carry(ax, x, y, height):
        """Arc over the boundary at x: the final state of the segment on the left starts the one on the right."""
        ax.add_patch(FancyArrowPatch((x - 0.85, y - height / 2 - 0.02), (x + 0.85, y - height / 2 - 0.02),
                                     connectionstyle="arc3,rad=-0.55", arrowstyle="-|>", mutation_scale=6,
                                     color=INK, lw=0.7, zorder=6, shrinkA=0, shrinkB=0))

    def bracket(ax, x0, x1, y, text, above=True, ha="center"):
        d = -0.07 if above else 0.07
        ax.plot([x0, x0, x1, x1], [y - d, y, y, y - d], color=INK, lw=0.6, zorder=4, gid="nocheck")
        ax.text((x0 + x1) / 2 if ha == "center" else x0, y + (-0.04 if above else 0.04), text, ha=ha,
                va="bottom" if above else "top", fontsize=FS_SMALL, color=INK, zorder=4)

    # (a) FSSTS-LSTM: a sequence of L steps ends at every step of the record, so consecutive sequences overlap in
    # L - 1 steps; each starts from a zero state, only its last step enters the loss, and the sequences of all basins
    # are shuffled into updates (numbers: the update that uses each sequence)
    ax = axes[0, 0]
    setup(ax, -0.95, 2.5)
    hb, offs = 0.22, (-0.27, 0.0, 0.27)
    starts = {0: 2, 1: 13, 2: 6}                    # first of three consecutive sequences shown per basin
    updates = {0: (2, 1, 3), 1: (3, 2, 1), 2: (1, 3, 2)}
    for row, s0 in starts.items():
        for j, dy in enumerate(offs):
            x0 = s0 + j
            cells(ax, x0, row + dy, L, hb, VERMILION, last_only=True)
            zero(ax, x0, row + dy)
            ax.text(x0 + (L - 1) / 2, row + dy, str(updates[row][j]), ha="center", va="center", fontsize=FS_SMALL,
                    color=INK, zorder=4, gid="cell")
        ax.text(s0 + L + 2.5, row + offs[-1], "…", ha="left", va="center", fontsize=FS, color=INK)
    bracket(ax, starts[0], starts[0] + L, -0.27 - hb / 2 - 0.08, f"sequence: L steps")
    bracket(ax, starts[0] + 1, starts[0] + L, 0.27 + hb / 2 + 0.08, "shared by consecutive sequences: L − 1 steps",
            above=False)
    panel(ax, "a", "FSSTS-LSTM: overlapping sequences in random order")
    # (b) homogeneous persistent: the record cut into non-overlapping segments; one segment of one basin per update,
    # the state carried to that basin's next segment; basins in random order, each basin's segments in time order
    hs = 0.46
    order = [(0, 0), (2, 0), (0, 1), (1, 0), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)]   # (basin, segment) per update
    for letter, title, color, ink, numbers in (
            ("b", "Homogeneous persistent LSTM: one segment of one basin per update", GREEN, INK,
             {(row, j): k for k, (row, j) in enumerate(order, start=1)}),
            ("c", "Parallel persistent LSTM: one segment of every basin per update", BLUE, "white",
             {(row, j): j + 1 for row in range(3) for j in range(3)})):
        ax = axes[{"b": 1, "c": 2}[letter], 0]
        setup(ax, -0.6, 2.75 if letter == "b" else 2.5, time_axis=letter == "c")
        for (row, j), k in numbers.items():
            cells(ax, j * L, row, L, hs, color)
            ax.text(j * L + (L - 1) / 2, row, str(k), ha="center", va="center", fontsize=FS_SMALL, color=ink,
                    zorder=4, gid="cell")                  # centred in a step, clear of the step lines
            if j == 0:
                zero(ax, 0, row)
            else:
                carry(ax, j * L, row, hs)
        if letter == "b":
            bracket(ax, 0, L, 2 + hs / 2 + 0.1, "segment: L steps; segments do not overlap, so each step is used "
                    "once per epoch", above=False, ha="left")
        panel(ax, letter, title)
    legend_above(fig, [Patch(facecolor=GREY, edgecolor="white", label="time step in the loss"),
                       Patch(facecolor=lighten(GREY, 0.55), edgecolor="white", label="input only"),
                       Line2D([], [], ls="none", marker="o", ms=4.0, mfc="white", mec=INK, label="zero initial state"),
                       Line2D([], [], ls="-", color=INK, lw=0.7, marker=">", ms=3.5, label="state carried over"),
                       Line2D([], [], ls="none", marker="$1$", ms=5, color=INK, label="number: update that uses it")],
                 ncol=5)
    cap = ("The three training strategies on one training record, drawn with the same length L for a sequence and a "
           "segment (8 steps here; 365 days or 4320 hours in the study). (a) FSSTS-LSTM: a sample is the input "
           "sequence of L steps that ends at a given step, run from a zero state; only its last step (daily) or last "
           "24 steps (hourly) enter the loss. A sequence ends at every step of the record (hourly: every 24 hours), so "
           "consecutive sequences of a basin share L - 1 steps (hourly: L - 24) and each step is input to up to L "
           "sequences; the sequences of all basins are shuffled, and an update holds 256 of them. (b) Homogeneous "
           "persistent LSTM: the record is cut into consecutive, non-overlapping segments of L steps, so each step is "
           "used once per epoch, and every step enters the loss. An update holds one segment of one basin (in the main "
           "comparison), and its final state starts that basin's next segment; basins come in random order, each "
           "basin's segments in time order. (c) Parallel persistent LSTM: the same segments, one of every basin from "
           "the same period per update. Gradients stop at the start of each update's segments in (b) and (c). "
           "Numbers: the update in which a sequence or segment is used.")
    return save(fig, ctx, "fig00_training_strategies", cap)


# ======================================================================================================================
# 1. State age of the samplers
# ======================================================================================================================
def fig_state_age_samplers(ctx, res):
    df = res.get("sampler")
    if df is None or df.empty:
        return []
    counts = sorted(int(n) for n in df["n_train"].unique())
    fig, axes = figure(COLUMN, 2.4)
    ax = axes[0, 0]
    h_par, h_hom = [], []
    for n in counts:
        d = df[df["n_train"] == n]
        par = d[d["strategy"] == "parallel"].sort_values("basins_per_batch")
        hom = d[d["strategy"] == "homogeneous"]
        this = n == ctx.n_train or len(counts) == 1
        ls = "-" if this else "--"
        tag = f"{n} basins" + (" (this study)" if n == ctx.n_train and len(counts) > 1 else "")
        x = par["basins_per_batch"].to_numpy(float)
        if this and len(x):
            ax.fill_between(x, par["p05"], par["p95"], color=BLUE, alpha=0.14, lw=0, zorder=1)
        h_par += ax.plot(x, par["mean"], color=BLUE, ls=ls, marker="o", ms=3.5, mfc=BLUE if this else "white",
                         label=f"Parallel, {tag}", zorder=3)
        if not hom.empty and len(x):
            hm = hom.iloc[0]
            if this:
                ax.fill_between([x.min(), x.max()], hm["p05"], hm["p95"], color=GREEN, alpha=0.12, lw=0, zorder=1)
            h_hom += ax.plot([x.min(), x.max()], [hm["mean"]] * 2, color=GREEN, ls=ls, label=f"Homogeneous, {tag}",
                             zorder=3)
    log_axis(ax, "x", base=2)
    log_axis(ax, "y")
    ax.set_xlabel("Basins per update (parallel strategy)")
    ax.set_ylabel("State age (optimizer updates)")
    ax.margins(x=0.04)
    legend_above(fig, h_par + h_hom, ncol=2)
    cap = ("State age of a carried state (number of optimizer updates between the update that produced a basin's state "
           "and the one that uses it), from the repository's samplers for one epoch of "
           f"{int(df['segment_days'].iloc[0]) if 'segment_days' in df.columns else 12}-day segments over the "
           f"training period ({period_text(ctx.cfg, 'train')}). Lines: mean; bands: 5–95 % range (this study's "
           "basin count). The parallel strategy's state age falls as 1/(basins per update); the homogeneous "
           "strategy's grows with the number of training basins.")
    return save(fig, ctx, "fig01_state_age_of_samplers", cap)


# ======================================================================================================================
# 2. Main comparison: distributions of NSE
# ======================================================================================================================
def fig_main_cdf(ctx, res):
    pb = res.get("main", {}).get("per_basin")
    if pb is None or pb.empty:
        return []
    panels = [(r, t) for r in ("daily", "hourly") for t in ("gauged", "ungauged")
              if not pb[(pb["resolution"] == r) & (pb["tag"] == t)].empty]
    if not panels:
        return []
    nrow = int(np.ceil(len(panels) / 2))
    fig, axes = figure(PAGE, 2.35 * nrow + 0.1, nrow, 2, sharex=True, sharey=True)
    q = pb.groupby(["resolution", "tag", "model"])["NSE"].quantile(0.15).min()
    xmin = 0.0 if not np.isfinite(q) or q >= 0 else max(-0.5, np.floor(q * 4) / 4)
    models_all = []
    lt = letters(len(panels))
    for ax, (r, t) in zip(axes.flat, panels):
        sub = pb[(pb["resolution"] == r) & (pb["tag"] == t)]
        models = model_order(sub["model"].unique())
        hs, meds = [], []
        for model in models:
            v = np.sort(sub.loc[sub["model"] == model, "NSE"].dropna().to_numpy(float))
            if v.size == 0:
                continue
            F = np.arange(1, v.size + 1) / v.size
            xs = np.r_[np.repeat(v, 2), max(1.0, v[-1])]
            ys = np.r_[0.0, np.repeat(F, 2)[:-1], 1.0]
            kw = line_kw(model)
            ax.plot(xs, ys, color=kw["color"], ls=kw["ls"], lw=1.3, zorder=3)
            hs.append(handle(model=model, marker=False, lw=1.3))
            meds.append(np.median(v))
            models_all.append(model)
        ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=1)
        ax.set_xlim(xmin, 1.0)
        ax.set_ylim(0, 1.0)
        grid(ax, "x")
        corner_legend(ax, hs, fmt_nse(meds), title="Median NSE",
                      locs=("upper left", "center left", "lower right"))
        n = sub.dropna(subset=["NSE"])["basin"].nunique()
        panel(ax, next(lt), f"{RES_LABEL[r]}, {TEST_LABEL[t]} (n = {n})")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("NSE")
    for ax in axes[:, 0]:
        ax.set_ylabel("Fraction of basins")
    legend_above(fig, [handle(model=m, marker=False, lw=1.3) for m in model_order(set(models_all))])
    seeds = len(ctx.cfg.get("seeds", []))
    cap = ("Cumulative distribution of the test-period NSE over basins "
           f"({period_text(ctx.cfg, 'test')}) of the seed-ensemble mean ({seeds} seeds), for basins used in "
           "training (gauged) and basins never seen in training (held out). The legend of each panel gives the median "
           f"NSE. The x axis starts at {xmin:g}; basins with lower NSE are included in the fractions. Training times "
           "are in Fig. 14 and RESULTS.md.")
    return save(fig, ctx, "fig02_main_comparison_cdf", cap)


# ======================================================================================================================
# 3. Carrying the state at every gradient depth
# ======================================================================================================================
def _main_model_depth_points(res) -> pd.DataFrame:
    """Held-out medians of the main-comparison models that the depth test did not train (FSSTS-LSTM with the 365-day
    and 4320-hour sequences, the homogeneous models with one segment per update), from the train-deploy test, which
    scores them the way they were trained on the same three seeds as the depth test."""
    td = res.get("train_deploy", {}).get("summary")
    if td is None or td.empty:
        return pd.DataFrame()
    rows = []
    for _, r in td[td["native"].astype(bool)].iterrows():
        try:
            spec = S.parse_model(r["model"])
        except ValueError:
            continue
        if spec.strategy not in ("fssts", "homogeneous"):
            continue
        rows.append({"resolution": r["resolution"], "test": "ungauged", "model": r["model"], "family": spec.family,
                     "depth_days": spec.depth_days(), "nocarry": False, "strategy": spec.strategy,
                     "median": r["median"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
    return pd.DataFrame(rows)


def fig_depth_carry(ctx, res):
    d = res.get("depth", {})
    s, g = d.get("summary"), d.get("gains")
    if s is None or s.empty:
        return []
    extra = _main_model_depth_points(res)          # points of the main models, so that every family is complete
    if not extra.empty:
        extra = extra[~extra["model"].isin(set(s["model"]))]
        s = pd.concat([s, extra], ignore_index=True)
    gm = d.get("gains_main")                       # carry minus reset of the main homogeneous models (paired)
    if gm is not None and not gm.empty:
        g = pd.concat([g, gm[~gm["model"].isin(set(g["model"]))]], ignore_index=True) if g is not None else gm
    rows = [r for r in ("daily", "hourly") if not s[(s["resolution"] == r) & (s["test"] == "ungauged")].empty]
    fig, axes = figure(PAGE, 2.3 * len(rows) + 0.1, len(rows), 2)
    lt = letters(2 * len(rows))
    fams_seen = []
    for i, r in enumerate(rows):
        ax = axes[i, 0]
        sub = s[(s["resolution"] == r) & (s["test"] == "ungauged")]
        fams = [f for f in ("fssts", "homogeneous-nocarry", "homogeneous", "parallel-nocarry", "parallel")
                if f in set(sub["family"])]
        for k, fam in enumerate(fams):
            f = sub[sub["family"] == fam].sort_values("depth_days")
            st = STYLE[fam]
            x = f["depth_days"].to_numpy(float) * (1 + 0.035 * (k - (len(fams) - 1) / 2))
            errorbar(ax, x, f["median"], f["ci_low"], f["ci_high"], st["color"], ls=st["ls"], marker=st["marker"],
                     mfc="white" if st.get("open") else st["color"], mec=st["color"], lw=1.1, zorder=3)
            fams_seen.append(fam)
        log_axis(ax, "x")
        depths = sorted(sub["depth_days"].unique())
        value_ticks(ax, depths)
        ax.margins(x=0.06)
        grid(ax)
        ax.set_ylabel("Median NSE, held-out basins")
        panel(ax, next(lt), RES_LABEL[r])
        ax2 = axes[i, 1]
        gg = g[(g["resolution"] == r) & (g["test"] == "ungauged")] if g is not None and not g.empty else pd.DataFrame()
        if gg.empty:
            ax2.set_visible(False)
            continue
        for k, (strategy, fam) in enumerate((("parallel", "parallel"), ("homogeneous", "homogeneous"))):
            f = gg[gg["strategy"] == strategy].sort_values("depth_days")
            if f.empty:
                continue
            st = STYLE[fam]
            x = f["depth_days"].to_numpy(float) * (1.04 if k else 0.96)
            sig = (f["p_holm"] < 0.05).to_numpy()
            errorbar(ax2, x, f["median_diff"], f["ci_low"], f["ci_high"], st["color"], ls="-", lw=1.0, marker=None,
                     zorder=2)
            ax2.scatter(x, f["median_diff"], marker=st["marker"], s=22, zorder=3, edgecolor=st["color"], lw=0.8,
                        facecolor=[st["color"] if q else lighten(st["color"]) for q in sig])
        zero_line(ax2)
        log_axis(ax2, "x")
        value_ticks(ax2, depths)
        ax2.set_xlim(ax.get_xlim())
        grid(ax2)
        ax2.set_ylabel("ΔNSE, carry − no carry")
        panel(ax2, next(lt), RES_LABEL[r])
    for ax in axes.flat:
        ax.set_xlabel("Gradient depth (days)")
    fams_seen = [f for f in ("parallel", "parallel-nocarry", "homogeneous", "homogeneous-nocarry", "fssts")
                 if f in fams_seen]
    legend_columns(fig, [[handle(f) for f in fams_seen if f.startswith("parallel")],
                         [handle(f) for f in fams_seen if f.startswith("homogeneous")],
                         [handle(f) for f in fams_seen if f == "fssts"], sig_handles()])
    cap = ("Left: median NSE over held-out basins (95 % bootstrap interval) against gradient depth, the length of "
           "history that back-propagation sees: the input sequence for FSSTS-LSTM, segment length × consecutive segments "
           "per update for the homogeneous strategy and the segment length for the parallel strategy. Dashed lines and "
           "open markers: the same models with the state reset at every segment. Right: per-basin gain from carrying "
           "the state (median and 95 % bootstrap interval); full markers: Holm-corrected Wilcoxon p < 0.05 over the "
           "depths of a panel (the main homogeneous models: over their own comparisons). The main-comparison models "
           "(FSSTS-LSTM with 365-day and 4320-hour sequences, homogeneous models with one segment per update) are "
           "scored on the same three seeds. Points of one depth are shifted slightly sideways so that they do not hide "
           "each other.")
    return save(fig, ctx, "fig03_carry_by_gradient_depth", cap)


# ======================================================================================================================
# 4. Staleness of the reused states
# ======================================================================================================================
def binned(x, y, bins):
    idx = np.digitize(x, bins)
    out = []
    for k in range(1, len(bins)):
        v = y[idx == k]
        v = v[np.isfinite(v)]
        if v.size >= 3:
            out.append((np.sqrt(bins[k - 1] * bins[k]), np.median(v), np.quantile(v, 0.25), np.quantile(v, 0.75)))
    return np.array(out)


def stale_style(model_id: str, n_train: int) -> dict:
    s = S.parse_model(model_id)
    if s.strategy == "homogeneous":
        return {"color": GREEN, "marker": "s", "ls": "-"}
    if s.burn_in:
        return {"color": NAVY, "marker": "P" if s.burn_in == 1 else "X", "ls": "-."}
    if s.n_basins is None or s.n_basins >= n_train:
        return {"color": BLUE, "marker": "o", "ls": "-"}
    return {"color": BLUE, "marker": "v", "ls": "--"}


def fig_staleness(ctx, res):
    from matplotlib.lines import Line2D
    sa = res.get("state_age", {})
    d, perf = sa.get("diagnostics"), sa.get("performance")
    if (d is None or d.empty) and (perf is None or perf.empty):
        return []
    fig, axes = figure(PAGE, 4.7, 2, 2)
    models = []
    if d is not None and not d.empty:
        d = d[np.isfinite(d["h_gap"]) & (d["resolution"] == "daily")]
    if d is not None and not d.empty:
        key = lambda m: (S.parse_model(m).strategy != "homogeneous", S.parse_model(m).burn_in,  # noqa: E731
                         -(S.parse_model(m).n_basins or ctx.n_train))
        models = sorted(d["model"].unique(), key=key)
        bins = np.unique(np.round(np.logspace(0, np.log10(max(2, d["state_age"].max()) + 1), 14)))
        d = d.assign(one_minus_cos=(1 - d["grad_cos"]).clip(lower=1e-12))
        for ax, col, ylabel, letter in ((axes[0, 0], "h_gap", "Relative gap, stored vs recomputed h", "a"),
                                        (axes[0, 1], "one_minus_cos", "1 − cosine, stored vs recomputed gradient", "b")):
            for m in models:
                sub = d[d["model"] == m]
                if sub["burn_in"].iloc[0]:
                    continue
                st = stale_style(m, ctx.n_train)
                b = binned(sub["state_age"].to_numpy(float), sub[col].to_numpy(float), bins)
                if b.size == 0:
                    ax.plot(sub["state_age"], sub[col], ls="none", marker=st["marker"], color=st["color"], ms=3,
                            alpha=0.6)
                    continue
                ax.fill_between(b[:, 0], b[:, 2], b[:, 3], color=st["color"], alpha=0.14, lw=0)
                ax.plot(b[:, 0], b[:, 1], color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5)
            log_axis(ax, "x")
            sci_log(ax, "y")
            ax.set_xlabel("State age (optimizer updates)")
            ax.set_ylabel(ylabel)
            panel(ax, letter)
        ax = axes[1, 0]
        for m in models:
            sub = d[d["model"] == m]
            st = stale_style(m, ctx.n_train)
            e = sub.groupby("epoch")["h_gap"].median()
            ax.plot(e.index, e.values, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5)
        lr = d.groupby("epoch")["lr"].first()
        for x in lr.index[lr.diff() < 0]:
            ax.axvline(x - 0.5, color=GREY, lw=0.6, ls=":", zorder=0)
        sci_log(ax, "y")
        from matplotlib.ticker import MaxNLocator
        epochs = sorted(d["epoch"].unique())
        if len(epochs) <= 4:
            value_ticks(ax, epochs, labels=[f"{int(e)}" for e in epochs])
            ax.margins(x=0.3)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Median relative gap of h")
        panel(ax, "c")
    else:
        for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
            ax.set_visible(False)
    ax = axes[1, 1]
    if perf is not None and not perf.empty:
        p = perf[(perf["resolution"] == "daily") & (perf["strategy"] == "parallel")]
        f = p[p["burn_in"] == 0].sort_values("basins_per_batch")
        if not f.empty:
            errorbar(ax, f["basins_per_batch"], f["median"], f["ci_low"], f["ci_high"], BLUE, marker="o", lw=1.1,
                     zorder=3)
        for burn in sorted(b for b in p["burn_in"].unique() if b):
            gb = p[p["burn_in"] == burn]
            st = stale_style(gb["model"].iloc[0], ctx.n_train)
            errorbar(ax, gb["basins_per_batch"] * 1.12, gb["median"], gb["ci_low"], gb["ci_high"], st["color"],
                     marker=st["marker"], ls="none", ms=5.5, zorder=3)
        h = perf[(perf["resolution"] == "daily") & (perf["strategy"] == "homogeneous")]
        for _, row in h.iterrows():
            st = stale_style(row["model"], ctx.n_train)
            ax.axhspan(row["ci_low"], row["ci_high"], color=GREEN, alpha=0.08, lw=0, zorder=0)
            ax.axhline(row["median"], color=st["color"], ls=st["ls"], lw=1.1, zorder=2)
            if row["model"] not in models:
                models.append(row["model"])
        for m in p["model"]:
            if m not in models:
                models.append(m)
        log_axis(ax, "x", base=2)
        bpb = sorted(p["basins_per_batch"].unique())
        value_ticks(ax, bpb, labels=[f"{int(b)} (all)" if b >= ctx.n_train else f"{int(b)}" for b in bpb])
        ax.margins(x=0.08)
        grid(ax)
        ax.set_xlabel("Basins per update (parallel strategy)")
        ax.set_ylabel("Median NSE, held-out basins")
        panel(ax, "d")
    else:
        ax.set_visible(False)
    handles = []
    for m in models:
        st = stale_style(m, ctx.n_train)
        handles.append(Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, label=short(m)))
    handles.append(Line2D([], [], color=GREY, ls=":", lw=0.8, label="learning-rate drop"))
    legend_above(fig, handles, ncol=3)
    cap = ("Staleness of reused states (daily models). (a) Relative difference between the stored initial state h of a "
           "segment and the state recomputed with the current weights, against the state's age; (b) 1 − cosine "
           "similarity of the gradients computed from the two states; lines: median in logarithmic bins of age, bands: "
           "interquartile range. (c) Median relative gap per epoch. (d) Median NSE over held-out basins (95 % bootstrap "
           "interval) of parallel models with different numbers of basins per update (state age ≈ training basins / "
           "basins per update), with burn-in variants shifted slightly to the right; horizontal line and band: the "
           "homogeneous model.")
    return save(fig, ctx, "fig04_staleness_of_reused_states", cap)


# ======================================================================================================================
# 5. Memory horizon
# ======================================================================================================================
def _break_marks(ax, x0, x1):
    """Two short slashes on the x axis between data coordinates x0 and x1 (a gap in a log axis)."""
    import matplotlib.transforms as mt
    xm = np.sqrt(x0 * x1)
    tr = mt.blended_transform_factory(ax.transData, ax.transAxes)
    for dx in (-0.06, 0.06):
        xx = xm * 10 ** dx
        ax.plot([xx / 1.06, xx * 1.06], [-0.025, 0.025], color=INK, lw=0.6, transform=tr, clip_on=False,
                gid="nocheck")


def fig_memory(ctx, res):
    from matplotlib.lines import Line2D
    mh = res.get("memory", {})
    h, imp, curves = mh.get("horizon"), mh.get("impulse"), mh.get("impulse_curves")
    if h is None or h.empty:
        return []
    out = []
    for r in ("daily", "hourly"):
        hr = h[h["resolution"] == r]
        if hr.empty:
            continue
        per_day = 1 if r == "daily" else 24
        fig, axes = figure(PAGE, 4.7, 2, 2)
        models = model_order(hr["model"].unique())
        for ax, kind, letter, xlabel in ((axes[0, 0], "context", "a", "Input sequence length (days)"),
                                         (axes[0, 1], "warmup", "b", "Warm-up before the test period (days)")):
            zero_at = None
            for model in models:
                f = hr[(hr["model"] == model) & (hr["kind"] == kind)].sort_values("steps")
                nat = hr[(hr["model"] == model) & (hr["kind"] == "native")]
                kw = line_kw(model)
                if f.empty:
                    if kind == "context" and not nat.empty and S.parse_model(model).strategy == "fssts":
                        L = S.parse_model(model).length / per_day
                        errorbar(ax, [L], nat["median"], nat["ci_low"], nat["ci_high"], kw["color"], marker="^",
                                 ms=6, ls="none", zorder=4)
                    continue
                x = f["steps"].to_numpy(float) / per_day
                if kind == "warmup" and (x == 0).any() and (x > 0).any():
                    zero_at = x[x > 0].min() / 4
                    x = np.where(x == 0, zero_at, x)
                errorbar(ax, x, f["median"], f["ci_low"], f["ci_high"], kw["color"], ls=kw["ls"],
                         marker=kw["marker"], mfc=kw.get("mfc", kw["color"]), mec=kw["color"], lw=1.1, zorder=3)
                if not nat.empty:
                    ax.axhline(nat["median"].iloc[0], color=kw["color"], lw=0.8, ls=":", zorder=1)
            log_axis(ax, "x")
            vals = sorted(hr.loc[hr["kind"] == kind, "steps"].unique() / per_day)
            if kind == "context":
                vals = sorted(set(vals) | {S.parse_model(m).length / per_day for m in models
                                           if S.parse_model(m).strategy == "fssts"})
            pos = [zero_at if (v == 0 and zero_at) else v for v in vals if v > 0 or zero_at]
            value_ticks(ax, pos, labels=["0" if v == 0 else f"{v:g}" for v in vals if v > 0 or zero_at])
            if zero_at is not None and len(pos) > 1:
                _break_marks(ax, zero_at, sorted(pos)[1])
            ax.margins(x=0.06)
            grid(ax)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Median NSE, held-out basins")
            panel(ax, letter)
        ax = axes[1, 0]
        cr = curves[curves["resolution"] == r] if curves is not None and not curves.empty else pd.DataFrame()
        thr = None
        if not cr.empty:
            for model in model_order(cr["model"].unique()):
                c = cr[(cr["model"] == model) & (cr["median"] > 0)]
                kw = line_kw(model)
                ax.fill_between(c["day"], c["q25"].clip(lower=1e-4), c["q75"], color=kw["color"], alpha=0.14, lw=0)
                ax.plot(c["day"], c["median"], color=kw["color"], ls=kw["ls"], lw=1.3)
            thr = ax.axhline(0.05, color="#8C8C8C", lw=0.6, zorder=1)
            sci_log(ax, "y")
            ax.set_xlabel("Days after the perturbed water year")
            ax.set_ylabel("Relative change of flow")
            panel(ax, "c")
        else:
            ax.set_visible(False)
        ax = axes[1, 1]
        ir = imp[imp["resolution"] == r] if imp is not None and not imp.empty else pd.DataFrame()
        attrs = ctx.attributes
        if not ir.empty and attrs is not None and "baseflow_index" in getattr(attrs, "columns", []):
            ir = ir.merge(attrs[["baseflow_index"]], left_on="basin", right_index=True, how="left")
            for model in model_order(ir["model"].unique()):
                f = ir[ir["model"] == model]
                kw = line_kw(model)
                ok = ~f["censored"].astype(bool)
                ax.scatter(f.loc[ok, "baseflow_index"], f.loc[ok, "memory_days"] / 365, s=12, marker=kw["marker"],
                           color=kw["color"], alpha=0.8, lw=0, zorder=3)
                ax.scatter(f.loc[~ok, "baseflow_index"], f.loc[~ok, "memory_days"] / 365, s=16, marker=kw["marker"],
                           facecolor="white", edgecolor=kw["color"], lw=0.7, zorder=3)
            ax.axhline(1, color=GREY, lw=0.7, ls="--", zorder=1)
            grid(ax)
            ax.set_xlabel("Baseflow index")
            ax.set_ylabel("Memory length (years)")
            panel(ax, "d")
        else:
            ax.set_visible(False)
        refs = [Line2D([], [], color=GREY, ls=":", lw=0.8, label="same model, continuous state (as trained)")]
        if thr is not None:
            refs.append(Line2D([], [], color="#8C8C8C", lw=0.6, label="5 % change"))
        keys = []
        if axes[1, 1].get_visible():
            keys = [Line2D([], [], color=GREY, ls="--", lw=0.7, label="one year"),
                    plain_handle("memory beyond the test period", mfc="white", mec=GREY)]
        legend_columns(fig, [[handle(model=m, label=short(m)) for m in models], refs, keys])
        cap = (f"Memory horizon of the {r} models. (a) Persistent models run like sequence models, with an input sequence of "
               "K days and a fresh state for every prediction (the FSSTS-LSTM at its own sequence length, triangle); dotted: the "
               "same model run with a continuous state. (b) Accuracy against the warm-up before the test period "
               "(0 drawn at the left of the axis break). (c) Relative change of simulated flow after one water year "
               "of changed precipitation, by days after that year (median over held-out basins, band: interquartile "
               "range). (d) Memory length per basin, the time until the change falls below 5 %; open markers: still "
               "above 5 % at the end of the test period (a lower bound). Error bars: 95 % bootstrap intervals over "
               "basins.")
        out += save(fig, ctx, f"fig05_memory_horizon_{r}", cap)
    return out


# ======================================================================================================================
# 6. Train and deploy
# ======================================================================================================================
def fig_train_deploy(ctx, res):
    s = res.get("train_deploy", {}).get("summary")
    if s is None or s.empty:
        return []
    rows = [r for r in ("daily", "hourly") if not s[s["resolution"] == r].empty]
    fig, axes = figure(PAGE if len(rows) > 1 else COLUMN, 2.35, 1, len(rows), sharey=True)
    modes = ["windowed", "continuous_warm", "continuous_cold"]
    mode_label = {"windowed": "Fresh sequence\nper prediction", "continuous_warm": "Continuous,\nwarmed up",
                  "continuous_cold": "Continuous,\ncold start"}
    lt = letters(len(rows))
    fams = []
    for ax, r in zip(axes.flat, rows):
        sub = s[s["resolution"] == r]
        models = model_order(sub["model"].unique())
        for j, model in enumerate(models):
            f = sub[sub["model"] == model].set_index("mode").reindex(modes)
            kw = line_kw(model)
            x = np.arange(len(modes)) + (j - (len(models) - 1) / 2) * 0.07
            errorbar(ax, x, f["median"], f["ci_low"], f["ci_high"], kw["color"], ls="-", lw=1.0, marker=None,
                     zorder=2)
            native = f["native"].fillna(False).astype(bool).to_numpy()
            ax.scatter(x, f["median"], marker=kw["marker"], s=26, edgecolor=kw["color"], lw=0.9, zorder=3,
                       facecolor=[kw["color"] if n else "white" for n in native])
            fams.append(S.parse_model(model).family)
        ax.set_xticks(range(len(modes)), [mode_label[m] for m in modes])
        ax.set_xlim(-0.45, len(modes) - 0.55)
        grid(ax)
        panel(ax, next(lt), RES_LABEL[r])
    axes[0, 0].set_ylabel("Median NSE, held-out basins")
    fams = [f for f in FAMILY_ORDER if f in fams]
    legend_above(fig, [handle(f, line=False) for f in fams] +
                 [plain_handle("run as trained", mfc=GREY), plain_handle("run differently", mfc="white", mec=GREY)],
                 ncol=5)
    cap = ("One trained model run three ways on the test period: with a fresh input sequence for every prediction (as "
           "a sequence model is trained), with a continuous state after a warm-up, and with a continuous state from a "
           "cold start at the first test day. Filled markers: the way the model was trained. Medians over held-out "
           "basins with 95 % bootstrap intervals.")
    return save(fig, ctx, "fig06_train_deploy_consistency", cap)


# ======================================================================================================================
# 7. Cost
# ======================================================================================================================
def fig_cost(ctx, res):
    from matplotlib.lines import Line2D
    m, c = res.get("main", {}), res.get("cost", {})
    curves, mb, sc = m.get("curves"), c.get("microbenchmark"), c.get("scaling")
    have = [x is not None and not x.empty for x in (curves, mb, sc)]
    if not any(have):
        return []
    fig, axes = figure(PAGE, 2.45, 1, 3, wspace=0.06)
    fams, extra = [], []
    ax = axes[0, 0]
    if have[0]:
        cd = curves[curves["resolution"] == "daily"]
        for model in model_order(cd["model"].unique()):
            g = cd[cd["model"] == model].groupby("epoch")[["minutes", "NSE"]].median().sort_index()
            g = g[np.isfinite(g["NSE"])]
            best = g["NSE"].cummax()                  # the model one would keep: best validation so far
            kw = line_kw(model)
            ax.step(g["minutes"].clip(lower=1e-3), best, where="post", color=kw["color"], ls=kw["ls"], lw=1.2)
            ax.plot(g["minutes"].clip(lower=1e-3), best, ls="none", marker=kw["marker"], ms=3, color=kw["color"],
                    mfc=kw.get("mfc", kw["color"]), mec=kw["color"])
            fams.append(S.parse_model(model).family)
        log_axis(ax, "x")
        grid(ax)
        ax.set_xlabel("Training time (min)")
        ax.set_ylabel("Best median validation NSE so far")
        panel(ax, "a", "Daily")
    else:
        ax.set_visible(False)
    ax = axes[0, 1]
    if have[1]:
        res_order = [x for x in ("daily", "hourly", "15min") if x in set(mb["resolution"])]
        strat = [x for x in ("parallel", "homogeneous", "fssts") if x in set(mb["strategy"])]
        ok = mb[mb["status"] == "ok"]
        top = float(np.nanmax(ok["minutes_per_epoch"])) * 3 if not ok.empty else 1.0
        oom, longer = False, []
        for k, st_name in enumerate(strat):
            st = STYLE[st_name]
            for res_name in res_order:
                g = mb[(mb["strategy"] == st_name) & (mb["resolution"] == res_name)]
                for j, (_, row) in enumerate(g.iterrows()):   # several settings: the first filled, longer ones open
                    x = res_order.index(res_name) + (k - (len(strat) - 1) / 2) * 0.24 + (j - (len(g) - 1) / 2) * 0.08
                    if row["status"] == "ok":
                        ax.plot(x, row["minutes_per_epoch"], ls="none", marker=st["marker"], color=st["color"],
                                mfc=st["color"] if j == 0 else "white", mec=st["color"], ms=5, zorder=3)
                    else:
                        ax.plot(x, top, ls="none", marker="x", color=st["color"], ms=5, mew=1.2, zorder=3)
                        oom = True
                    if j > 0 and "name" in row:
                        longer.append(str(row["name"]))
            fams.append(st_name)
        log_axis(ax, "y")
        ax.set_xticks(range(len(res_order)), [{"daily": "Daily", "hourly": "Hourly", "15min": "15 min"}[x]
                                              for x in res_order])
        ax.set_xlim(-0.6, len(res_order) - 0.4)
        ax.margins(y=0.15)
        grid(ax)
        ax.set_ylabel("Minutes per epoch")
        panel(ax, "b", "Cost of one epoch")
        if longer:
            extra += [plain_handle("benchmark: first setting", mfc=GREY),
                      plain_handle("benchmark: longer setting", mfc="white", mec=GREY)]
        if oom:
            extra.append(Line2D([], [], ls="none", marker="x", color=GREY, ms=5, mew=1.2,
                                label="out of GPU memory (drawn at the top)"))
    else:
        ax.set_visible(False)
    ax = axes[0, 2]
    if have[2]:
        for model in model_order(sc["model"].unique()):
            f = sc[sc["model"] == model].sort_values("n_basins")
            kw = line_kw(model)
            ax.plot(f["n_basins"], f["minutes_per_epoch"], color=kw["color"], ls=kw["ls"], marker=kw["marker"],
                    ms=3.5, lw=1.1, mfc=kw.get("mfc", kw["color"]), mec=kw["color"])
            fams.append(S.parse_model(model).family)
        log_axis(ax, "x")
        log_axis(ax, "y")
        value_ticks(ax, sorted(sc["n_basins"].unique()), minor=True)
        ax.margins(x=0.06)
        grid(ax)
        ax.set_xlabel("Training basins")
        ax.set_ylabel("Minutes per epoch")
        panel(ax, "c", "Daily")
    else:
        ax.set_visible(False)
    fams = [f for f in FAMILY_ORDER if f in fams]
    legend_columns(fig, [[handle(f) for f in fams][:2], [handle(f) for f in fams][2:], extra])
    n_ep = int(mb["epoch_basins"].iloc[0]) if have[1] and "epoch_basins" in mb.columns else ctx.n_train
    names = "; ".join(str(n) for n in mb["name"]) if have[1] and "name" in mb.columns else ""
    cap = ("Training cost. (a) Best median validation NSE reached so far against training time (daily models; "
           "validation on randomly drawn training basins during training, medians over seeds at each evaluated "
           f"epoch). (b) Estimated minutes per epoch for {n_ep} training basins (timed updates × updates per epoch); "
           "where a method was benchmarked with more than one setting, the first is filled and the longer ones are "
           "open, side by side" + (f" (settings: {names})" if names else "") + "; a cross marks a setting that did "
           "not fit in GPU memory. (c) Minutes per epoch against the number of training basins.")
    return save(fig, ctx, "fig07_cost", cap)


# ======================================================================================================================
# 8. Where carrying helps
# ======================================================================================================================
WHERE_ATTRS = [("memory_days", "Memory time scale (days)", True), ("baseflow_index", "Baseflow index", False),
               ("frac_snow", "Fraction of snow", False), ("aridity", "Aridity index", False)]


def fig_where(ctx, res):
    w = res.get("where", {})
    pb, corr = w.get("per_basin"), w.get("correlations")
    if pb is None or pb.empty:
        return []
    out = []
    lim = 0.5
    for r in ("daily", "hourly"):
        sub_r = pb[pb["resolution"] == r]
        comps = list(dict.fromkeys(sub_r["comparison"]))
        attrs = [a for a in WHERE_ATTRS if a[0] in sub_r.columns and sub_r[a[0]].notna().any()]
        if not comps or not attrs:
            continue
        fig, axes = figure(PAGE, 1.65 * len(comps) + 0.35, len(comps), len(attrs), sharey=True, wspace=0.02,
                           hspace=0.04)
        lt = letters(len(comps) * len(attrs))
        for i, comp in enumerate(comps):
            a_id, b_id = comp.split(" vs ")
            st = style_of(a_id)
            sub = sub_r[sub_r["comparison"] == comp]
            for j, (attr, xlabel, logx) in enumerate(attrs):
                ax = axes[i, j]
                f = sub[[attr, "dNSE"]].dropna()
                f = f[f[attr] > 0] if logx else f
                y = f["dNSE"].to_numpy(float)
                inside = np.abs(y) <= lim
                ax.scatter(f[attr][inside], y[inside], s=7, color=st["color"], alpha=0.45, lw=0, zorder=2)
                for sign, mk in ((1, "^"), (-1, "v")):
                    o = sign * y > lim
                    if o.any():
                        ax.scatter(f[attr][o], np.full(o.sum(), sign * lim), s=12, marker=mk, facecolor="white",
                                   edgecolor=st["color"], lw=0.6, zorder=2, clip_on=False)
                if len(f) >= 10:
                    q = np.unique(np.quantile(f[attr], np.linspace(0, 1, 6)))
                    b = pd.cut(f[attr], q, include_lowest=True)
                    med = f.groupby(b, observed=True).agg(x=(attr, "median"), y=("dNSE", "median"))
                    ax.plot(med["x"], med["y"], color=INK, lw=1.2, marker="o", ms=3, zorder=4)
                zero_line(ax)
                if logx:
                    log_axis(ax, "x")
                ax.set_ylim(-lim * 1.06, lim * 1.06)
                grid(ax)
                rho = ""
                if corr is not None and not corr.empty:
                    cr = corr[(corr["resolution"] == r) & (corr["comparison"] == comp) & (corr["attribute"] == attr)]
                    if not cr.empty:
                        c0 = cr.iloc[0]
                        rho = f"ρ = {c0['spearman_rho']:.2f} ({c0['rho_ci_low']:.2f} to {c0['rho_ci_high']:.2f})"
                ax.set_title(f"({next(lt)}) " + rho.replace("-", "−"), loc="left", fontsize=FS_SMALL)
                if i == len(comps) - 1:
                    ax.set_xlabel(xlabel)
            axes[i, 0].set_ylabel(f"{pair_label(a_id, b_id)}\nΔNSE per basin")
        from matplotlib.lines import Line2D
        legend_above(fig, [Line2D([], [], ls="none", marker="o", color=GREY, alpha=0.6, ms=3.5, label="basin"),
                           Line2D([], [], color=INK, marker="o", ms=3, lw=1.2, label="median in quintiles of the x axis"),
                           Line2D([], [], ls="none", marker="^", mfc="white", mec=GREY, ms=4.5,
                                  label=f"beyond ±{lim:g} (drawn at the limit)")])
        tag = TEST_LABEL[ctx.cfg["tests"].get("where_it_helps", {}).get("basins", "gauged")]
        cap = (f"Per-basin NSE difference of the {r} comparisons ({tag}) against basin attributes: memory time scale "
               "(e-folding time of the autocorrelation of daily discharge anomalies, training period), baseflow index, "
               "fraction of precipitation as snow and aridity (CAMELS). Black: median in quintiles of the attribute. "
               "Panel titles: Spearman's ρ with its 95 % bootstrap interval.")
        out += save(fig, ctx, f"fig08_where_carrying_helps_{r}", cap)
    return out


# ======================================================================================================================
# 9. Synthetic memory, 10. ordering within an epoch
# ======================================================================================================================
def fig_synthetic(ctx, res):
    from matplotlib.lines import Line2D
    s = res.get("synthetic", {}).get("summary")
    if s is None or s.empty:
        return []
    fig, axes = figure(PAGE, 2.35, 1, 2, wspace=0.06)
    models = model_order(s["model"].unique())
    for model in models:
        f = s[s["model"] == model].sort_values("tau")
        kw = line_kw(model)
        sd = f["NSE_sd"].fillna(0).to_numpy(float)
        errorbar(axes[0, 0], f["tau"], f["NSE"], f["NSE"] - sd, f["NSE"] + sd, kw["color"], ls=kw["ls"],
                 marker=kw["marker"], mfc=kw.get("mfc", kw["color"]), mec=kw["color"], lw=1.1, zorder=3)
        axes[0, 1].plot(f["tau"], f["R2_gw"], color=kw["color"], ls=kw["ls"], marker=kw["marker"],
                        mfc=kw.get("mfc", kw["color"]), mec=kw["color"], lw=1.1, zorder=3)
    taus = sorted(s["tau"].unique())
    for ax in axes[0]:
        ax.set_xscale("log")
        ax.set_xticks(taus, [f"{t:g}" for t in taus])
        ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
        ax.axvline(365, color=GREY, lw=0.7, ls="--", zorder=1)
        ax.set_xlabel("Groundwater residence time (days)")
        ax.margins(x=0.06)
        grid(ax)
    axes[0, 0].set_ylabel("Median NSE, test period")
    axes[0, 1].set_ylabel("Probe R², groundwater storage")
    panel(axes[0, 0], "a")
    panel(axes[0, 1], "b")
    legend_above(fig, [handle(model=m, label=short(m)) for m in models] +
                 [Line2D([], [], color=GREY, ls="--", lw=0.7, label="365 days (segment and sequence length)")], ncol=3)
    cap = ("Synthetic basins with a known groundwater store of residence time τ. (a) Median NSE over basins (mean ± "
           "standard deviation over seeds); (b) R² of a linear probe that reads the groundwater storage from the "
           "LSTM cell state.")
    return save(fig, ctx, "fig09_synthetic_memory", cap)


def fig_ordering(ctx, res):
    from matplotlib.ticker import MaxNLocator
    d = res.get("ordering", {}).get("per_year")
    if d is None or d.empty:
        return []
    fig, axes = figure(COLUMN, 2.4)
    ax = axes[0, 0]
    med = d.groupby(["model", "water_year"])["NSE"].median().reset_index()
    models = model_order(med["model"].unique())
    for model in models:
        f = med[med["model"] == model]
        kw = line_kw(model)
        ax.plot(f["water_year"], f["NSE"], color=kw["color"], ls=kw["ls"], marker=kw["marker"], ms=3, lw=1.1,
                mfc=kw.get("mfc", kw["color"]), mec=kw["color"])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.set_xlabel("Water year (training period)")
    ax.set_ylabel("Median NSE, training basins")
    grid(ax)
    legend_above(fig, [handle(model=m, label=short(m)) for m in models], ncol=1)
    cap = ("Fit across the training years: median NSE over training basins in each water year of the training period. "
           "Persistent training runs forward in time within an epoch, so a bias towards the last years would show "
           "as a rising line.")
    return save(fig, ctx, "fig10_ordering_within_epoch", cap)


# ======================================================================================================================
# 11.-15. Regime study
# ======================================================================================================================
def _regime_order(ctx):
    return ctx.regime_order or sorted(set(ctx.regimes.values()))


# ---- map of the contiguous United States ----------------------------------------------------------------------------
MAP_WIDTH = TEXT_WIDTH   # the map is drawn at the article's text width, so its labels print at size
RIVER, LAKE, RIVER_INK = "#9CC3DA", "#DDEBF6", "#2B6A99"
# rivers named on the map: the label goes on the river's course near the given lon/lat, where it covers fewest gauges
RIVER_LABELS = {"Mississippi": (-91.15, 33.8), "Missouri": (-105.6, 48.05), "Ohio": (-86.3, 37.95),
                "Arkansas": (-100.5, 37.9), "Red": (-98.6, 34.15), "Rio Grande": (-104.2, 29.75),
                "Colorado": (-113.4, 36.15), "Columbia": (-119.6, 45.9), "Tennessee": (-88.0, 35.6)}
# small eastern states labelled in the sea, with a leader line: lon/lat of the label
STATE_OFFSETS = {"VT": (-72.45, 45.75), "NH": (-69.75, 43.2), "MA": (-69.3, 42.2), "RI": (-70.75, 40.95), "CT": (-72.4, 40.5),
                 "NJ": (-73.15, 39.55), "DE": (-74.0, 38.45), "MD": (-74.95, 37.75)}


def albers(lon, lat, lon0=-96.0, lat0=23.0, lat1=29.5, lat2=45.5, radius=6371.0):
    """Albers equal-area conic projection (sphere) with the USGS parameters for the contiguous US; km."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    p0, p1, p2, l0 = np.radians([lat0, lat1, lat2, lon0])
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho = radius * np.sqrt(c - 2 * n * np.sin(lat)) / n
    rho0 = radius * np.sqrt(c - 2 * n * np.sin(p0)) / n
    theta = n * (lon - l0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


def _map_layers():
    import json
    path = ASSETS / "conus_map.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _projected(ring):
    x, y = albers(*np.asarray(ring).T)
    return np.c_[x, y]


def _draw_basemap(ax, layers):
    """Neighbouring countries, states, lakes and rivers (context only: never checked as data). Rivers are clipped to
    the US outline. Returns the projected courses of the rivers named in RIVER_LABELS."""
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    # collections, not one artist per line: the PDF then holds each style (and the clip outline) once
    ax.add_collection(PolyCollection([_projected(r) for r in layers["neighbours"]], facecolors="#EFEFEF",
                                     edgecolors="none", zorder=0.3, gid="nocheck"))
    ax.add_collection(PolyCollection([_projected(r) for st in layers["states"] for r in st["rings"]],
                                     facecolors="white", edgecolors="#C4C4C4", linewidths=0.35, zorder=0.5,
                                     gid="nocheck"))
    rings = [_projected(r) for r in layers["usa"]]
    codes = np.concatenate([[MPath.MOVETO] + [MPath.LINETO] * (len(r) - 1) for r in rings])
    usa = PathPatch(MPath(np.vstack(rings), codes), fc="none", ec="#8C8C8C", lw=0.6, zorder=1.0, gid="nocheck")
    ax.add_patch(usa)
    widths = {1: 0.95, 2: 0.95, 3: 0.95, 4: 0.75, 5: 0.75, 6: 0.6, 7: 0.5, 8: 0.45, 9: 0.4, 10: 0.32, 11: 0.25}
    courses, by_width = {}, {}
    for river in layers["rivers"]:                        # lake centerlines too: lakes are drawn over them
        for part in river["parts"]:
            xy = _projected(part)
            by_width.setdefault(widths.get(river["rank"], 0.25), []).append(xy)
            if river["name"] in RIVER_LABELS and river.get("cla") == "River":
                courses.setdefault(river["name"], []).append(xy)
    for lw, segs in sorted(by_width.items()):
        lc = LineCollection(segs, colors=RIVER, linewidths=lw, capstyle="round", zorder=0.8, gid="nocheck")
        ax.add_collection(lc)
        lc.set_clip_path(usa)
    ax.add_collection(PolyCollection([_projected(r) for lake in layers["lakes"] for r in lake["rings"]],
                                     facecolors=LAKE, edgecolors=RIVER, linewidths=0.3, zorder=0.9, gid="nocheck"))
    return courses


def _free_spot(path, x, y, box, obstacles, step=20.0, reach=320.0):
    """Centre near (x, y), inside the state outline `path`, whose label box (half width, half height; km) covers the
    least obstacle weight (obstacles: x, y, weight); ties go to the nearest. Returns the centre."""
    hw, hh = box
    best = None
    for dx in np.arange(-reach, reach + 1, step):
        for dy in np.arange(-reach, reach + 1, step):
            cx, cy = x + dx, y + dy
            corners = [(cx - hw * 0.6, cy - hh * 0.6), (cx + hw * 0.6, cy - hh * 0.6), (cx - hw * 0.6, cy + hh * 0.6),
                       (cx + hw * 0.6, cy + hh * 0.6), (cx, cy)]
            if not all(path.contains_point(c) for c in corners):
                continue
            inside = (np.abs(obstacles[:, 0] - cx) < hw) & (np.abs(obstacles[:, 1] - cy) < hh)
            score = (float(obstacles[inside, 2].sum()), np.hypot(dx, dy))
            if best is None or score < best[0]:
                best = (score, (cx, cy))
    return best[1] if best else (x, y)


def _label_states(ax, layers, obstacles, km_per_pt):
    """Two-letter state codes, moved inside each state to where they cover the fewest gauges; the smallest eastern
    states are labelled in the sea with a leader line."""
    import matplotlib.patheffects as pe
    from matplotlib.path import Path as MPath
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    box = (8.5 * km_per_pt + 2.5 * km_per_pt, 4.0 * km_per_pt + 2.5 * km_per_pt)   # 2 letters at 7 pt + marker radius
    placed = []
    for st in layers["states"]:
        if st["postal"] == "DC":
            continue
        x0, y0 = albers(*st["label"])
        if st["postal"] in STATE_OFFSETS:
            x, y = albers(*STATE_OFFSETS[st["postal"]])
            ax.plot([x, x0], [y, y0], color="#B0B0B0", lw=0.4, zorder=1.1, gid="nocheck")
        else:
            rings = [MPath(_projected(r)) for r in st["rings"]]
            home = [r for r in rings if r.contains_point((x0, y0))]      # the part that holds the label point
            area = lambda r: abs(np.cross(r.vertices[:-1], r.vertices[1:]).sum()) / 2
            x, y = _free_spot(home[0] if home else max(rings, key=area), float(x0), float(y0), box, obstacles)
        placed.append((x, y))
        ax.text(x, y, st["postal"], ha="center", va="center", fontsize=FS_SMALL, color=GREY, zorder=4,
                path_effects=halo)
    return np.array(placed)


def _text_points(ax, text, n=(7, 3)):
    """Grid of points (data coordinates) covering a text's box, to keep other labels off it."""
    bb = text.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    gx, gy = np.meshgrid(np.linspace(bb.x0, bb.x1, n[0]), np.linspace(bb.y0, bb.y1, n[1]))
    return np.c_[gx.ravel(), gy.ravel()]


def _label_rivers(ax, courses, obstacles, reach=450.0):
    """Name the main rivers along their course, in italics: of the vertices within `reach` km of the point given in
    RIVER_LABELS, the label goes where it covers the least obstacle weight (gauges, earlier labels), then nearest.
    Returns the points that the labels cover."""
    import matplotlib.patheffects as pe
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    margin = 2.5 * fig.dpi / 72 / abs(to_px((1, 0))[0] - to_px((0, 0))[0])     # a marker's radius, in km
    taken = np.empty((0, 3))
    for name, (lon, lat) in RIVER_LABELS.items():
        if name not in courses:
            continue
        tx, ty = albers(lon, lat)
        best = None
        for part in courses[name]:
            near = np.flatnonzero(np.hypot(part[:, 0] - tx, part[:, 1] - ty) < reach)
            for k in near:
                lo, hi = max(k - 3, 0), min(k + 3, len(part) - 1)
                if hi - lo < 2:
                    continue
                (x0, y0), (x1, y1) = to_px(part[lo]), to_px(part[hi])
                angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))
                angle = angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle
                angle = angle + 180 if angle < -60 else angle          # steep labels read upwards
                txt = ax.text(*part[k], name, rotation=angle, rotation_mode="anchor", ha="center", va="bottom",
                              fontsize=FS_SMALL, fontstyle="italic")
                bb = txt.get_window_extent(renderer).transformed(ax.transData.inverted())
                txt.remove()
                obs = np.vstack([obstacles, taken])
                inside = ((obs[:, 0] > bb.x0 - margin) & (obs[:, 0] < bb.x1 + margin) &
                          (obs[:, 1] > bb.y0 - margin) & (obs[:, 1] < bb.y1 + margin))
                score = (float(obs[inside, 2].sum()), np.hypot(part[k, 0] - tx, part[k, 1] - ty))
                if best is None or score < best[0]:
                    best = (score, part[k], angle)
        if best is None:
            continue
        txt = ax.text(*best[1], name, rotation=best[2], rotation_mode="anchor", ha="center", va="bottom",
                      fontsize=FS_SMALL, fontstyle="italic", color=RIVER_INK, zorder=4,
                      path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
        pts = _text_points(ax, txt)
        taken = np.vstack([taken, np.c_[pts, np.full(len(pts), 10.0)]])
    return taken


def _scale_bar(ax, x0, y0, km=500):
    ax.plot([x0, x0 + km], [y0, y0], color=INK, lw=1.0, solid_capstyle="butt", zorder=4, gid="nocheck")
    for x in (x0, x0 + km / 2, x0 + km):
        ax.plot([x, x], [y0, y0 + 22], color=INK, lw=0.7, zorder=4, gid="nocheck")
    for x, s in ((x0, "0"), (x0 + km / 2, f"{km // 2}"), (x0 + km, f"{km} km")):
        ax.text(x, y0 + 34, s, ha="center", va="bottom", fontsize=FS_SMALL, color=INK)


def fig_regime_map(ctx, res):
    from matplotlib.lines import Line2D
    df = ctx.regime_table
    if not ctx.regimes or df is None or not {"gauge_lat", "gauge_lon"} <= set(df.columns):
        return []
    layers = _map_layers()
    if layers:
        usa = np.vstack([_projected(r) for r in layers["usa"]])
        (x_lo, y_lo), (x_hi, y_hi) = usa.min(0) - 30, usa.max(0) + 30
        fig, axes = figure(MAP_WIDTH, MAP_WIDTH * (y_hi - y_lo) / (x_hi - x_lo) + 0.05)
    else:
        fig, axes = figure(PAGE, 3.9)
    ax = axes[0, 0]
    if layers:
        project = albers
        courses = _draw_basemap(ax, layers)
    else:                                                    # old outline only, plain longitude and latitude
        project = lambda lon, lat: (np.asarray(lon), np.asarray(lat))
        outline = ASSETS / "conus_outline.csv"
        if outline.is_file():
            o = pd.read_csv(outline, comment="#")
            ax.plot(o["lon"], o["lat"], color="#9A9A9A", lw=0.6, zorder=1, gid="nocheck")
    pool = df[df["role"] == "not drawn"]
    ax.scatter(*project(pool["gauge_lon"], pool["gauge_lat"]), s=4, color="#BDBDBD", lw=0, zorder=2)
    handles = []
    for i, regime in enumerate(_regime_order(ctx)):
        c, mk = REGIME_COLORS[i % len(REGIME_COLORS)], REGIME_MARKERS[i % len(REGIME_MARKERS)]
        n = {}
        for role, filled in (("train", True), ("ungauged", False)):
            g = df[(df["regime"] == regime) & (df["role"] == role)]
            n[role] = len(g)
            if not g.empty:
                ax.scatter(*project(g["gauge_lon"], g["gauge_lat"]), s=16, marker=mk,
                           facecolor=c if filled else "white", edgecolor=c, lw=0.8, zorder=3)
        handles.append(Line2D([], [], ls="none", marker=mk, color=c, ms=4.5,
                              label=f"{regime_label(regime)} ({n['train']} + {n['ungauged']})"))
    handles += [plain_handle("training basin", color=INK), plain_handle("held-out basin", mfc="white", mec=INK),
                plain_handle("other CAMELS basin", color="#BDBDBD", ms=3)]
    if layers:
        handles += [Line2D([], [], color=RIVER, lw=1.0, label="river"),
                    Line2D([], [], ls="none", marker="s", ms=5, mfc=LAKE, mec=RIVER, mew=0.5, label="lake")]
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_aspect("equal")
        fig.canvas.draw()
        km_per_pt = (x_hi - x_lo) / (ax.get_window_extent().width / fig.dpi * 72)
        weight = np.where(df["role"] == "not drawn", 1.0, 3.0)        # a regime marker counts more than a grey dot
        gauges = np.c_[np.c_[project(df["gauge_lon"], df["gauge_lat"])], weight]
        river_labels = _label_rivers(ax, courses, gauges)
        _label_states(ax, layers, np.vstack([gauges, river_labels]), km_per_pt)
        _scale_bar(ax, x_lo + 30, y_lo + 30)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_aspect(1 / np.cos(np.deg2rad(38)))
        ax.set_xlim(-126, -66)
        ax.set_ylim(24, 50)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    legend_above(fig, handles, ncol=4)
    cap = ("Basins of the regime study at their CAMELS gauges. Regimes are assigned in the order of the legend (first "
           "match), from training-period data only; numbers: training + held-out basins. Grey: eligible basins not "
           "drawn. " + ("State borders, lakes and rivers (the main rivers named): Natural Earth, 1:50m and 1:10m; "
                        "Albers equal-area conic projection." if layers else "Outline: Natural Earth 1:110m."))
    return save(fig, ctx, "fig11_regime_map", cap)


def fig_regime_gains(ctx, res):
    st = res.get("regimes", {}).get("stats")
    if st is None or st.empty:
        return []
    st = st[(st["metric"] == "NSE") & (st["source"] == "main")]
    out = []
    for test, name in (("gauged", "fig12_regime_gains"), ("ungauged", "figS4_regime_gains_heldout")):
        out += _regime_gains(ctx, st[st["test"] == test], test, name)
    return out


def _regime_gains(ctx, st, test, name):
    from matplotlib.patches import Patch
    rows = [r for r in ("daily", "hourly") if not st[st["resolution"] == r].empty]
    if not rows:
        return []
    order = [o for o in _regime_order(ctx) if o in set(st["regime"])]
    margin = ctx.cfg["statistics"].get("equivalence_margin")
    fig, axes = figure(PAGE, (0.19 * len(order) + 0.55) * len(rows) + 0.2, len(rows), 1, sharex=True)
    lt = letters(len(rows))
    pairs_all = []
    # With few basins per regime (held-out) a few intervals are many times wider than the medians; they would squash
    # every other mark. Cut the axis at a limit that holds every median and mark the cut intervals with arrowheads.
    meds = np.abs(st["median_diff"].to_numpy(float))
    lim = max(0.25, np.ceil(1.3 * np.nanmax(meds) * 20) / 20) if np.isfinite(meds).any() else None
    ci = np.abs(st[["ci_low", "ci_high"]].to_numpy(float))
    ci_max = float(np.nanmax(ci)) if lim and np.isfinite(ci).any() else 0.0
    clip = lim is not None and ci_max > lim
    for ax, r in zip(axes[:, 0], rows):
        sub = st[st["resolution"] == r]
        pairs = list(dict.fromkeys(zip(sub["model"], sub["against"])))
        off = np.linspace(-0.24, 0.24, len(pairs)) if len(pairs) > 1 else [0.0]
        if margin:
            ax.axvspan(-float(margin), float(margin), color="#EDEDED", zorder=0, lw=0)
        zero_line(ax, "x")
        for k, (a, b) in enumerate(pairs):
            color, marker = style_of(a)["color"], style_of(b)["marker"]
            g = sub[(sub["model"] == a) & (sub["against"] == b)].set_index("regime").reindex(order)
            y = np.arange(len(order)) + off[k]
            sig = (g["p_holm"] < 0.05).to_numpy()
            lo, hi = g["ci_low"].to_numpy(float), g["ci_high"].to_numpy(float)
            if clip:
                for yy, v, edge, mk in [(yy, v, -lim, "<") for yy, v in zip(y, lo)] + \
                                       [(yy, v, lim, ">") for yy, v in zip(y, hi)]:
                    if np.isfinite(v) and abs(v) > lim and np.sign(v) == np.sign(edge):
                        ax.plot([edge], [yy], marker=mk, ms=3.5, color=color, zorder=3, clip_on=False)
                lo, hi = np.clip(lo, -lim, lim), np.clip(hi, -lim, lim)
            ax.hlines(y, lo, hi, color=color, lw=0.9, zorder=2)
            ax.scatter(g["median_diff"], y, marker=marker, s=22, zorder=3, edgecolor=color, lw=0.8,
                       facecolor=[color if q else lighten(color) for q in sig])
            pairs_all.append((a, b))
        ns = sub.groupby("regime")["n_basins"].max().reindex(order)
        ax.set_yticks(np.arange(len(order)), [f"{regime_label(o)} ({int(n) if np.isfinite(n) else 0})"
                                              for o, n in zip(order, ns.to_numpy(float))])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        grid(ax, "x")
        panel(ax, next(lt), RES_LABEL[r])
    if clip:
        axes[-1, 0].set_xlim(-lim, lim)
    axes[-1, 0].set_xlabel("ΔNSE (median over basins, 95 % bootstrap interval)")
    from matplotlib.lines import Line2D
    labels = dict.fromkeys((pair_label(a, b), style_of(b)["marker"], style_of(a)["color"]) for a, b in pairs_all)
    handles = [Line2D([], [], ls="-", lw=0.9, marker=mk, color=c, ms=4.5, label=lab) for lab, mk, c in labels]
    half = int(np.ceil(len(handles) / 2))
    legend_columns(fig, [handles[:half], handles[half:],
                         sig_handles() + ([Patch(color="#EDEDED", label=f"±{float(margin):g} (equivalence margin)")]
                                          if margin else [])])
    cap = (f"Paired NSE difference within each regime ({TEST_LABEL[test]}; number of basins in parentheses): colour = "
           "the first model of the pair, marker = the model it is compared with. Full markers: Holm-corrected "
           "Wilcoxon p < 0.05 (over the regimes and pairs of a panel); grey band: the equivalence margin of the TOST "
           "test (results in RESULTS.md)."
           + (f" Intervals that reach beyond ±{lim:g} are cut at the axis and end in an arrowhead." if clip else ""))
    return save(fig, ctx, name, cap)


def fig_seasonal_gains(ctx, res):
    se = res.get("seasonal", {}).get("by_season")
    if se is None or se.empty:
        return []
    se = se[se["test"] == "gauged"]
    cols = [r for r in ("daily", "hourly") if not se[se["resolution"] == r].empty]
    if not cols:
        return []
    seasons = ["DJF", "MAM", "JJA", "SON"]
    pairs = {}
    for r in cols:
        sub = se[se["resolution"] == r]
        ps = list(dict.fromkeys(zip(sub["model"], sub["against"])))
        vs_fssts = [p for p in ps if S.parse_model(p[1]).strategy == "fssts"]
        pairs[r] = (vs_fssts or ps)[:2]
    nrow = max(len(p) for p in pairs.values())
    regimes = ["all"] + _regime_order(ctx) if ctx.regimes else ["all"]
    regimes = [g for g in regimes if g in set(se["regime"])]
    vals = se["median_diff"].to_numpy(float)
    vmax = float(np.nanquantile(np.abs(vals), 0.98)) if np.isfinite(vals).any() else 0.1
    vmax = max(0.05, np.ceil(vmax * 20) / 20)
    fig, axes = figure(PAGE, (0.17 * len(regimes) + 0.5) * nrow + 0.2, nrow, len(cols), sharex=True, sharey=True,
                       wspace=0.02)
    lt = letters(nrow * len(cols))
    im = None
    for i in range(nrow):
        for j, r in enumerate(cols):
            ax = axes[i, j]
            if i >= len(pairs[r]):
                ax.set_visible(False)
                continue
            a, b = pairs[r][i]
            sub = se[(se["resolution"] == r) & (se["model"] == a) & (se["against"] == b)]
            grid_ = sub.pivot_table(index="regime", columns="season", values="median_diff").reindex(
                index=regimes, columns=seasons)
            sig = sub.pivot_table(index="regime", columns="season", values="p_holm").reindex(index=regimes,
                                                                                             columns=seasons)
            im = ax.imshow(grid_.to_numpy(float), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
            for yi in range(len(regimes)):
                for xi in range(len(seasons)):
                    v, p = grid_.iat[yi, xi], sig.iat[yi, xi]
                    if np.isfinite(v):
                        txt = ("0.00" if abs(v) < 0.005 else f"{v:+.2f}".replace("-", "−")) + \
                            ("*" if np.isfinite(p) and p < 0.05 else "")
                        ax.text(xi, yi, txt, ha="center", va="center", fontsize=FS_SMALL, gid="cell",
                                color="white" if abs(v) > 0.55 * vmax else INK)
            ax.set_xticks(range(len(seasons)), seasons)
            ax.set_yticks(range(len(regimes)), [regime_label(g) for g in regimes])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0)
            panel(ax, next(lt), f"{RES_LABEL[r]}: {pair_label(a, b)}")
    extend = "both" if np.nanmax(np.abs(vals)) > vmax else "neither"
    cb = fig.colorbar(im, ax=axes, shrink=min(1.0, 2.2 / max(1.0, (0.17 * len(regimes) + 0.5) * nrow)),
                      aspect=25, pad=0.02, extend=extend)
    cb.set_label("ΔNSE within the season")
    cb.ax.tick_params(length=2)
    cb.outline.set_visible(False)
    cap = ("Paired NSE difference computed within each season (median over gauged basins) for every regime: positive "
           "(blue) means the first model of the pair is better. * Holm-corrected Wilcoxon p < 0.05 over the regimes "
           "and seasons of a panel. DJF: December–February, MAM: March–May, JJA: June–August, SON: "
           "September–November.")
    return save(fig, ctx, "fig13_seasonal_gains", cap)


def fig_accuracy_vs_cost(ctx, res):
    from matplotlib.lines import Line2D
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
    fig, axes = figure(PAGE if len(cols) > 1 else COLUMN, 2.6, 1, len(cols), wspace=0.06)
    lt = letters(len(cols))
    fams = []
    for ax, r in zip(axes[0], cols):
        sub = df[df["resolution"] == r].sort_values("minutes")
        best, frontier = -np.inf, []
        for row in sub.itertuples():
            if row.NSE > best:
                best = row.NSE
                frontier.append((row.minutes, row.NSE))
        if len(frontier) > 1:
            fx, fy = zip(*frontier)
            ax.step(list(fx) + [sub["minutes"].max()], list(fy) + [fy[-1]], where="post", color=LIGHT, lw=1.0,
                    zorder=1)
        for row in sub.itertuples():
            kw = line_kw(row.model)
            main = row.source == "main"
            face = "white" if "mfc" in kw else (kw["color"] if main else lighten(kw["color"], 0.45))
            ax.scatter(row.minutes, row.NSE, marker=kw["marker"], s=40 if main else 16, zorder=4 if main else 3,
                       edgecolor=INK if main else kw["color"], lw=0.8 if main else 0.6, facecolor=face)
            fams.append(S.parse_model(row.model).family)
        log_axis(ax, "x")
        ax.margins(x=0.06, y=0.08)
        grid(ax, "both")
        ax.set_xlabel("Training time per run (min)")
        panel(ax, next(lt), f"{RES_LABEL[r]} ({len(sub)} models)")
    axes[0, 0].set_ylabel("Median NSE, gauged basins")
    fams = [f for f in FAMILY_ORDER if f in fams]
    legend_above(fig, [handle(f, line=False) for f in fams] +
                 [plain_handle("main comparison", ms=6, mec=INK), plain_handle("other configuration", ms=4,
                                                                               mfc=lighten(GREY, 0.45), mec=GREY),
                  Line2D([], [], color=LIGHT, lw=1.0, label="cheapest model at each accuracy")], ncol=4)
    cap = ("Median test NSE over gauged basins against training time (median over seeds) of every trained model of the "
           "main comparison, the gradient-depth test and the tuning variants. Grey step line: the most accurate "
           "model obtainable for a given training time.")
    return save(fig, ctx, "fig14_accuracy_vs_cost", cap)


def tuning_label(model_id: str) -> str:
    s = S.parse_model(model_id)
    opts = [o for o in (f"{s.n_basins} basins per update" if s.strategy == "parallel" and s.n_basins else "",
                        f"{s.batch} segments per update" if s.strategy == "homogeneous" and s.batch > 1 else "",
                        f"LR ×{s.lr_x:g}" if s.lr_x > 1 else "", f"LR ÷{s.lr_d:g}" if s.lr_d > 1 else "",
                        f"≥ {s.upd}k updates" if s.upd else "") if o]
    return f"{STYLE[s.family]['short']}, " + (", ".join(opts) if opts else "as in the main comparison")


def fig_tuning(ctx, res):
    from matplotlib.lines import Line2D
    tv = res.get("tuning", {}).get("variants")
    if tv is None or tv.empty:
        return []
    cols = [r for r in ("daily", "hourly") if r in set(tv["resolution"])]
    n_max = max(len(tv[tv["resolution"] == r]) for r in cols)
    fig, axes = figure(PAGE, 0.165 * n_max + 0.75, 1, len(cols), wspace=0.08)
    lt = letters(len(cols))
    fams = []
    for ax, r in zip(axes[0], cols):
        sub = tv[tv["resolution"] == r].copy()
        sub["rank"] = sub["model"].map(lambda m: FAMILY_ORDER.index(S.parse_model(m).family))
        sub = sub.sort_values(["rank", "validation_NSE"], ascending=[True, False])
        y = np.arange(len(sub))
        for yi, row in zip(y, sub.itertuples()):
            kw = line_kw(row.model)
            ax.plot([row.validation_NSE, row.test_gauged_NSE], [yi, yi], color=LIGHT, lw=0.8, zorder=1)
            ax.scatter(row.test_gauged_NSE, yi, marker="|", s=45, color=INK, lw=1.0, zorder=2)
            ax.scatter(row.validation_NSE, yi, marker=kw["marker"], s=26, edgecolor=kw["color"], lw=0.8, zorder=3,
                       facecolor=kw["color"] if row.chosen else "white")
            fams.append(S.parse_model(row.model).family)
        for k in np.flatnonzero(np.diff(sub["rank"].to_numpy())):
            ax.axhline(k + 0.5, color="#E0E0E0", lw=0.6, zorder=0)
        ax.set_yticks(y, [tuning_label(m) for m in sub["model"]])
        ax.set_ylim(len(sub) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.08)
        grid(ax, "x")
        ax.set_xlabel("Median NSE, gauged basins")
        panel(ax, next(lt), RES_LABEL[r])
    fams = [f for f in FAMILY_ORDER if f in fams]
    legend_above(fig, [handle(f, line=False, label=f"{STYLE[f]['label']}, validation period") for f in fams] +
                 [plain_handle("chosen on validation (filled)", mfc=GREY),
                  Line2D([], [], ls="none", marker="|", color=INK, ms=7, mew=1.0, label="test period")], ncol=3)
    cap = (f"Tuning on the validation period ({period_text(ctx.cfg, 'validation')}): median NSE of every variant over "
           "the gauged basins in the validation period (markers; filled: the variant chosen for its strategy) and in "
           f"the test period ({period_text(ctx.cfg, 'test')}, vertical bars). Variants differ from the models of the "
           "main comparison only in what the label names: learning rate (LR, multiplied or divided), a minimum number of "
           "weight updates, basins per update (parallel) or consecutive segments per update (homogeneous).")
    return save(fig, ctx, "fig15_tuning", cap)


# ======================================================================================================================
# Supplement
# ======================================================================================================================
def fig_seeds(ctx, res):
    pb = res.get("main", {}).get("per_basin")
    if pb is None or pb.empty:
        return []
    sub = pb[pb["tag"] == "ungauged"]
    if sub.empty:
        return []
    cols = [c for c in sub.columns if c.startswith("NSE_seed")]
    rows = [r for r in ("daily", "hourly") if not sub[sub["resolution"] == r].empty]
    fig, axes = figure(PAGE if len(rows) > 1 else COLUMN, 2.35, 1, len(rows), sharey=True)
    lt = letters(len(rows))
    for ax, r in zip(axes.flat, rows):
        s = sub[sub["resolution"] == r]
        models = model_order(s["model"].unique())
        for i, model in enumerate(models):
            f = s[s["model"] == model]
            kw = line_kw(model)
            vals = [np.nanmedian(f[c]) for c in cols if f[c].notna().any()]
            x = i + (np.linspace(-0.16, 0.16, len(vals)) if len(vals) > 1 else np.zeros(len(vals)))
            ax.plot(x, vals, ls="none", marker=kw["marker"], color=kw["color"], ms=4, mfc=kw.get("mfc", kw["color"]),
                    mec=kw["color"], zorder=3)
            ax.plot([i - 0.28, i + 0.28], [f["NSE"].median()] * 2, color=INK, lw=1.4, zorder=2)
        ax.set_xticks(range(len(models)), [style_of(m)["short"].replace(", ", ",\n") for m in models])
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.tick_params(axis="x", length=0)
        grid(ax)
        panel(ax, next(lt), RES_LABEL[r])
    axes[0, 0].set_ylabel("Median NSE, held-out basins")
    from matplotlib.lines import Line2D
    legend_above(fig, [plain_handle("single seed"), Line2D([], [], color=INK, lw=1.4, label="seed ensemble (mean "
                                                                                             "of the seeds' flows)")])
    cap = ("Spread over random seeds: median NSE over held-out basins of every single seed (markers) and of the seed "
           "ensemble, the mean of the seeds' simulated flows (bars).")
    return save(fig, ctx, "figS1_seed_spread", cap)


def fig_regime_hydrographs(ctx, res):
    """Observed and simulated hourly flow (daily means, for legibility) in one gauged basin of each regime of
    figures.hydrograph_regimes, over the test water year with the highest observed flow."""
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    items = [v for k, v in sorted((ctx.hydrographs or {}).items()) if k.startswith("regime_") and v.get("series")]
    order = (ctx.cfg.get("figures") or {}).get("hydrograph_regimes") or []
    items.sort(key=lambda v: order.index(v["regime"]) if v["regime"] in order else 99)
    if not items:
        return []
    fig, axes = figure(PAGE, 1.55 * len(items) + 0.3, len(items), 1)
    lt = letters(len(items))
    models = model_order(items[0]["series"])
    for ax, info in zip(axes[:, 0], items):
        o = next(iter(info["series"].values()))["obs"]
        od = o.resample("D").mean()
        wy = od.groupby(od.index.year + (od.index.month >= 10)).max().idxmax()
        sel = lambda x: x[(x.index >= f"{wy - 1}-10-01") & (x.index < f"{wy}-10-01")]
        for model in models:
            if model in info["series"]:
                sd = sel(info["series"][model]["sim"].resample("D").mean())
                kw = line_kw(model)
                ax.plot(sd.index, sd.values, color=kw["color"], ls=kw["ls"], lw=0.8, zorder=3)
        if info.get("nwm") is not None:
            nd = sel(info["nwm"].resample("D").mean())
            ax.plot(nd.index, nd.values, color="0.55", ls=(0, (1, 1)), lw=0.9, zorder=2)
        ax.plot(sel(od).index, sel(od).values, color=INK, lw=1.0, zorder=4)
        loc = mdates.AutoDateLocator(minticks=5, maxticks=12)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.set_ylabel("mm d$^{-1}$")
        ax.set_ylim(bottom=0)
        ax.margins(x=0)
        grid(ax)
        panel(ax, next(lt), f"{regime_label(info['regime'])} basin {info['basin']} "
                            f"(NSE of {short(info['reference'])}: {info['nse']:.2f}), water year {wy}")
    hs = [Line2D([], [], color=INK, lw=1.0, label="Observed")] + [handle(model=m, marker=False, lw=0.8) for m in models]
    if any(i.get("nwm") is not None for i in items):
        hs.append(Line2D([], [], color="0.55", ls=(0, (1, 1)), lw=0.9, label="National Water Model v2.1"))
    legend_above(fig, hs)
    cap = ("Hourly simulations, shown as daily means, in one gauged basin of each regime: the basin whose NSE of the "
           f"reference model ({short(items[0]['reference'])}) is the median of its regime, over the test water year "
           "with the highest observed flow. Seed ensembles of the main comparison.")
    return save(fig, ctx, "fig_hydrographs_by_regime", cap)


def fig_hydrographs(ctx, res):
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    out = fig_regime_hydrographs(ctx, res)
    for r, info in (ctx.hydrographs or {}).items():
        if r.startswith("regime_"):
            continue
        series = info.get("series") or {}
        if not series:
            continue
        o = next(iter(series.values()))["obs"]
        if r == "daily":
            wy = o.groupby(o.index.year + (o.index.month >= 10)).max().idxmax()
            sel = (o.index >= f"{wy - 1}-10-01") & (o.index < f"{wy}-10-01")
        else:
            peak = o.idxmax()
            sel = (o.index >= peak - pd.Timedelta(days=5)) & (o.index <= peak + pd.Timedelta(days=5))
        fig, axes = figure(PAGE, 2.1)
        ax = axes[0, 0]
        models = model_order(series)
        for model in models:
            s = series[model]["sim"][sel]
            kw = line_kw(model)
            ax.plot(s.index, s.values, color=kw["color"], ls=kw["ls"], lw=0.9, zorder=3)
        ax.plot(o.index[sel], o[sel].values, color=INK, lw=1.1, zorder=4)
        loc = mdates.AutoDateLocator(minticks=5, maxticks=10)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.set_ylabel("Discharge (mm d$^{-1}$)" if r == "daily" else "Discharge (mm h$^{-1}$)")
        ax.set_ylim(bottom=0)
        ax.margins(x=0)
        grid(ax)
        legend_above(fig, [Line2D([], [], color=INK, lw=1.1, label="Observed")] +
                     [handle(model=m, marker=False, lw=0.9) for m in models])
        cap = (f"{RES_LABEL[r]} hydrograph of held-out basin {info['basin']}, the basin whose NSE is the median of the "
               f"reference model ({short(info['reference'])}, NSE = {info['nse']:.2f}); "
               + ("the water year with the highest observed flow." if r == "daily" else
                  "ten days around the highest observed flow."))
        out += save(fig, ctx, f"figS2_hydrograph_{r}", cap)
    return out


MISSING_ROWS = [  # (test, trained model, rule at evaluation, label, group)
    ("E1", "reference", "carry", "trained on complete forcing", "Complete test forcing"),
    ("E1", "reset", "carry", "trained with gaps, reset rule", "Complete test forcing"),
    ("E1", "carry", "carry", "trained with gaps, carry rule", "Complete test forcing"),
    ("E2", "reset", "reset", "reset model, reset rule", "Gaps, each model with its own rule"),
    ("E2", "carry", "carry", "carry model, carry rule", "Gaps, each model with its own rule"),
    ("E3", "reference", "reset", "reference model, reset rule", "Gaps, the rule alone"),
    ("E3", "reference", "carry", "reference model, carry rule", "Gaps, the rule alone"),
]


def fig_missing(ctx, res):
    from matplotlib.lines import Line2D
    m = res.get("missing", {})
    d = m.get("per_basin_common")               # every row scored on the days that all rows have
    common = d is not None and not d.empty
    if not common:
        d = m.get("per_basin")
    if d is None or d.empty:
        return []
    rows = [m for m in MISSING_ROWS if not d[(d["test"] == m[0]) & (d["model"] == m[1]) &
                                             (d["eval_mode"] == m[2])].empty]
    if not rows:
        return []
    n_groups = len(dict.fromkeys(m[4] for m in rows))
    fig, axes = figure(PAGE, 0.19 * (len(rows) + n_groups) + 0.75)
    ax = axes[0, 0]
    labels, headers, k, group = [], [], 0, None
    for test, model, mode, label, g in rows:
        if g != group:                               # a row of its own for the group's name
            if group is not None:
                ax.axhline(k - 0.5, color="#E0E0E0", lw=0.6, zorder=0)
            labels.append(g)
            headers.append(k)
            group, k = g, k + 1
        v = np.sort(d[(d["test"] == test) & (d["model"] == model) & (d["eval_mode"] == mode)]["NSE"].dropna()
                    .to_numpy(float))
        color = GREY if test == "E1" else (BLUE if mode == "carry" else VERMILION)
        yy = k + (np.linspace(-0.22, 0.22, len(v)) if len(v) > 1 else np.zeros(len(v)))
        ax.scatter(v, yy, s=9, color=color, alpha=0.7, lw=0, zorder=2)
        if len(v):
            ax.plot([np.median(v)] * 2, [k - 0.32, k + 0.32], color=INK, lw=1.4, zorder=3)
        labels.append(label)
        k += 1
    ax.set_yticks(range(len(labels)), labels)
    for i in headers:
        ax.get_yticklabels()[i].set_fontstyle("italic")
        ax.get_yticklabels()[i].set_color(GREY)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("NSE per synthetic basin, test period")
    ax.margins(x=0.05)
    grid(ax, "x")
    legend_above(fig, [plain_handle("carry rule", color=BLUE, ms=4), plain_handle("reset rule", color=VERMILION, ms=4),
                       plain_handle("no gaps at test time", color=GREY, ms=4),
                       Line2D([], [], color=INK, lw=1.4, label="median")])
    cap = ("Missing forcing (synthetic basins with forcing gaps of 1–120 days). Rows: the test forcing, the trained "
           "model and the rule at a gap: carry (time steps with missing forcing are skipped and the state is carried "
           "across them) or reset (segments with missing forcing are left out and the basin restarts from a zero "
           "state after the gap). Complete test forcing isolates the effect of gaps in training; gaps "
           "with each model's own rule show the whole pipeline; the reference model with each rule isolates the rule."
           + (" Every row is scored on the days that all rows have." if common else ""))
    return save(fig, ctx, "figS3_missing_forcing", cap)
