"""Manhattan property sales, August 2012 to August 2013.

Cleans the NYC Department of Finance sales file, analyses the home market, trains
price models and writes every chart and figure used in the README and the report.

Run from anywhere:  python src/manhattan_analysis.py
"""

import json
import re
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "manhattan_sales_2012_2013.csv.gz"
CHARTS = ROOT / "visualizations"
METRICS = ROOT / "reports" / "metrics.json"

SEED = 42
# Sales below this are treated as transfers (gifts, inheritance, part shares), not market prices.
MIN_MARKET_PRICE = 100_000
# Models learn from sales before this date and are tested on sales from it onwards.
TEST_FROM = pd.Timestamp("2013-05-01")

HOME_TYPES = {
    "01": "House", "02": "House", "03": "House",
    "09": "Co-op", "10": "Co-op",
    "04": "Condo", "12": "Condo", "13": "Condo", "15": "Condo",
    "17": "Condop",
}

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, LIGHT = "#191919", "#666666", "#e6e6e6", "#c9ced6"


# --------------------------------------------------------------------------- cleaning

def load_raw(path=DATA):
    return pd.read_csv(path, parse_dates=["SALE DATE"], dtype={"APARTMENT NUMBER": str})


def parse_floor(unit):
    """Read the floor from an apartment number: '12C' -> 12, '1204' -> 12, 'M1901' -> 19."""
    if not isinstance(unit, str):
        return np.nan
    match = re.fullmatch(r"[A-Z]{0,2}(\d+)[A-Z/&-]*", unit.strip().upper())
    if not match:
        return np.nan
    digits = match.group(1)
    floor = int(digits[:-2]) if len(digits) >= 3 else int(digits)
    return float(floor) if 1 <= floor <= 100 else np.nan


def clean(raw):
    """Tidy types and turn placeholder zeros into missing values. Drops only exact duplicates."""
    df = raw.copy()
    df.columns = [c.lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    for col in df.columns:
        if col != "sale_date" and not pd.api.types.is_numeric_dtype(df[col]):
            text = df[col].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
            df[col] = text.replace("", pd.NA).astype(object).where(lambda s: s.notna(), None)
    df = df.drop_duplicates().drop(columns=["borough", "ease_ment"]).reset_index(drop=True)

    # A zero here means "not recorded", so it must not enter an average or a model.
    for col in ["sale_price", "year_built", "land_square_feet", "gross_square_feet",
                "total_units", "zip_code"]:
        df[col] = df[col].replace(0, np.nan).astype(float)
    # One building is recorded as built in the year 1000, which is another placeholder.
    df["year_built"] = df["year_built"].where(df["year_built"] >= 1700)
    # A few buildings were sold before completion, so a small negative age is floored at 0.
    df["age_at_sale"] = (df["sale_date"].dt.year - df["year_built"]).clip(lower=0)

    code = df["building_class_category"].str[:2]
    df["home_type"] = code.map(HOME_TYPES)

    # Co-ops keep the apartment number after a comma in the address.
    parts = df["address"].str.split(",", n=1, expand=True)
    unit = df["apartment_number"].where(df["apartment_number"].notna(), parts[1])
    df["floor"] = unit.map(parse_floor)
    df["penthouse"] = unit.astype("string").str.upper().str.contains("PH", na=False).astype(int)
    df["building"] = df["block"].astype(str) + " " + parts[0].str.strip()
    return df


def select_homes(df, raw_rows=None):
    """Keep homes sold one at a time at a market price. Returns the sales and a count per step."""
    steps = [("Records in the city file", raw_rows)] if raw_rows else []
    steps.append(("Exact duplicates removed", len(df)))
    df = df[df["sale_price"].notna()]
    steps.append(("Has a sale price above $0", len(df)))
    df = df[df["home_type"].notna() & df["neighborhood"].notna()]
    steps.append(("Is a home in a named neighborhood", len(df)))
    df = df[df["sale_price"] >= MIN_MARKET_PRICE]
    steps.append((f"Sold for ${MIN_MARKET_PRICE:,} or more", len(df)))
    # One deal covering several units lists the full price on every row.
    package = df.duplicated(["block", "sale_date", "sale_price"], keep=False)
    df = df[~package]
    steps.append(("Not part of a multi-unit deal", len(df)))
    return df.reset_index(drop=True), steps


# --------------------------------------------------------------------------- models

NUMERIC = ["age_at_sale", "floor", "penthouse", "gross_square_feet", "land_square_feet",
           "block", "sale_month"]
CATEGORY = ["neighborhood", "home_type"]


def features(homes):
    X = homes[["age_at_sale", "floor", "penthouse", "gross_square_feet", "land_square_feet",
               "block", "neighborhood", "home_type", "building"]].copy()
    start = homes["sale_date"].dt.year * 12 + homes["sale_date"].dt.month
    X["sale_month"] = start - (2012 * 12 + 8)
    return X


class MedianByArea:
    """Baseline: the median price for the same neighborhood and home type."""

    def fit(self, X, y):
        frame = X[CATEGORY].assign(y=np.asarray(y))
        self.cell_ = frame.groupby(CATEGORY)["y"].median()
        self.type_ = frame.groupby("home_type")["y"].median()
        return self

    def predict(self, X):
        cell = pd.Series(self.cell_.reindex(pd.MultiIndex.from_frame(X[CATEGORY])).to_numpy())
        return cell.fillna(X["home_type"].map(self.type_).reset_index(drop=True)).to_numpy()


def make_models():
    impute = SimpleImputer(strategy="median", add_indicator=True)
    one_hot = OneHotEncoder(handle_unknown="ignore", min_frequency=10)
    encode = TargetEncoder(target_type="continuous",
                           cv=KFold(5, shuffle=True, random_state=SEED))

    def forest():
        return RandomForestRegressor(300, min_samples_leaf=3, max_features=0.4,
                                     random_state=SEED, n_jobs=-1)

    return {
        "Linear regression": make_pipeline(
            ColumnTransformer([("num", make_pipeline(impute, StandardScaler()), NUMERIC),
                               ("cat", one_hot, CATEGORY)]), LinearRegression()),
        "Random forest": make_pipeline(
            ColumnTransformer([("num", impute, NUMERIC),
                               ("cat", encode, CATEGORY)]), forest()),
        "Random forest + building history": make_pipeline(
            ColumnTransformer([("num", impute, NUMERIC),
                               ("cat", encode, CATEGORY + ["building"])]), forest()),
    }


def score(actual, predicted):
    """Compare prices in dollars. Inputs are log prices."""
    a, p = np.exp(actual), np.exp(predicted)
    error = np.abs(p - a) / a
    return {
        "sales": int(len(a)),
        "median_error_pct": round(float(np.median(error) * 100), 1),
        "within_20_pct": round(float((error <= 0.20).mean() * 100), 1),
        "mean_abs_error_usd": round(float(mean_absolute_error(a, p))),
        "r2_log": round(float(r2_score(actual, predicted)), 3),
        "r2_usd": round(float(r2_score(a, p)), 3),
    }


def run_models(homes):
    X, y = features(homes), np.log(homes["sale_price"])
    is_test = homes["sale_date"] >= TEST_FROM
    X_train, X_test, y_train, y_test = X[~is_test], X[is_test], y[~is_test], y[is_test]

    baseline = MedianByArea().fit(X_train, y_train)
    results = {"Neighborhood median (baseline)": {"test": score(y_test, baseline.predict(X_test))}}
    folds = KFold(5, shuffle=True, random_state=SEED)
    fitted = {}
    for name, model in make_models().items():
        cv = score(y_train, cross_val_predict(model, X_train, y_train, cv=folds))
        fitted[name] = model.fit(X_train, y_train)
        results[name] = {"cv": cv, "test": score(y_test, model.predict(X_test))}

    # Pick on cross-validation so the test months play no part in the choice.
    best = min(fitted, key=lambda n: results[n]["cv"]["median_error_pct"])
    predicted = fitted[best].predict(X_test)
    seen = X_test["building"].isin(set(X_train["building"])).to_numpy()
    detail = {
        "building_seen_before": score(y_test[seen], predicted[seen]),
        "new_building": score(y_test[~seen], predicted[~seen]),
    }
    importance = permutation_importance(fitted[best], X_test, y_test, n_repeats=5,
                                        random_state=SEED, scoring="r2")
    drop = pd.Series(importance.importances_mean, index=X_test.columns).sort_values()
    return {"results": results, "best": best, "detail": detail, "importance": drop,
            "actual": np.exp(y_test), "predicted": np.exp(predicted),
            "train_sales": len(X_train), "test_sales": len(X_test)}


def segment_neighborhoods(homes, k=3, min_sales=30):
    """Group neighborhoods with K-means on price, home mix and building age.

    Silhouette scores are close to 0.33 for every k from 2 to 6, so the data does not
    favor one count. Three groups are used because they are the easiest to explain.
    """
    g = homes.groupby("neighborhood")
    table = pd.DataFrame({
        "sales": g.size(),
        "median_price": g["sale_price"].median(),
        "coop_share": g["home_type"].agg(lambda s: (s == "Co-op").mean()),
        "median_year_built": g["year_built"].median(),
    })
    table = table[table["sales"] >= min_sales]
    X = StandardScaler().fit_transform(
        table.assign(median_price=np.log(table["median_price"])).drop(columns="sales"))
    labels = {n: KMeans(n, n_init=20, random_state=SEED).fit_predict(X) for n in range(2, 7)}
    scores = {n: round(float(silhouette_score(X, label)), 3) for n, label in labels.items()}
    table["segment"] = labels[k]
    order = table.groupby("segment")["median_price"].median().sort_values(ascending=False).index
    table["segment"] = table["segment"].map({old: i + 1 for i, old in enumerate(order)})
    return table.sort_values(["segment", "median_price"], ascending=[True, False]), scores


def compare_local_models(homes):
    """Does one linear model per neighborhood segment beat a single linear model?"""
    is_test = homes["sale_date"] >= TEST_FROM
    segment = homes["neighborhood"].map(segment_neighborhoods(homes[~is_test])[0]["segment"])
    homes, is_test = homes[segment.notna()], is_test[segment.notna()]
    segment = segment.dropna()
    X, y = features(homes), np.log(homes["sale_price"])
    single = make_models()["Linear regression"].fit(X[~is_test], y[~is_test])
    local = pd.Series(index=y[is_test].index, dtype=float)
    for s in sorted(segment.unique()):
        train, test = (segment == s) & ~is_test, (segment == s) & is_test
        model = make_models()["Linear regression"].fit(X[train], y[train])
        local[test[test].index] = model.predict(X[test])
    return {"single_model": score(y[is_test], single.predict(X[is_test])),
            "model_per_segment": score(y[is_test], local)}


# --------------------------------------------------------------------------- charts

def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "font.size": 11, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titleweight": "bold",
        "axes.titlesize": 13, "axes.titlelocation": "left", "axes.titlepad": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    })


def money(value, _=None):
    if value >= 1e6:
        return f"${value / 1e6:.3g}M"
    return f"${value / 1e3:.0f}K" if value >= 1e3 else f"${value:.0f}"


def nice(name):
    name = str(name).title()
    for old, new in {"Cbd": "CBD", "Soho": "SoHo", "Tribeca": "TriBeCa"}.items():
        name = name.replace(old, new)
    return name


def finish(fig, name, note=None):
    fig.tight_layout()
    if note:
        fig.text(0.01, -0.02, note, color=MUTED, fontsize=9, ha="left", va="top")
    CHARTS.mkdir(exist_ok=True)
    fig.savefig(CHARTS / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.2)
    return fig


SOURCE = "Source: NYC Department of Finance rolling sales, Aug 2012 to Aug 2013."


def bar_labels(ax, bars, labels):
    for bar, label in zip(bars, labels):
        ax.annotate(label, (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)


def chart_cleaning(steps):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    names, counts = zip(*steps)
    bars = ax.barh(names, counts, height=0.6, color=[LIGHT] * (len(steps) - 1) + [BLUE])
    bar_labels(ax, bars, [f"{c:,}" for c in counts])
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelcolor=INK)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"From {counts[0]:,} city records to {counts[-1]:,} usable home sales")
    return finish(fig, "data_cleaning", SOURCE + " Each step applies on top of the one above it.")


def chart_neighborhoods(homes, min_sales=30):
    g = homes.groupby("neighborhood")["sale_price"]
    t = g.quantile([0.25, 0.5, 0.75]).unstack()[g.size() >= min_sales].sort_values(0.5)
    fig, ax = plt.subplots(figsize=(10, 10))
    y = np.arange(len(t))
    ax.hlines(y, t[0.25], t[0.75], color=LIGHT, lw=5, label="Middle half of sales")
    ax.plot(t[0.5], y, "o", color=BLUE, ms=8, mec="white", mew=1.5, label="Median price")
    ax.set_yticks(y, [nice(n) for n in t.index], color=INK)
    ax.set_ylim(-0.8, len(t) - 0.2)
    ax.set_xscale("log")
    ticks = [250e3, 500e3, 1e6, 2e6, 4e6, 8e6]
    ax.set_xticks(ticks, [money(v) for v in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.grid(axis="x")
    ax.set_xlabel("Sale price (log scale)")
    ax.legend(loc="lower right")
    top, low = t.index[-1], t.index[0]
    ax.set_title(f"The median home costs {t[0.5].iloc[-1] / t[0.5].iloc[0]:.0f} times as much in "
                 f"{nice(top)} as in {nice(low)}")
    return finish(fig, "neighborhood_prices",
                  SOURCE + f" Neighborhoods with at least {min_sales} home sales.")


def chart_home_types(homes):
    g = homes.groupby("home_type")["sale_price"].agg(["size", "median"])
    g = g.sort_values("median", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    bar_labels(axes[0], axes[0].barh(g.index, g["median"], height=0.55, color=BLUE),
               [money(v) for v in g["median"]])
    bar_labels(axes[1], axes[1].barh(g.index, g["size"], height=0.55, color=LIGHT),
               [f"{v:,}" for v in g["size"]])
    axes[0].set_title("Median sale price")
    axes[1].set_title("Number of sales")
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", labelcolor=INK)
    for ax in axes:
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.margins(x=0.18)
    return finish(fig, "home_types", SOURCE)


def chart_monthly(homes):
    month = homes["sale_date"].dt.to_period("M")
    g = homes.groupby(month)["sale_price"].agg(["size", "median"])
    g = g[g.index < pd.Period("2013-08")]  # the file stops part way through August 2013
    labels = [p.strftime("%b\n%Y") if i == 0 or p.month == 1 else p.strftime("%b")
              for i, p in enumerate(g.index)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    peak = g["size"].argmax()
    axes[0].bar(range(len(g)), g["size"], width=0.65,
                color=[BLUE if i == peak else LIGHT for i in range(len(g))])
    axes[0].annotate(f"{g['size'].iloc[peak]:,}", (peak, g["size"].iloc[peak]), xytext=(0, 4),
                     textcoords="offset points", ha="center")
    axes[0].set_title(f"Home sales per month peaked in {g.index[peak].strftime('%B %Y')}")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].margins(y=0.15)
    axes[1].plot(range(len(g)), g["median"], color=BLUE, lw=2, marker="o", ms=7, mec="white")
    axes[1].set_ylim(0, g["median"].max() * 1.2)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: money(v) if v else "$0"))
    for i in (0, peak, len(g) - 1):
        axes[1].annotate(money(g["median"].iloc[i]), (i, g["median"].iloc[i]), xytext=(0, 9),
                         textcoords="offset points", ha="center")
    axes[1].set_title("Median home price per month")
    axes[1].set_xticks(range(len(g)), labels)
    for ax in axes:
        ax.grid(axis="y")
    return finish(fig, "monthly_sales", SOURCE + " August 2013 is incomplete and left out.")


def chart_models(models):
    names = list(models["results"])
    values = [models["results"][n]["test"]["median_error_pct"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    bars = ax.barh(names, values, height=0.6,
                   color=[BLUE if n == models["best"] else LIGHT for n in names])
    bar_labels(ax, bars, [f"{v:.1f}%" for v in values])
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelcolor=INK)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Typical (median) price error on later, unseen sales. Lower is better")
    return finish(fig, "model_comparison",
                  f"Trained on {models['train_sales']:,} sales before May 2013, "
                  f"tested on {models['test_sales']:,} sales from May to August 2013.")


def chart_predictions(models):
    a, p = models["actual"], models["predicted"]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(a, p, s=12, color=BLUE, alpha=0.3, lw=0)
    limits = [1e5, 4e7]
    ax.plot(limits, limits, color=INK, lw=1.2)
    ax.annotate("perfect prediction", (1.25e7, 1.25e7), xytext=(-8, 8), textcoords="offset points",
                rotation=45, rotation_mode="anchor", ha="center", fontsize=9, color=MUTED)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(money))
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits,
           xlabel="Actual sale price", ylabel="Predicted sale price")
    ticks = [1e5, 1e6, 1e7]
    ax.set_xticks(ticks, [money(v) for v in ticks])
    ax.set_yticks(ticks, [money(v) for v in ticks])
    ax.minorticks_off()
    ax.grid()
    ax.set_title("Predicted and actual prices, May to August 2013")
    return finish(fig, "predicted_vs_actual", f"{len(a):,} home sales the model had not seen.")


FEATURE_NAMES = {
    "building": "Earlier sales in the building", "neighborhood": "Neighborhood",
    "home_type": "Home type", "age_at_sale": "Building age", "floor": "Floor",
    "penthouse": "Penthouse", "gross_square_feet": "Building area",
    "land_square_feet": "Land area", "block": "City block", "sale_month": "Month of sale",
}


def chart_importance(models):
    drop = models["importance"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    bars = ax.barh([FEATURE_NAMES[f] for f in drop.index], drop.clip(lower=0), height=0.6, color=BLUE)
    bar_labels(ax, bars, [f"{max(v, 0):.3f}" for v in drop])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("What the model relies on: loss of R² when each input is shuffled")
    return finish(fig, "feature_importance", "Measured on the May to August 2013 test sales.")


def chart_segments(table):
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for segment, color in zip(sorted(table["segment"].unique()), [BLUE, ORANGE, AQUA]):
        t = table[table["segment"] == segment]
        ax.scatter(t["coop_share"] * 100, t["median_price"], s=70, color=color, edgecolor="white",
                   lw=1.5, label=f"Segment {segment} ({len(t)} neighborhoods)")
    placed = []
    for name, row in table.sort_values("median_price", ascending=False).iterrows():
        # Skip a name that would print over one already placed. The report lists them all.
        x, y = row["coop_share"] * 100, np.log(row["median_price"])
        if any(-1 < x - px < 22 and abs(y - py) < 0.075 or 0 <= px - x < 22 and abs(y - py) < 0.075
               for px, py in placed):
            continue
        placed.append((x, y))
        ax.annotate(nice(name), (row["coop_share"] * 100, row["median_price"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_yscale("log")
    ticks = [250e3, 500e3, 1e6, 2e6, 4e6]
    ax.set_yticks(ticks, [money(v) for v in ticks])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.grid()
    ax.set(xlabel="Share of home sales that are co-ops (%)", ylabel="Median home price (log scale)")
    ax.legend(loc="lower left")
    ax.set_xlim(-4, 114)
    ax.set_xticks(range(0, 101, 20))
    ax.set_title("Neighborhood segments found by K-means")
    return finish(fig, "neighborhood_segments",
                  SOURCE + " Segments use price, co-op share and median build year. "
                  "Some names are left out where they would overlap.")


# --------------------------------------------------------------------------- run

def summarize(raw, df, homes, steps, models, local, table, silhouettes):
    month = homes.groupby(homes["sale_date"].dt.to_period("M"))["sale_price"].agg(["size", "median"])
    hood = homes.groupby("neighborhood")["sale_price"].agg(["size", "median"])
    hood = hood[hood["size"] >= 30].sort_values("median", ascending=False)
    types = homes.groupby("home_type")["sale_price"].agg(["size", "median"])
    return {
        "raw_rows": len(raw),
        "zero_price_rows": int((raw["SALE PRICE"] == 0).sum()),
        "zero_year_rows": int((raw["YEAR BUILT"] == 0).sum()),
        "duplicate_rows": len(raw) - len(df),
        "steps": dict(steps),
        "homes": len(homes),
        "homes_without_floor_area_pct": round(float(homes["gross_square_feet"].isna().mean() * 100), 1),
        "total_value_usd": int(homes["sale_price"].sum()),
        "median_price_usd": float(homes["sale_price"].median()),
        "home_types": types.to_dict("index"),
        "neighborhoods": hood.to_dict("index"),
        "months": {str(k): v for k, v in month.to_dict("index").items()},
        "models": models["results"], "best_model": models["best"],
        "train_sales": models["train_sales"], "test_sales": models["test_sales"],
        "best_model_detail": models["detail"],
        "importance": {k: round(float(v), 4) for k, v in models["importance"][::-1].items()},
        "local_models": local,
        "silhouette_by_k": silhouettes,
        "segments": {int(s): {"neighborhoods": list(t.index), "sales": int(t["sales"].sum()),
                              "median_price": float(t["median_price"].median()),
                              "median_coop_share": round(float(t["coop_share"].median()), 2),
                              "median_year_built": float(t["median_year_built"].median())}
                     for s, t in table.groupby("segment")},
    }


def main():
    set_style()
    raw = load_raw()
    df = clean(raw)
    homes, steps = select_homes(df, len(raw))
    models = run_models(homes)
    local = compare_local_models(homes)
    table, silhouettes = segment_neighborhoods(homes)

    for fig in (chart_cleaning(steps), chart_neighborhoods(homes), chart_home_types(homes),
                chart_monthly(homes), chart_models(models), chart_predictions(models),
                chart_importance(models), chart_segments(table)):
        plt.close(fig)

    summary = summarize(raw, df, homes, steps, models, local, table, silhouettes)
    METRICS.parent.mkdir(exist_ok=True)
    METRICS.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{len(raw):,} records -> {len(homes):,} home sales, "
          f"median {money(homes['sale_price'].median())}")
    for name, result in models["results"].items():
        t = result["test"]
        print(f"{name:34s} median error {t['median_error_pct']:5.1f}%   R² (log) {t['r2_log']:.3f}")
    print(f"Charts: {CHARTS}\nFigures: {METRICS}")


if __name__ == "__main__":
    main()
