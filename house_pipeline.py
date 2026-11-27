"""House price pipeline: pandas (clean) -> numpy (model) -> seaborn/matplotlib (charts) -> JSON for the website."""
import base64, io, json, sys
import numpy as np, pandas as pd, seaborn as sns, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "House_pricing_-_House_pricing.csv"
REF_YEAR = 2016
PRICE_SCALE = 10                 # Existing base conversion used by this demo
DEMO_MARKET_ADJUSTMENT = 4       # Additional presentation multiplier: 0.45 Cr -> about 1.80 Cr
AREAS = ["Yelahanka", "Hebbal", "Malleshwaram", "Indiranagar", "Koramangala", "Jayanagar", "JP Nagar", "Electronic City"]

# ---------- 1. PANDAS: load, clean, organise ----------
df = pd.read_csv(SRC)
raw_rows = len(df)
df.columns = ["id", "date", "beds", "baths", "living_area", "floors", "condition", "grade", "above_area",
              "basement_area", "built_year", "reno_year", "postal", "lat", "lon", "schools", "airport_km", "price"]
report = {"raw_rows": raw_rows, "missing_basement": int(df.basement_area.isna().sum()),
          "missing_reno": int(df.reno_year.isna().sum())}
df = df.drop_duplicates().drop_duplicates(subset="id")
report["duplicates_removed"] = raw_rows - len(df)
df["date"] = pd.to_datetime(df["date"])
df["basement_area"] = df["basement_area"].fillna(0)            # NaN = no basement
df["renovated"] = df["reno_year"].notna().astype(int)
df["has_basement"] = (df["basement_area"] > 0).astype(int)
before = len(df)
df = df[(df.beds.between(1, 10)) & (df.baths > 0) & (df.price > 0)]   # e.g. a 33-bedroom typo row
report["invalid_removed"] = before - len(df)
df["price"] = (df["price"] * PRICE_SCALE * DEMO_MARKET_ADJUSTMENT).round()
df["age"] = (REF_YEAR - df["built_year"]).clip(lower=0)
df["price_per_sqft"] = df["price"] / df["living_area"]

# Latitude bands -> Bangalore areas (north = high latitude), using numpy quantiles
edges = np.quantile(df["lat"], np.linspace(0, 1, len(AREAS) + 1)[1:-1])
df["area_idx"] = (len(AREAS) - 1) - np.digitize(df["lat"], edges)
df["area"] = df["area_idx"].map(dict(enumerate(AREAS)))
report["clean_rows"] = len(df)
df.to_csv("house_pricing_cleaned.csv", index=False)

# ---------- 2. NUMPY: linear regression on log(price) ----------
def design(d):
    cols = [np.ones(len(d)), d.beds, d.baths, np.log(d.living_area), d.floors, d.condition, d.grade,
            d.basement_area / 100, d.age, d.renovated, d.schools, d.airport_km]
    cols += [(d.area_idx == i).astype(float) for i in range(1, len(AREAS))]
    return np.column_stack(cols).astype(float)

X, y = design(df), np.log(df.price.values)
idx = np.random.default_rng(42).permutation(len(df)); cut = int(.8 * len(df))
tr, te = idx[:cut], idx[cut:]
coef, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
pred = X[te] @ coef
r2 = 1 - ((y[te] - pred) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
sigma = float(np.std(y[te] - pred))
mape = float(np.mean(np.abs(np.exp(pred) - np.exp(y[te])) / np.exp(y[te])) * 100)
model = {"coef": coef.round(6).tolist(), "sigma": round(sigma, 4), "r2": round(float(r2), 3), "mape": round(mape, 1)}

# ---------- 3. SEABORN + MATPLOTLIB: charts ----------
sns.set_theme(style="whitegrid")
imgs = {}
def save(name):
    plt.tight_layout(); b = io.BytesIO(); plt.savefig(b, format="png", dpi=85); plt.close()
    imgs[name] = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

plt.figure(figsize=(6, 3.8)); sns.histplot(df.price, bins=50, log_scale=True, kde=True, color="#0F8B8D")
plt.title("Price distribution (log scale)"); plt.xlabel("Price"); save("hist")

plt.figure(figsize=(6.4, 5)); num = ["price", "living_area", "beds", "baths", "grade", "condition", "age", "floors", "basement_area"]
sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="crest", cbar=False, annot_kws={"size": 7})
plt.title("Correlation heatmap"); save("heat")

plt.figure(figsize=(6, 3.8)); sns.regplot(data=df.sample(1500, random_state=1), x="living_area", y="price",
                                         scatter_kws={"alpha": .35, "s": 10}, line_kws={"color": "#E9A23B"})
plt.title("Living area vs price"); save("reg")

plt.figure(figsize=(6.4, 3.8)); sns.boxplot(data=df, x="area", y="price", order=AREAS, showfliers=False)
plt.xticks(rotation=35, ha="right", fontsize=8); plt.title("Price spread by area"); save("box")

plt.figure(figsize=(6, 3.8)); plt.scatter(np.exp(y[te]), np.exp(pred), s=6, alpha=.35)
m = np.exp(y[te]).max(); plt.plot([0, m], [0, m], color="#E9A23B"); plt.xlim(0, 2e7); plt.ylim(0, 2e7)
plt.xlabel("Actual price"); plt.ylabel("Predicted price"); plt.title(f"Model check (R² = {r2:.2f})"); save("fit")

# ---------- 4. Export for the website ----------
a = df.groupby("area_idx").agg(n=("price", "size"), mean=("price", "mean"), median=("price", "median"), psf=("price_per_sqft", "mean"))
D = {"areas": AREAS, "model": model, "report": report, "imgs": imgs, "area_stats": a.round(0).values.tolist(),
     "rows": {k: df[c].tolist() for k, c in dict(a="area_idx", b="beds", ba="baths", s="living_area", f="floors", c="condition",
              g="grade", bs="basement_area", y="built_year", r="renovated", p="price").items()}}
tpl = open("site_template.html", encoding="utf-8").read()
open("index.html", "w", encoding="utf-8").write(tpl.replace("__DATA__", json.dumps(D, separators=(",", ":"))))
print(report, model)
