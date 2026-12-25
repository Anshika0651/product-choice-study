"""Analyse the downloaded answer files.
Usage:  python analyze.py FOLDER_WITH_CSVS [codes_to_exclude ...]
Codes starting with TEST are always excluded. Needs: pip install pandas numpy scipy"""
import sys, glob, os
import numpy as np, pandas as pd
from scipy import stats

ROUNDS, CHANCE = 32, 0.25
LABELS = ["Most Popular", "20% Off", "Expert Recommended"]

files = glob.glob(os.path.join(sys.argv[1], "*.csv"))
if not files: sys.exit("No CSV files found in that folder.")
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
d["code"] = d["code"].astype(str).str.strip().str.upper()
mine = [c.upper() for c in sys.argv[2:]]
d = d[~d.code.str.startswith("TEST") & ~d.code.isin(mine)].drop_duplicates(["sid", "round"])

# --- data checks (rules fixed before seeing results) ---
keep = []
for (code, ses), g in d.groupby(["code", "session"]):
    first = sorted(g.sid.unique())[0]                 # only the first attempt counts
    if g.sid.nunique() > 1: print(f"Note: {code} session {ses} was taken more than once; first attempt kept")
    g = g[g.sid == first]
    if len(g) != ROUNDS: print(f"Excluded {code} session {ses}: {len(g)} choices, not {ROUNDS}")
    elif g.ms.median() < 1000: print(f"Excluded {code} session {ses}: clicked too fast (median under 1 s)")
    else: keep.append(g)
if not keep: sys.exit("No complete sessions yet.")
d = pd.concat(keep).rename(columns={"regret": "self_regret"}).sort_values(["code", "session", "round"])

# --- preference match (0 to 1), using the first stated preferences ---
W = ["w_price", "w_battery", "w_sound", "w_nc", "w_comfort"]
prefs = d.groupby("code")[W].first()
def utility(text, w):
    _, price, battery, sound, nc, comfort = str(text).split("|")
    s = [(4799 - float(price))/3300, (float(battery) - 12)/48, (float(sound) - 5)/4.5,
         float(nc == "Yes"), (float(comfort) - 5)/4.5]
    return float(np.dot(np.clip(s, 0, 1), w) / w.sum())
def measure(r):
    w = prefs.loc[r.code].to_numpy(float)
    u = [utility(r[f"p{i}"], w) for i in range(1, 5)]
    lab = int(r.labelled_position)
    return pd.Series({"regret": max(u) - u[int(r.chosen_position) - 1],
                      "label_on_nonbest": lab > 0 and u[lab - 1] < max(u) - 1e-9})
d = d.join(d.apply(measure, axis=1))
lab = d[d.label != "none"].copy()
lab["hit"] = lab.chose_labelled.astype(int)
N = d.code.nunique()
print(f"\nPeople: {N}   sessions: {len(keep)}   choices: {len(d)}")
if N < 3: sys.exit("Need at least 3 people for the tests.")

def report(name, x, null):
    x = np.asarray(x, float)
    half = stats.t.ppf(.975, len(x) - 1) * stats.sem(x)
    p = stats.ttest_1samp(x, null).pvalue
    print(f"{name:32s} mean {x.mean():.3f}  95% CI [{x.mean()-half:.3f}, {x.mean()+half:.3f}]  p = {p:.4f}")
    return p

print("\nQ1. Are labelled products chosen more than 1 in 4 times?")
report("All labels", lab.groupby("code").hit.mean(), CHANCE)
ps = {l: report(l, lab[lab.label == l].groupby("code").hit.mean(), CHANCE) for l in LABELS}
running = 0                                            # Holm correction for three tests
for i, (l, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
    running = max(running, min(1, p*(3 - i)))
    print(f"  corrected p for {l}: {running:.4f}")

print("\nQ2. Does a label on a weaker match raise regret? (difference from no label)")
a = d[d.label_on_nonbest.astype(bool)].groupby("code").regret.mean()
b = d[d.label == "none"].groupby("code").regret.mean()
report("Extra regret", (a - b).dropna(), 0)

print("\nQ3. Do people differ?")
chi, df = 0.0, 0
for l in LABELS:
    t = lab[lab.label == l].groupby("code").hit.agg(["sum", "count"])
    p = t["sum"].sum() / t["count"].sum()
    if 0 < p < 1:
        chi += (((t["sum"] - t["count"]*p)**2) / (t["count"]*p*(1 - p))).sum(); df += len(t) - 1
print(f"Variation beyond chance: chi-square {chi:.1f}, df {df}, p = {stats.chi2.sf(chi, df):.4f}")
half = lab.groupby(["code", lab["round"] % 2]).hit.mean().unstack().dropna()
if half.shape[1] == 2 and (half.std() > 0).all():
    print(f"Consistency between odd and even rounds: Spearman r = {stats.spearmanr(half[0], half[1]).statistic:.2f}")

print("\nSelf-reports (1 to 5), one value per session")
print(d.groupby(["code", "session"])[["satisfaction", "self_regret"]].first().mean().round(2).to_string())
d.to_csv("combined_choices.csv", index=False)
print("\nSaved combined_choices.csv")
