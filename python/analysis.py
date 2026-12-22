"""
The motherhood employment gap in Italy: Istat Labour Force Survey, Q4 2024.

Python replication of stata/motherhood_gap.do. The two scripts use the same sample,
variables and models, so every number in the report can be checked with either tool.
Run from the repository root:

    python python/analysis.py

Expects the Istat mIcro.STAT file in data/ (see data/README.md). Writes tables to
output/tables, figures to output/figures and headline numbers to output/results.json.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "RCFL_Microdati_2024_Quarto_trimestre.txt"
OUT, FIG, TAB = ROOT / "output", ROOT / "output" / "figures", ROOT / "output" / "tables"
for p in (FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#b9bec7", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cccccc",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})

KEEP = ["MCRFAM", "SESSO", "CLETAS", "RELPARM", "STACIM", "COND3", "PIEPAR", "QC32MCR", "QC28",
        "QC29", "HATLEV3MOD", "CITTAD", "RIP3", "REGMCR", "COEF_CCP"]
# Usual weekly hours are released in classes; we use the class mid-points.
HOURS_MID = {1: 2.5, 2: 8, 3: 15.5, 4: 25.5, 5: 35.5, 6: 45.5, 7: 55.5, 8: 65}


# --------------------------------------------------------------------------- 1. Build the sample
def build():
    d = pd.read_csv(DATA, sep="\t", usecols=KEEP, dtype=str)
    d = d.apply(lambda c: pd.to_numeric(c.str.strip(), errors="coerce"))
    d = d[d.MCRFAM.notna()].copy()               # 427 people outside private households
    d["w"] = d.COEF_CCP / 10                     # grossing-up weight (stored with one implied decimal)

    # Children of the reference person (PR) or of the PR's partner, counted by age class
    child = d.RELPARM.isin([6, 7])
    hh = d.assign(
        k02=child & (d.CLETAS == 1), k35=child & (d.CLETAS == 2),
        k614=child & d.CLETAS.between(3, 4), k15p=child & (d.CLETAS >= 5),
        grandparent=d.RELPARM.isin([4, 5]), partner_in_hh=d.RELPARM.isin([2, 3]),
    ).groupby("MCRFAM")[["k02", "k35", "k614", "k15p", "grandparent", "partner_in_hh"]].sum()
    d = d.join(hh, on="MCRFAM")

    # Sample: adults aged 25-49 who are the reference person or his/her spouse/partner
    s = d[d.CLETAS.between(7, 11) & d.RELPARM.isin([1, 2, 3])].copy()
    s["female"] = (s.SESSO == 2).astype(int)
    s["employed"] = (s.COND3 == 1).astype(int)
    s["kids_u15"] = s.k02 + s.k35 + s.k614
    s["youngest"] = np.select([s.k02 > 0, s.k35 > 0, s.k614 > 0], [1, 2, 3], 0)   # 0 = no child under 15
    s["nkids"] = s.kids_u15.clip(upper=3)                                          # 0, 1, 2, 3+
    s["older_kids"] = (s.k15p > 0).astype(int)
    s["grandparent"] = (s.grandparent > 0).astype(int)
    s["partner"] = np.where(s.RELPARM.isin([2, 3]), 1, (s.partner_in_hh > 0).astype(int))
    s["married"] = (s.STACIM == 2).astype(int)
    s["foreign"] = (s.CITTAD > 1).astype(int)
    s["educ"] = s.HATLEV3MOD.astype(int)                                           # 1 low, 2 upper secondary, 3 tertiary
    s["tertiary"] = (s.educ == 3).astype(int)
    s["south"] = (s.RIP3 == 3).astype(int)
    s["under6"] = s.youngest.isin([1, 2]).astype(int)
    s["parttime"] = np.where(s.employed == 1, (s.PIEPAR == 2).astype(float), np.nan)
    s["pt_care"] = np.where(s.parttime == 1, (s.QC29 == 3).astype(float), np.where(s.parttime == 0, 0.0, np.nan))
    s["hours"] = s.QC32MCR.map(HOURS_MID)
    return s.reset_index(drop=True)


# --------------------------------------------------------------------------- helpers
def design(s, extra=(), gp=True):
    """Regressors: child structure + controls + fixed effects (age class, education, region)."""
    X = pd.DataFrame(index=s.index)
    for k, name in [(1, "youngest_0_2"), (2, "youngest_3_5"), (3, "youngest_6_14")]:
        X[name] = (s.youngest == k).astype(float)
    X["two_kids"] = (s.nkids == 2).astype(float)
    X["three_plus_kids"] = (s.nkids == 3).astype(float)
    for c in ["older_kids", "partner", "married", "foreign"]:
        X[c] = s[c].astype(float)
    if gp:
        X["grandparent"] = s.grandparent.astype(float)
    for c in extra:
        X[c] = s[c].astype(float) if c in s else extra[c]
    for v, base, pre in [("CLETAS", 7, "age"), ("educ", 1, "educ"), ("REGMCR", 1, "reg")]:
        for lev in sorted(s[v].unique()):
            if lev != base:
                X[f"{pre}{int(lev)}"] = (s[v] == lev).astype(float)
    return sm.add_constant(X)


def wls(y, X, w, groups):
    m = sm.WLS(y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return m


def coef_table(m, names, label):
    ci = m.conf_int()
    return pd.DataFrame({"model": label, "variable": names, "coef": m.params[names].values,
                         "se": m.bse[names].values, "p": m.pvalues[names].values,
                         "ci_low": ci.loc[names, 0].values, "ci_high": ci.loc[names, 1].values})


KID_VARS = ["youngest_0_2", "youngest_3_5", "youngest_6_14", "two_kids", "three_plus_kids"]


# --------------------------------------------------------------------------- 2. Descriptives
def wmean(x, w):
    return float((x * w).sum() / w.sum())


def describe(s):
    rows = []
    for f, lab in [(1, "Women"), (0, "Men")]:
        t = s[s.female == f]
        for k, name in [(0, "No child under 15"), (3, "Youngest 6-14"), (2, "Youngest 3-5"), (1, "Youngest 0-2")]:
            u = t[t.youngest == k]
            rows.append({"group": lab, "youngest": name, "n": len(u),
                         "employment_rate": wmean(u.employed, u.w) * 100,
                         "parttime_rate": wmean(u.parttime.dropna(), u.w[u.parttime.notna()]) * 100})
    tab = pd.DataFrame(rows).round(1)
    tab.to_csv(TAB / "employment_by_youngest_child.csv", index=False)

    rows = []
    for f, lab in [(1, "Women"), (0, "Men")]:
        t = s[s.female == f]
        for k in range(4):
            u = t[t.nkids == k]
            rows.append({"group": lab, "children_under_15": ["0", "1", "2", "3+"][k], "n": len(u),
                         "employment_rate": wmean(u.employed, u.w) * 100})
    pd.DataFrame(rows).round(1).to_csv(TAB / "employment_by_number_of_children.csv", index=False)

    summ = s.groupby("female").apply(lambda t: pd.Series({
        "n": len(t), "employed": wmean(t.employed, t.w) * 100, "any_child_u15": wmean(t.kids_u15 > 0, t.w) * 100,
        "child_0_2": wmean(t.youngest == 1, t.w) * 100, "tertiary": wmean(t.tertiary, t.w) * 100,
        "partner": wmean(t.partner, t.w) * 100, "south": wmean(t.south, t.w) * 100, "foreign": wmean(t.foreign, t.w) * 100,
    }), include_groups=False).round(1)
    summ.to_csv(TAB / "sample_summary.csv")

    # Figure 1: employment rate by age of youngest child, women vs men
    order = ["No child under 15", "Youngest 6-14", "Youngest 3-5", "Youngest 0-2"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(4)
    for off, (lab, col) in zip([-0.19, 0.19], [("Women", ORANGE), ("Men", BLUE)]):
        v = tab[tab.group == lab].set_index("youngest").loc[order, "employment_rate"]
        ax.bar(x + off, v, width=0.36, color=col, label=lab)
        for xi, val in zip(x + off, v):
            ax.text(xi, val + 1.2, f"{val:.0f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, ["No child\nunder 15", "Youngest\n6–14", "Youngest\n3–5", "Youngest\n0–2"])
    ax.set_ylim(0, 118); ax.set_ylabel("Employment rate (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("Employment rate of adults aged 25–49, by age of youngest child", loc="left", fontsize=11, color=INK)
    fig.savefig(FIG / "fig1_employment_by_youngest.png"); plt.close(fig)
    return tab, summ


# --------------------------------------------------------------------------- 3. Extensive margin: employment
def employment_models(s):
    out, models = [], {}
    for f, lab in [(1, "Women"), (0, "Men")]:
        t = s[s.female == f]
        X = design(t)
        m = wls(t.employed, X, t.w, t.MCRFAM)
        models[lab] = m
        out.append(coef_table(m, KID_VARS + ["older_kids", "partner", "married", "grandparent", "foreign", "educ2", "educ3"], f"LPM employment – {lab}"))
    res = pd.concat(out)
    res.to_csv(TAB / "lpm_employment.csv", index=False)
    return models, res


def probit_ame(s):
    """Weighted probit with household-clustered SEs; average marginal effects of the child dummies (women).
    Matches: probit ... [pw=w], vce(cluster MCRFAM)  then  margins, dydx(i.youngest i.two_kids i.three_plus_kids)."""
    t = s[s.female == 1]
    X = design(t)
    y, w, g = t.employed.values, (t.w / t.w.mean()).values, t.MCRFAM.values
    m = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.Probit()), var_weights=w).fit()
    b = m.params.values
    Xv = X.values
    # Cluster-robust sandwich for the weighted probit (as Stata's [pw] + vce(cluster))
    xb = Xv @ b
    P, phi = norm.cdf(xb), norm.pdf(xb)
    score = (w * phi * (y - P) / (P * (1 - P)))[:, None] * Xv
    lam1 = phi / P; lam0 = -phi / (1 - P)
    hw = np.where(y == 1, lam1 * (lam1 + xb), lam0 * (lam0 + xb))
    H = (Xv * (w * hw)[:, None]).T @ Xv
    Hinv = np.linalg.inv(H)
    S = pd.DataFrame(score).groupby(g).sum().values
    G, N, K = S.shape[0], len(y), Xv.shape[1]
    V = Hinv @ (S.T @ S) @ Hinv * G / (G - 1)
    cols = list(X.columns)

    def ame(beta, var):
        j = cols.index(var)
        X1, X0 = Xv.copy(), Xv.copy()
        if var.startswith("youngest"):           # switch among youngest categories
            for v in ["youngest_0_2", "youngest_3_5", "youngest_6_14"]:
                X1[:, cols.index(v)] = 0; X0[:, cols.index(v)] = 0
        X1[:, j] = 1; X0[:, j] = 0            # as Stata's margins, dydx(i.var): other regressors as observed
        return np.average(norm.cdf(X1 @ beta) - norm.cdf(X0 @ beta), weights=w)

    rows = []
    for var in KID_VARS:
        est = ame(b, var)
        grad = np.array([(ame(b + e, var) - ame(b - e, var)) / 2e-6 for e in np.eye(K) * 1e-6])
        se = float(np.sqrt(grad @ V @ grad))
        rows.append({"variable": var, "ame": est, "se": se, "p": 2 * (1 - norm.cdf(abs(est / se)))})
    res = pd.DataFrame(rows)
    res.to_csv(TAB / "probit_ame_women.csv", index=False)
    return res


# --------------------------------------------------------------------------- 4. Heterogeneity (women)
def heterogeneity(s):
    t = s[s.female == 1].copy()
    t["under6_x_tertiary"] = t.under6 * t.tertiary
    t["under6_x_south"] = t.under6 * t.south
    X = design(t, extra=["under6_x_tertiary", "under6_x_south"])
    m = wls(t.employed, X, t.w, t.MCRFAM)
    res = coef_table(m, ["youngest_0_2", "youngest_3_5", "under6_x_tertiary", "under6_x_south", "educ3"], "LPM employment – women, interactions")
    res.to_csv(TAB / "lpm_heterogeneity.csv", index=False)

    # Figure 3: employment rate of women with / without a child under 6, by education and area
    rows = []
    for e, el in [(1, "Lower secondary\nor less"), (2, "Upper\nsecondary"), (3, "Tertiary")]:
        for a, al in [(0, "Centre-North"), (1, "South")]:
            u = t[(t.educ == e) & (t.south == a)]
            rows.append({"educ": el, "area": al,
                         "no_child_u6": wmean(u[u.under6 == 0].employed, u[u.under6 == 0].w) * 100,
                         "child_u6": wmean(u[u.under6 == 1].employed, u[u.under6 == 1].w) * 100,
                         "n_child_u6": int((u.under6 == 1).sum())})
    het = pd.DataFrame(rows).round(1)
    het.to_csv(TAB / "employment_by_education_area.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True)
    for ax, area in zip(axes, ["Centre-North", "South"]):
        h = het[het.area == area]
        x = np.arange(3)
        ax.bar(x - 0.19, h.no_child_u6, width=0.36, color=GREY, label="No child under 6")
        ax.bar(x + 0.19, h.child_u6, width=0.36, color=ORANGE, label="Child under 6")
        for xi, a, b in zip(x, h.no_child_u6, h.child_u6):
            ax.text(xi - 0.19, a + 1.2, f"{a:.0f}", ha="center", fontsize=8, color=MUTED)
            ax.text(xi + 0.19, b + 1.2, f"{b:.0f}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, h.educ, fontsize=8.5)
        ax.set_title(area, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="x", visible=False); ax.set_ylim(0, 105)
    axes[0].set_ylabel("Women's employment rate (%)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle("A child under 6 lowers employment most for less-educated mothers",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_heterogeneity.png"); plt.close(fig)
    return res, het


# --------------------------------------------------------------------------- 5. Intensive margin (employed women)
def intensive(s):
    t = s[(s.female == 1) & (s.employed == 1)]
    X = design(t, gp=False)
    m_pt = wls(t.parttime, X, t.w, t.MCRFAM)
    h = t[t.hours.notna()]
    Xh = design(h, gp=False)
    m_h = wls(h.hours, Xh, h.w, h.MCRFAM)
    res = pd.concat([coef_table(m_pt, KID_VARS, "LPM part-time – employed women"),
                     coef_table(m_h, KID_VARS, "OLS usual weekly hours – employed women")])
    res.to_csv(TAB / "intensive_margin.csv", index=False)
    care = t[t.parttime == 1]
    share_care = wmean(care.QC29 == 3, care.w) * 100
    invol = wmean(care.QC28 == 2, care.w) * 100
    return res, {"pt_women_share_care_reason": share_care, "pt_women_involuntary": invol,
                 "n_employed_women": len(t), "n_hours": len(h)}


def heckman_twostep(s):
    """Heckman (1979) two-step for women's hours, unweighted (as Stata's heckman, twostep).
    Exclusion restriction: a grandparent living in the household (affects participation, not hours)."""
    t = s[s.female == 1].copy()
    t = t[~((t.employed == 1) & t.hours.isna())]          # drop workers with hours not available
    Z = design(t, gp=True)
    sel = sm.Probit(t.employed, Z).fit(disp=0)
    zg = Z.values @ sel.params.values
    imr = norm.pdf(zg) / norm.cdf(zg)
    obs = t.employed.values == 1
    X = design(t[obs], gp=False)
    Xs = np.column_stack([X.values, imr[obs]])
    y = t.hours.values[obs]
    beta = np.linalg.lstsq(Xs, y, rcond=None)[0]
    e = y - Xs @ beta
    delta = imr[obs] * (imr[obs] + zg[obs])
    bl = beta[-1]
    sigma2 = e @ e / obs.sum() + bl ** 2 * delta.mean()
    rho2 = bl ** 2 / sigma2
    # Two-step variance (Heckman 1979; Greene, Econometric Analysis)
    XtX_inv = np.linalg.inv(Xs.T @ Xs)
    D = delta
    Zs = Z.values[obs]
    Q = rho2 * (Xs.T * D) @ Zs @ sel.cov_params().values @ Zs.T @ (D[:, None] * Xs)
    V = sigma2 * XtX_inv @ ((Xs.T * (1 - rho2 * D)) @ Xs + Q) @ XtX_inv
    names = list(X.columns) + ["lambda"]
    se = np.sqrt(np.diag(V))
    out = pd.DataFrame({"variable": names, "coef": beta, "se": se, "p": 2 * (1 - norm.cdf(np.abs(beta / se)))})
    out = out[out.variable.isin(KID_VARS + ["lambda"])]
    out.to_csv(TAB / "heckman_hours_women.csv", index=False)
    gp_z = sel.params["grandparent"] / sel.bse["grandparent"]
    return out, {"heckman_rho": float(np.sign(bl) * np.sqrt(rho2)), "heckman_sigma": float(np.sqrt(sigma2)),
                 "heckman_n": int(len(t)), "heckman_selected": int(obs.sum()), "grandparent_z_selection": float(gp_z)}


# --------------------------------------------------------------------------- 6. Coefficient figure
def coef_figure(emp):
    labs = {"youngest_0_2": "Youngest child 0–2", "youngest_3_5": "Youngest child 3–5",
            "youngest_6_14": "Youngest child 6–14", "two_kids": "Two children under 15 (vs one)",
            "three_plus_kids": "Three or more (vs one)"}
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(labs))[::-1]
    for off, (lab, col) in zip([0.16, -0.16], [("Women", ORANGE), ("Men", BLUE)]):
        r = emp[emp.model == f"LPM employment – {lab}"].set_index("variable").loc[list(labs)]
        ax.hlines(y + off, r.ci_low * 100, r.ci_high * 100, color=col, lw=2)
        ax.scatter(r.coef * 100, y + off, color=col, s=40, zorder=3, edgecolor="white", linewidth=1.3, label=lab)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(y, list(labs.values()))
    ax.set_xlabel("Change in probability of employment (percentage points), 95% CI")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Children lower mothers' employment and leave fathers' unchanged", loc="left", fontsize=11, color=INK)
    fig.savefig(FIG / "fig2_lpm_coefficients.png"); plt.close(fig)


def main():
    if not DATA.exists():
        raise SystemExit(f"Data not found: {DATA}. See data/README.md.")
    s = build()
    tab, summ = describe(s)
    models, emp = employment_models(s)
    ame = probit_ame(s)
    het, het_tab = heterogeneity(s)
    inten, inten_stats = intensive(s)
    heck, heck_stats = heckman_twostep(s)
    coef_figure(emp)
    results = {
        "n_total": len(s), "n_women": int((s.female == 1).sum()), "n_men": int((s.female == 0).sum()),
        "n_households": int(s.MCRFAM.nunique()),
        "r2_women": models["Women"].rsquared, "r2_men": models["Men"].rsquared,
        **inten_stats, **heck_stats,
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(json.dumps(results, indent=2, default=float))
    print(tab.to_string()); print(summ.to_string())
    print(emp.round(4).to_string()); print(ame.round(4).to_string())
    print(het.round(4).to_string()); print(het_tab.to_string())
    print(inten.round(4).to_string()); print(heck.round(4).to_string())


if __name__ == "__main__":
    main()
