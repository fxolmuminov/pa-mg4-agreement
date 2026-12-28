"""Agreement and calibration analysis of PA-MG4 density readings against core and
laboratory reference densities. Input: field_data.csv, lab_data.csv. Output: results.json
and figures (300 dpi). Deterministic (fixed seed)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20261207)
B = 10000

field = pd.read_csv("field_data.csv")
lab = pd.read_csv("lab_data.csv")
R = {}

# ---------------- field: PA-MG4 (mean of 5 readings) vs core ----------------
rd = field[["r1", "r2", "r3", "r4", "r5"]].to_numpy()
field["pa"] = rd.mean(axis=1)
field["d"] = field["pa"] - field["core_density"]            # g/cm3
field["k_core"] = field["core_density"] / field["plant_density"]
field["k_pa"] = field["pa"] / field["plant_density"]
field["dk"] = field["k_pa"] - field["k_core"]
n = len(field)
d = field["d"].to_numpy()

def boot_ci(x, fn, b=B):
    idx = rng.integers(0, len(x), size=(b, len(x)))
    v = np.array([fn(x[i]) for i in idx])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

bias = d.mean(); sd = d.std(ddof=1)
loa = (bias - 1.96 * sd, bias + 1.96 * sd)
t = stats.t.ppf(0.975, n - 1)
ci_bias = (bias - t * sd / np.sqrt(n), bias + t * sd / np.sqrt(n))
# CI of limits of agreement (Bland-Altman 1999 approximate)
se_loa = sd * np.sqrt(1 / n + 1.96 ** 2 / (2 * (n - 1)))
loa_lo_ci = (loa[0] - t * se_loa, loa[0] + t * se_loa)
loa_hi_ci = (loa[1] - t * se_loa, loa[1] + t * se_loa)
tt = stats.ttest_1samp(d, 0.0)
wil = stats.wilcoxon(d)
mean_core = field["core_density"].mean()

def tost(dd, delta):
    m = dd.mean(); se = dd.std(ddof=1) / np.sqrt(len(dd))
    p1 = 1 - stats.t.cdf((m + delta) / se, len(dd) - 1)   # H0: m <= -delta
    p2 = stats.t.cdf((m - delta) / se, len(dd) - 1)       # H0: m >= +delta
    return float(max(p1, p2))

R["field"] = dict(
    n=n, mean_core=float(mean_core), mean_pa=float(field["pa"].mean()),
    bias=float(bias), bias_pct=float(100 * bias / mean_core), sd=float(sd),
    ci_bias=[float(x) for x in ci_bias], boot_ci_bias=boot_ci(d, np.mean),
    loa=[float(x) for x in loa], loa_lo_ci=[float(x) for x in loa_lo_ci], loa_hi_ci=[float(x) for x in loa_hi_ci],
    t_stat=float(tt.statistic), t_p=float(tt.pvalue), wilcoxon_p=float(wil.pvalue),
    rmse=float(np.sqrt((d ** 2).mean())), mae=float(np.abs(d).mean()),
    frac_within_0_02=float((np.abs(d) <= 0.02).mean()), frac_within_0_035=float((np.abs(d) <= 0.035).mean()),
    tost_p_delta_0_02=tost(d, 0.02), tost_p_delta_0_035=tost(d, 0.035),
    max_abs_d=float(np.abs(d).max()),
    k_core_mean=float(field["k_core"].mean()), k_pa_mean=float(field["k_pa"].mean()),
    dk_mean=float(field["dk"].mean()), dk_sd=float(field["dk"].std(ddof=1)),
    k_core_min=float(field["k_core"].min()), k_pa_min=float(field["k_pa"].min()),
)
# decision on a K threshold: share of points classified identically at K>=0.98 and K>=0.99
for thr in (0.98, 0.99):
    a = (field["k_core"] >= thr - 1e-9).to_numpy(); b = (field["k_pa"] >= thr - 1e-9).to_numpy()
    R["field"][f"class_agree_K{thr}"] = float((a == b).mean())
    R["field"][f"pass_core_K{thr}"] = int(a.sum()); R["field"][f"pass_pa_K{thr}"] = int(b.sum())

# regression PA ~ core
sl = stats.linregress(field["core_density"], field["pa"])
R["field"]["reg"] = dict(slope=float(sl.slope), intercept=float(sl.intercept), r=float(sl.rvalue),
                         slope_se=float(sl.stderr), p=float(sl.pvalue))
R["field"]["spearman_core_pa"] = [float(x) for x in stats.spearmanr(field["core_density"], field["pa"])]

# repeatability of the 5 readings within a point
sw2 = rd.var(axis=1, ddof=1)
sw = float(np.sqrt(sw2.mean()))
msb = rd.mean(axis=1).var(ddof=1) * 5
msw = sw2.mean()
icc1 = float((msb - msw) / (msb + 4 * msw))
icck = float((msb - msw) / msb)
R["repeat"] = dict(sw=sw, cv_pct=float(100 * sw / field["pa"].mean()), rc=float(2.77 * sw), icc1=icc1, icc5=icck,
                   sw_by_site={s: float(np.sqrt(rd[field["site"] == s].var(axis=1, ddof=1).mean())) for s in field["site"].unique()})

# bias vs thickness and per site
rt = stats.spearmanr(field["thickness_cm"], d)
R["thickness"] = dict(spearman=[float(x) for x in rt], slope=float(stats.linregress(field["thickness_cm"], d).slope),
                      th_min=float(field["thickness_cm"].min()), th_max=float(field["thickness_cm"].max()))
R["by_site"] = {s: dict(bias=float(g["d"].mean()), sd=float(g["d"].std(ddof=1)), n=int(len(g)),
                        mean_th=float(g["thickness_cm"].mean())) for s, g in field.groupby("site")}
kw = stats.kruskal(*[g["d"].to_numpy() for _, g in field.groupby("site")])
R["site_kruskal_p"] = float(kw.pvalue)

# ---- calibration models, leave-one-out and leave-one-site-out ----
core = field["core_density"].to_numpy(); pa = field["pa"].to_numpy(); sites = field["site"].to_numpy()
def cv(model, groups):
    err = np.empty(n)
    for g in np.unique(groups):
        te = groups == g; tr = ~te
        err[te] = model(pa[tr], core[tr], pa[te]) - core[te]
    return err
ident = lambda xtr, ytr, xte: xte
offset = lambda xtr, ytr, xte: xte + (ytr - xtr).mean()
def lin(xtr, ytr, xte):
    s = stats.linregress(xtr, ytr); return s.intercept + s.slope * xte
loo = np.arange(n)
res = {}
for name, m in (("as_read", ident), ("offset", offset), ("linear", lin)):
    e1 = cv(m, loo); e2 = cv(m, sites)
    res[name] = dict(loo_rmse=float(np.sqrt((e1 ** 2).mean())), loo_mae=float(np.abs(e1).mean()),
                     site_rmse=float(np.sqrt((e2 ** 2).mean())), site_mae=float(np.abs(e2).mean()))
R["calibration_cv"] = res
R["offset_c"] = float((core - pa).mean())


# ---- decision agreement on K after leave-one-out offset calibration ----
pa_cal = np.empty(n)
for i in range(n):
    tr = np.arange(n) != i
    pa_cal[i] = pa[i] + (core[tr] - pa[tr]).mean()
plant = field["plant_density"].to_numpy()
kc = core / plant; kp = pa / plant; kq = pa_cal / plant
R["decision"] = {}
for thr in (0.98, 0.985, 0.99):
    a = kc >= thr - 1e-9
    R["decision"][str(thr)] = dict(core_pass=int(a.sum()), raw_pass=int((kp >= thr - 1e-9).sum()), cal_pass=int((kq >= thr - 1e-9).sum()),
                                   raw_agree=float(((kp >= thr - 1e-9) == a).mean()), cal_agree=float(((kq >= thr - 1e-9) == a).mean()))
R["decision"]["dk_cal_mean"] = float((kq - kc).mean()); R["decision"]["dk_cal_sd"] = float((kq - kc).std(ddof=1))
R["decision"]["dk_cal_loa"] = [float((kq - kc).mean() - 1.96 * (kq - kc).std(ddof=1)), float((kq - kc).mean() + 1.96 * (kq - kc).std(ddof=1))]

# ---------------- lab: sector press reference ----------------
ref = lab["sector_press"].to_numpy(); p = lab["pa_mg4"].to_numpy(); g = lab["gost_12801"].to_numpy()
def summ(x, r):
    e = x - r
    return dict(bias=float(e.mean()), sd=float(e.std(ddof=1)), rmse=float(np.sqrt((e ** 2).mean())),
                mae=float(np.abs(e).mean()), loa=[float(e.mean() - 1.96 * e.std(ddof=1)), float(e.mean() + 1.96 * e.std(ddof=1))],
                max_abs=float(np.abs(e).max()))
R["lab"] = dict(n=len(lab), pa=summ(p, ref), gost=summ(g, ref))
for key, x in (("pa", p), ("gost", g)):
    s = stats.linregress(ref, x)
    R["lab"][key]["reg"] = dict(slope=float(s.slope), intercept=float(s.intercept), r=float(s.rvalue), slope_se=float(s.stderr))
    e = x - ref
    R["lab"][key]["boot_ci_bias"] = boot_ci(e, np.mean)
    R["lab"][key]["wilcoxon_p"] = float(stats.wilcoxon(e, zero_method="wilcox").pvalue) if np.any(e != 0) else 1.0
ea, eg = np.abs(p - ref), np.abs(g - ref)
R["lab"]["abs_err_wilcoxon_p"] = float(stats.wilcoxon(ea, eg, zero_method="wilcox").pvalue)
R["lab"]["mean_abs_err_pa"] = float(ea.mean()); R["lab"]["mean_abs_err_gost"] = float(eg.mean())
R["lab"]["k_pa"] = float((p / ref).mean()); R["lab"]["k_gost"] = float((g / ref).mean())
R["lab"]["k_pa_range"] = [float((p / ref).min()), float((p / ref).max())]
R["lab"]["k_gost_range"] = [float((g / ref).min()), float((g / ref).max())]
R["lab"]["pa_vs_gost_corr"] = float(np.corrcoef(p, g)[0, 1])
R["lab"]["ref_range"] = [float(ref.min()), float(ref.max())]
R["lab"]["pa_err_trend"] = float(stats.linregress(ref, p - ref).slope)

with open("results.json", "w") as fh:
    json.dump(R, fh, indent=1)

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
col = {"Ohangaron": "#1f4e79", "Parkent": "#c0504d", "Talimarjon": "#4f8f3f", "Munis": "#b8860b"}

# Fig 1: field scatter
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for s_, gdf in field.groupby("site"):
    ax.scatter(gdf["core_density"], gdf["pa"], s=22, color=col[s_], label=s_, zorder=3)
lo, hi = 2.27, 2.39
ax.plot([lo, hi], [lo, hi], color="#444", lw=0.9, label="Line of identity")
xs = np.array([lo, hi]); ax.plot(xs, sl.intercept + sl.slope * xs, color="#888", ls="--", lw=0.9, label="OLS fit")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Core density, g/cm$^3$"); ax.set_ylabel("PA-MG4 density (mean of 5), g/cm$^3$")
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig("figures/fig1_field_scatter.png", dpi=300); plt.close(fig)

# Fig 2: Bland-Altman field
fig, ax = plt.subplots(figsize=(3.4, 3.2))
m_ = (field["pa"] + field["core_density"]) / 2
for s_, gdf in field.groupby("site"):
    ax.scatter((gdf["pa"] + gdf["core_density"]) / 2, gdf["d"], s=22, color=col[s_], zorder=3)
ax.axhline(bias, color="#222", lw=1); ax.axhline(loa[0], color="#888", ls="--", lw=0.9); ax.axhline(loa[1], color="#888", ls="--", lw=0.9)
ax.axhline(0, color="#bbb", lw=0.6)
ax.text(m_.max(), bias + 0.0012, f"bias {bias:+.4f}", ha="right", fontsize=7)
ax.text(m_.max(), loa[1] + 0.0012, f"+1.96 SD {loa[1]:+.4f}", ha="right", fontsize=7)
ax.text(m_.max(), loa[0] - 0.0035, f"-1.96 SD {loa[0]:+.4f}", ha="right", fontsize=7)
ax.set_xlabel("Mean of the two methods, g/cm$^3$"); ax.set_ylabel("PA-MG4 minus core, g/cm$^3$")
fig.tight_layout(); fig.savefig("figures/fig2_field_bland_altman.png", dpi=300); plt.close(fig)

# Fig 3: lab errors against reference
fig, ax = plt.subplots(figsize=(3.4, 3.2))
ax.axhline(0, color="#999", lw=0.8)
ax.plot(ref, p - ref, "o-", color="#1f4e79", ms=4, lw=0.9, label="PA-MG4")
ax.plot(ref, g - ref, "s--", color="#c0504d", ms=4, lw=0.9, label="GOST 12801-98 specimen")
ax.set_xlabel("Sector-press reference density, g/cm$^3$"); ax.set_ylabel("Method minus reference, g/cm$^3$")
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig("figures/fig3_lab_errors.png", dpi=300); plt.close(fig)
print(json.dumps(R, indent=1))


# =====================================================================
# Revision analyses (ICAIIT review, Dec 2026): ICC confidence intervals,
# section-level sensitivity, LOSO folds, decision confusion matrices and
# Bayesian offset updating / core-number planning. Output: revision_results.json
# =====================================================================
import itertools
rd = field[["r1", "r2", "r3", "r4", "r5"]].to_numpy()
pa = rd.mean(1); core = field.core_density.to_numpy(); plant = field.plant_density.to_numpy(); site = field.site.to_numpy()
d = pa - core; n = len(d); k = 5
V = {}
# one-way random-effects ICC(1,1) and ICC(1,k) with F-based 95% CIs
msw = rd.var(1, ddof=1).mean(); msb = k * pa.var(ddof=1); F = msb / msw; df1 = n - 1; df2 = n * (k - 1)
FL = F / stats.f.ppf(0.975, df1, df2); FU = F * stats.f.ppf(0.975, df2, df1)
V["icc11"] = [(msb - msw) / (msb + (k - 1) * msw), (FL - 1) / (FL + k - 1), (FU - 1) / (FU + k - 1)]
V["icc1k"] = [1 - 1 / F, 1 - 1 / FL, 1 - 1 / FU]
# section-level sensitivity
sites = list(dict.fromkeys(site)); sb = np.array([d[site == s].mean() for s in sites]); t3 = stats.t.ppf(0.975, 3)
V["sec_mean"] = sb.mean(); V["sec_ci"] = [sb.mean() - t3 * sb.std(ddof=1) / 2, sb.mean() + t3 * sb.std(ddof=1) / 2]
V["sec_t_p"] = stats.ttest_1samp(sb, 0).pvalue; se = sb.std(ddof=1) / 2
V["sec_tost_p_0.02"] = max(1 - stats.t.cdf((sb.mean() + 0.02) / se, 3), stats.t.cdf((sb.mean() - 0.02) / se, 3))
rng2 = np.random.default_rng(20261207)
bs = [np.concatenate([d[site == sites[i]] for i in rng2.integers(0, 4, 4)]).mean() for _ in range(10000)]
V["cluster_boot_ci"] = list(np.percentile(bs, [2.5, 97.5]))
msw_s = np.mean([d[site == s].var(ddof=1) for s in sites]); msb_s = 6 * sb.var(ddof=1)
V["sigma_within"] = np.sqrt(msw_s); V["icc_section"] = max(0, (msb_s - msw_s) / (msb_s + 5 * msw_s)); V["deff"] = 1 + 5 * V["icc_section"]
# LOSO folds and LOO errors
eo = np.empty(n); el = np.empty(n); folds = []
for s in sites:
    te = site == s; tr = ~te
    c = (core[tr] - pa[tr]).mean(); L = stats.linregress(pa[tr], core[tr])
    eo[te] = pa[te] + c - core[te]; el[te] = L.intercept + L.slope * pa[te] - core[te]
    folds.append(dict(site=s, c=c, a=L.intercept, b=L.slope, rmse_off=np.sqrt((eo[te] ** 2).mean()), rmse_lin=np.sqrt((el[te] ** 2).mean())))
V["loso_folds"] = folds
eloo = np.array([pa[i] + (core[np.arange(n) != i] - pa[np.arange(n) != i]).mean() - core[i] for i in range(n)])
V["within_0.02"] = dict(raw=int((abs(d) <= 0.02).sum()), loo=int((abs(eloo) <= 0.02).sum()), loso=int((abs(eo) <= 0.02).sum()))
# confusion matrices of K decisions
kc = core / plant; conf = {}
for thr in (0.98, 0.985, 0.99):
    A = kc >= thr - 1e-9
    for nm, kv in (("raw", pa / plant), ("loo", (core + eloo) / plant), ("loso", (core + eo) / plant)):
        Bq = kv >= thr - 1e-9
        conf[f"{thr}_{nm}"] = dict(TP=int((A & Bq).sum()), FR=int((A & ~Bq).sum()), FA=int((~A & Bq).sum()), TN=int((~A & ~Bq).sum()))
V["confusion"] = conf
# Bayesian offset updating with m local cores (prior from other sections; tau >= 0.002, authors' choice)
plan = {}
for m in range(6):
    rl, rp, rb = [], [], []
    for s in sites:
        te = np.where(site == s)[0]; tr = site != s
        c0 = (core[tr] - pa[tr]).mean()
        so = np.array([(core[site == u] - pa[site == u]).mean() for u in sites if u != s])
        sw2 = np.mean([(core[site == u] - pa[site == u]).var(ddof=1) for u in sites if u != s])
        tau2 = max(so.var(ddof=1) - sw2 / 6, 0.002 ** 2)
        for comb in itertools.combinations(te, m):
            e = core[list(comb)] - pa[list(comb)]
            cb = (c0 / tau2 + e.sum() / sw2) / (1 / tau2 + m / sw2)
            for j in te:
                if j in comb: continue
                rp.append(pa[j] + c0 - core[j]); rb.append(pa[j] + cb - core[j])
                if m: rl.append(pa[j] + e.mean() - core[j])
    rm = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else None
    plan[m] = dict(pooled=rm(rp), local=rm(rl), bayes=rm(rb))
V["cores_planning"] = plan
V["cores_for_se"] = {str(tg): int(np.ceil((V["sigma_within"] / tg) ** 2)) for tg in (0.003, 0.004, 0.005)}
with open("revision_results.json", "w") as fh:
    json.dump(V, fh, indent=1, default=float)

# =====================================================================
# Round-2 review analyses (ICAIIT, Dec 2026): exact limits of agreement,
# corrected core-number planning from Equation (5) (prior variance includes
# the uncertainty of the pooled offset), and held-out validation of the
# acceptance guard band. Output: revision2_results.json
# =====================================================================
W = {}
W["loa_exact"] = [float(bias - 1.96 * sd), float(bias + 1.96 * sd)]
W["bias_exact"] = float(bias); W["sd_exact"] = float(sd)
e_all = core - pa                                   # offset residuals e_j
sd2 = V["sigma_within"] ** 2                        # within-section variance of d
# (a) local cores only (flat prior): SE = sigma_d / sqrt(m)
W["m_local_only"] = {str(tg): int(np.ceil(sd2 / tg ** 2)) for tg in (0.003, 0.004, 0.005)}
# (b) Equation (5) with prior from the other sections; prior variance v0 = tau^2 + Var(c0)
fold = {}
for s in sites:
    tr = site != s
    so = np.array([(core[site == u] - pa[site == u]).mean() for u in sites if u != s])
    sw2 = np.mean([(core[site == u] - pa[site == u]).var(ddof=1) for u in sites if u != s])
    tau2 = max(so.var(ddof=1) - sw2 / 6, 0.002 ** 2)
    v0 = tau2 + sw2 / tr.sum()
    need = {str(tg): int(max(0, np.ceil(sw2 * (1 / tg ** 2 - 1 / v0)))) for tg in (0.002, 0.003, 0.004, 0.005)}
    fold[s] = dict(tau=float(np.sqrt(tau2)), se_c0=float(np.sqrt(sw2 / tr.sum())), prior_sd=float(np.sqrt(v0)), m_needed=need)
W["bayes_planning"] = fold
# (c) re-run the held-out validation of (5) with the corrected prior variance
plan2 = {}
for m in range(6):
    rb = []
    for s in sites:
        te = np.where(site == s)[0]; tr = site != s
        c0 = (core[tr] - pa[tr]).mean()
        so = np.array([(core[site == u] - pa[site == u]).mean() for u in sites if u != s])
        sw2 = np.mean([(core[site == u] - pa[site == u]).var(ddof=1) for u in sites if u != s])
        v0 = max(so.var(ddof=1) - sw2 / 6, 0.002 ** 2) + sw2 / tr.sum()
        for comb in itertools.combinations(te, m):
            e = core[list(comb)] - pa[list(comb)]
            cb = (c0 / v0 + e.sum() / sw2) / (1 / v0 + m / sw2)
            for j in te:
                if j not in comb: rb.append(pa[j] + cb - core[j])
    plan2[m] = float(np.sqrt(np.mean(np.square(rb))))
W["bayes_rmse_corrected"] = plan2
# (d) guard band: accept by gauge only if K_cal >= K_thr + g, otherwise core the point.
# g = 1.96 * SD of calibrated K differences, estimated on training data only.
kc = core / plant
def kcal_loo(idx_tr, idx_te):
    c = (core[idx_tr] - pa[idx_tr]).mean()
    return (pa[idx_te] + c) / plant[idx_te]
gb = {}
for scheme in ("loo", "loso"):
    groups = [np.array([i]) for i in range(n)] if scheme == "loo" else [np.where(site == s)[0] for s in sites]
    for thr in (0.985, 0.99):
        acc = []; fa = 0; cored = 0; gs = []
        for te in groups:
            tr = np.setdiff1d(np.arange(n), te)
            # inner LOO on training points to estimate the spread of calibrated K
            inner = np.array([kcal_loo(np.setdiff1d(tr, [j]), np.array([j]))[0] - kc[j] for j in tr])
            g = 1.96 * inner.std(ddof=1); gs.append(g)
            kt = kcal_loo(tr, te)
            for j, kv in zip(te, kt):
                if kv >= thr + g:
                    acc.append(j)
                    if kc[j] < thr - 1e-9: fa += 1
                else:
                    cored += 1
        rej = int((kc < thr - 1e-9).sum()); okc = int((kc >= thr - 1e-9).sum())
        gb[f"{scheme}_{thr}"] = dict(g_mean=float(np.mean(gs)), accepted=len(acc), false_accept=fa,
                                     core_rejected=rej, fa_rate=fa / rej if rej else None,
                                     cored=cored, coring_share=cored / n,
                                     compliant_accepted=int(sum(kc[j] >= thr - 1e-9 for j in acc)), core_accepted=okc)
W["guard_band"] = gb
# (e) explicit false-acceptance rates of Table 4 (FA / core-rejected points)
W["fa_rates"] = {k: (v["FA"] / (v["FA"] + v["TN"]) if (v["FA"] + v["TN"]) else None) for k, v in V["confusion"].items()}
with open("revision2_results.json", "w") as fh:
    json.dump(W, fh, indent=1, default=float)
