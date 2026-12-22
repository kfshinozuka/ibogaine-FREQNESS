"""Figures 4, S9 and S10. One baseline row per person, no longitudinal controls."""

# Written with the assistance of ChatGPT Astra 6.3.

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy.stats import spearmanr, false_discovery_control


def check(d):
    if d.empty or d.id.isna().any() or d.id.duplicated().any():
        raise ValueError("Participant keys must be globally unique and present")
    # A participant with PTSD also belongs to the full ibogaine cohort. Store each
    # participant once and construct the full-cohort comparison as a weighted
    # contrast later.
    if set(d.group) != {"healthy", "BEST", "ibogaine_ptsd", "ibogaine_other"}:
        raise ValueError("Expected four mutually exclusive strata")
    if not d.sex.isin(["M", "F"]).all() or not np.isfinite(d[["age", "b24", "b25"]]).all().all():
        raise ValueError("Check sex, age and posterior bias")
    if not d.loc[d.group.str.startswith("ibogaine"), "sex"].eq("M").all():
        raise ValueError("Check the ibogaine cohort coding")
    if not d.primary.isin([0, 1]).all():
        raise ValueError("primary must be 0 or 1")
    # The primary flag captures eligibility within BEST only. The other groups are
    # selected from their own sex and diagnosis fields.
    if (d.primary.eq(1) & ((d.sex != "M") | (d.group != "BEST"))).any():
        raise ValueError("primary flags are reserved for eligible BEST men")


def analyze(d, out):
    check(d)
    fitted = {}
    # Use a single baseline score per participant. The individual frequencies are
    # retained for the separate sensitivity analysis.
    d = d.assign(female=(d.sex == "F").astype(float), bias=(d.b24 + d.b25) / 2)
    contrasts, ages, clinical = [], [], []
    for sample in ["primary", "full"]:
        primary = sample == "primary"
        x = d.copy()
        # The first entry defines the reference group. Each subsequent entry lists
        # the mutually exclusive input categories contributing to one reported mean.
        strata = [["healthy"], ["BEST"], ["ibogaine_ptsd"]]
        if primary:
            x = x[(x.sex == "M") & (x.group.isin(["healthy", "ibogaine_ptsd"]) | x.primary.eq(1))]
        else:
            strata.append(["ibogaine_ptsd", "ibogaine_other"])
        if x.group.nunique() != len(strata):
            raise ValueError("Empty analysis stratum")
        # Give each group its own intercept and use a common four-degree-of-freedom
        # natural cubic spline for age. Centering removes the constant spline
        # component that would duplicate the intercepts.
        formula = '0 + group + cr(age, df=4, constraints="center")'
        # Fit a fresh age basis within each sample. Sex is constant in the men-only
        # sample, so a sex coefficient would be unidentifiable there.
        X = dmatrix(formula if primary else formula + " + female", x, return_type="dataframe")
        if np.linalg.matrix_rank(X) != X.shape[1]:
            raise ValueError("Baseline design matrix is rank deficient")
        # Standardize to a common covariate distribution. Full ibogaine includes
        # both PTSD strata with observed weights. No participant is duplicated.
        masks = [x.group.isin(s) for s in strata]
        means = np.array([X.loc[m].mean().values for m in masks])
        means[:, len(strata):] = X.iloc[:, len(strata):].mean().values
        # Select all four age coefficients for a joint F test. A significant result
        # indicates an age association and does not by itself establish curvature.
        age_terms = np.eye(X.shape[1])[X.columns.str.startswith("cr(")]
        outcomes = ["bias", "b24", "b25"] if primary else ["bias"]
        for score in outcomes:
            # HC3 inflates the variance contribution of observations with high
            # leverage. It changes standard errors and inference while preserving the
            # OLS coefficient estimates.
            fit = sm.OLS(x[score], X).fit(cov_type="HC3", use_t=True)
            fitted[sample, score] = (x, X, masks, means, fit)
            age = fit.f_test(age_terms)
            ages.append(dict(sample=sample, score=score, F=float(age.fvalue),
                             df1=age.df_num, df2=age.df_denom, p=float(age.pvalue)))
            # Subtract the healthy design row from each clinical row. Negative
            # estimates mean lower adjusted posterior bias in the clinical cohort.
            test = fit.t_test(means[1:] - means[0])
            for i, group in enumerate(strata[1:]):
                lo, hi = test.conf_int()[i]
                contrasts.append(dict(sample=sample, score=score,
                                      group=group[0] if len(group) == 1 else "ibogaine_all",
                                      n=int(masks[i + 1].sum()), healthy=int(masks[0].sum()),
                                      b=test.effect[i], se=test.sd[i], low=lo, high=hi, p=test.pvalue[i]))
        # Only the BEST correlation needs intrusion scores. Retain participants with
        # missing symptoms in the earlier EEG comparisons. Spearman tests use the
        # observed baseline variables without age residualization.
        best = x[x.group == "BEST"].dropna(subset=["intrusion"])
        for predictor in ["prominence", "bias"]:
            if len(best) < 3 or not np.isfinite(best[[predictor, "intrusion"]]).all().all():
                raise ValueError("Missing BEST measures")
            rho, p = spearmanr(best[predictor], best.intrusion)
            if not np.isfinite(rho):
                raise ValueError("Undefined Spearman correlation")
            clinical.append(dict(sample=sample, predictor=predictor, n=len(best), rho=rho, p=p))
    table = pd.DataFrame(contrasts)
    # Keep three BH families separate. The primary average has two contrasts, the
    # primary frequency analysis has four across both centers, and the full average
    # has three. Intrusion results are reported separately with unadjusted p-values.
    for _, family in table.groupby(["sample", table.score.eq("bias")]):
        table.loc[family.index, "p_FDR"] = false_discovery_control(family.p)
    table.to_csv(out / "baseline.csv", index=False)
    pd.DataFrame(ages).to_csv(out / "age.csv", index=False)
    pd.DataFrame(clinical).to_csv(out / "intrusion.csv", index=False)

    return fitted, table, pd.DataFrame(clinical)
