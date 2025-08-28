# %%
import pymc as pm
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

ariel_mcs="/Users/wasi/Desktop/HAM/Mission_Candidate_Sample/target_lists/Ariel_MCS_TPCs_2024-07-09.csv"

mcs = pd.read_csv(ariel_mcs)

# Apply Hot Jupiter criteria directly on mcs
hot_jupiters_mask = (
    (mcs['Planet Period [days]'].fillna(0) < 10) &
    (mcs['Planet Mass [Mjup]'].fillna(0) > 0.36) &
    (mcs['Planet Temperature [K]'].fillna(0) > 1500)
)

# Subset the data
mcs_hot = mcs[hot_jupiters_mask].copy()

required_columns = [
    'Star Metallicity', 
    'Planet Mass [Mjup]', 
    'Planet Radius [Re]', 
    'Planet Period [days]', 
    'Planet Temperature [K]'
]

mcs_hot_clean = mcs_hot.dropna(subset=required_columns)

# Now compute log-transformed variables
log_m = np.log1p(mcs_hot_clean['Star Metallicity'].values)
log_m_p = np.log1p(mcs_hot_clean['Planet Mass [Mjup]'].values)
log_rad_p = np.log1p(mcs_hot_clean['Planet Radius [Re]'].values)
log_per = np.log1p(mcs_hot_clean['Planet Period [days]'].values)
log_T_p = np.log1p(mcs_hot_clean['Planet Temperature [K]'].values)

# Check shapes
print(f"log_m shape: {log_m.shape}")
print(f"log_m_p shape: {log_m_p.shape}")
print(f"log_rad_p shape: {log_rad_p.shape}")
print(f"log_per shape: {log_per.shape}")
print(f"log_T_p shape: {log_T_p.shape}")

# Final check: all shapes must be equal
assert log_m.shape == log_m_p.shape == log_rad_p.shape == log_per.shape == log_T_p.shape, "Shape mismatch!"

# %%
print(mcs.loc[0:5, ["TIC","Preferred Method","Planet Name","Planet Temperature [K]"]])


# %


import numpy as np
import pandas as pd

np.random.seed(42)

# Provided temperature data stats
n = 876
hot_temp = np.random.normal(loc=2045.96, scale=563.82, size=n)
hot_temp = np.clip(hot_temp, 1501.65, 5321.54)  # enforce realistic bounds

# Group assignment (e.g. 5 groups)
n_groups = 5
group_ids = np.random.choice(n_groups, size=n)
group_labels = [f"group_{i}" for i in group_ids]

# Global model
true_global_slope = -0.0003
true_global_intercept = -0.9
slope_sd = 0.0001
intercept_sd = 0.1

# Generate group-level true params
group_slopes = np.random.normal(true_global_slope, slope_sd, size=n_groups)
group_intercepts = np.random.normal(true_global_intercept, intercept_sd, size=n_groups)

# Simulate metallicity with group-specific lines + noise
metallicity = np.zeros(n)
metallicity_err = np.abs(np.random.normal(0.15, 0.05, size=n))

for i in range(n):
    g = group_ids[i]
    noise = np.random.normal(0, metallicity_err[i])
    metallicity[i] = group_slopes[g] * hot_temp[i] + group_intercepts[g] + noise

# Combine into dataframe
df = pd.DataFrame({
    "Temperature": hot_temp,
    "Metallicity": metallicity,
    "Error": metallicity_err,
    "group": group_labels
})

import pymc as pm
import numpy as np

group_idx, group_labels = pd.factorize(df['group'])
x = df['Temperature'].values
x_centered = x - x.mean()
y = df['Metallicity'].values
yerr = np.where(df['Error'].values <= 0, 0.1, df['Error'].values)

coords = {
    "obs": np.arange(len(df)),
    "group": np.unique(group_idx)
}

with pm.Model(coords=coords) as metal_model:
    # Hyperpriors
    mu_m = pm.Normal("mu_m", mu=-0.0003, sigma=5e-5)
    sigma_m = pm.HalfNormal("sigma_m", sigma=5e-5)

    mu_b = pm.Normal("mu_b", mu=-0.9, sigma=0.2)
    sigma_b = pm.HalfNormal("sigma_b", sigma=0.2)

    # Group-level slope and intercept
    slope = pm.Normal("slope", mu=mu_m, sigma=sigma_m, dims="group")
    intercept = pm.Normal("intercept", mu=mu_b, sigma=sigma_b, dims="group")

    # Linear model
    mu_y = slope[group_idx] * x_centered + intercept[group_idx]

    # Likelihood
    y_obs = pm.StudentT("y_obs", mu=mu_y, sigma=yerr, nu=3, observed=y, dims="obs")

    # Sample
    idata = pm.sample(3000, tune=1000, target_accept=0.95, return_inferencedata=True)


import matplotlib.pyplot as plt
import arviz as az
from scipy.stats import linregress

# --- Step 1: Posterior mean of global slope/intercept ---
mu_slope = idata.posterior["mu_m"].mean().item()
mu_intercept = idata.posterior["mu_b"].mean().item()

# --- Step 2: OLS fit (pooled) ---
ols_slope, ols_intercept, _, _, _ = linregress(x, y)
x_plot = np.linspace(x.min(), x.max(), 200)
x_plot_centered = x_plot - x.mean()
y_ols = ols_slope * x_plot + ols_intercept

# OLS 1σ band (standard error of prediction)
ols_y_pred = ols_slope * x + ols_intercept
residuals = y - ols_y_pred
ols_sigma = np.std(residuals)
y_ols_upper = y_ols + ols_sigma
y_ols_lower = y_ols - ols_sigma

# --- Step 3: Bayesian predicted line and HDI ---
# Extract posterior samples
posterior_samples = idata.posterior.stack(draws=("chain", "draw"))
posterior_m = posterior_samples["mu_m"].values
posterior_b = posterior_samples["mu_b"].values

# Generate posterior predictive lines
y_bayes_samples = np.outer(posterior_m, x_plot_centered) + posterior_b[:, None]

# Mean of Bayesian prediction
y_bayes_mean = mu_slope * x_plot_centered + mu_intercept

# --- Step 4: Plot everything ---
plt.figure(figsize=(9, 6))

# Data
plt.errorbar(x, y, yerr=yerr, fmt='o', color='gray', ecolor='lightgray', alpha=0.5, label='Observed Data')

# OLS line and ±1σ band
plt.plot(x_plot, y_ols, 'k--', label="OLS Fit")
plt.fill_between(x_plot, y_ols_lower, y_ols_upper, color="black", alpha=0.1, label="OLS ±1σ")

# Bayesian mean line
plt.plot(x_plot, y_bayes_mean, color="tab:green", label="Bayesian Hierarchical Fit")

# 94% HDI band
az.plot_hdi(x_plot, y_bayes_samples, hdi_prob=0.94, color="tab:green", fill_kwargs={"alpha": 0.3})

# Labels and legend
plt.xlabel("Equilibrium Temperature [K]")
plt.ylabel("Metallicity [dex]")
plt.title("Bayesian Hierarchical Regression vs. OLS")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
