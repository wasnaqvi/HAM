# %%
import pymc as pm
import pandas as pd
import arviz as az
import numpy as np
import matplotlib.pyplot as plt

# %%
# Hierarchical Modelling ARIEL Data.
# read in data from known planets. Plot Planetary Temperature vs. Orbital Period
# s],Star Mass Error Upper [Ms],Star Temperature [K],Star Temperature Error Lower [K],Star Temperature Error Upper [K],Star Radius [Rs],Star Radius Error Lower [Rs],Star Radius Error Upper [Rs],Star Distance [pc],Star Distance Error Lower [pc],Star Distance Error Upper [pc],Star log(g),Star log(g) Error Lower,Star log(g) Error Upper,Gaia ID,Star H Mag,Star J Mag,Star K Mag,Star V Mag,Star Gaia Mag,Star W1 Mag,Star W2 Mag,Star W3 Mag,Star W4 Mag,Star T Mag,
df= pd.read_csv("/Users/wasi/Desktop/HAM/Mission_Candidate_Sample/target_lists/Ariel_MCS_Known_2023-09-29.csv")
# print the df headers.
print(df.columns)
planet_cols = df.columns[df.columns.str.contains("Planet")]
print(planet_cols.tolist())
planet_rad=df['Planet Radius [Re]'].fillna(0)
planet_rad_upper = df['Planet Radius Error Upper [Re]'].fillna(0)
planet_rad_lower = df['Planet Radius Error Lower [Re]'].fillna(0)
planet_period = np.log1p(df['Planet Period [days]'].fillna(0))
planet_period_upper = np.log1p(df['Planet Period Error Upper [days]'].fillna(0))
planet_period_lower = np.log1p(df['Planet Period Error Lower [days]'].fillna(0))
period_error = np.array([np.abs(planet_period_lower), planet_period_upper])
planet_rad_error = np.array([np.abs(planet_rad_lower), planet_rad_upper])
planet_period
# %%
def make_plot(x, y, xerr=None, yerr=None, xlabel=None, ylabel=None,title=None):
    plt.figure(figsize=(8, 6))
    plt.errorbar(x, y, xerr=xerr, yerr=yerr, fmt='o', alpha=0.7,markersize=3,elinewidth=0.8,capsize=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.show()
# %%
make_plot(planet_period, planet_rad, xerr=period_error, yerr=planet_rad_error,
           xlabel='Log(Orbital Period (days))', ylabel='Planet Radius (Re)')
# %%

# TESS Data.

df_toi=pd.read_csv('/Users/wasi/Desktop/HAM/Mission_Candidate_Sample/target_lists/Ariel_MCS_TPCs_2024-07-09.csv')
# print the df headers.
print(df_toi.columns)

# %%
stellar_mass= df_toi['Star Mass [Ms]'].fillna(0)
planet_mass= np.log1p(df_toi['Planet Mass [Me]'].fillna(0))
planet_mass_upper = np.log1p(df_toi['Planet Mass Error Upper [Me]'].fillna(0))
planet_mass_lower = np.log1p(df_toi['Planet Mass Error Lower [Me]'].fillna(0))
planet_semi_major = df_toi['Planet Semi-major Axis [au]'].fillna(0)
metallicity = df_toi['Star Metallicity'].fillna(0)

# %%
make_plot(planet_semi_major, planet_mass, xerr=None, yerr=[np.abs(planet_mass_lower), planet_mass_upper],xlabel='Planet Semi-major Axis (au)', ylabel='Planet Mass (Me)',title='Planet Mass vs Semi-major Axis')

# %%
import pymc as pm
import numpy as np
import matplotlib.pyplot as plt
import arviz as az
from random import random
import scipy.stats as stats

# Generate fake data
fake_x = np.array([random()*20 for _ in range(100)])
fake_y = np.array([random()*100 for _ in range(100)])
fake_y_err_lower = np.array([random()*10 for _ in range(100)])
fake_y_err_upper = np.array([random()*10 for _ in range(100)])

# Linear regression for comparison
lin_slope, lin_intercept, *_ = stats.linregress(fake_x, fake_y)

# PyMC Bayesian linear regression
with pm.Model() as model:
    intercept = pm.Normal("intercept", mu=0, sigma=10)
    slope = pm.Normal("slope", mu=0, sigma=10)
    sigma = pm.HalfNormal("sigma", sigma=10)

    mu = intercept + slope * fake_x
    y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=fake_y)

    idata = pm.sample(1000, tune=1000, return_inferencedata=True)

# Trace plot
az.plot_trace(idata)
plt.show()


mean_intercept = idata.posterior["intercept"].mean().item()
mean_slope = idata.posterior["slope"].mean().item()

# Sort for clean line plotting
sorted_idx = np.argsort(fake_x)
sorted_x = fake_x[sorted_idx]
bayes_fit = mean_intercept + mean_slope * sorted_x

# Original plot
plt.errorbar(fake_x, fake_y, yerr=[fake_y_err_lower, fake_y_err_upper],
             fmt='o', label='Data with error bars')

# OLS line (already shown in your image)
ols_fit = lin_intercept + lin_slope * sorted_x
plt.plot(sorted_x, ols_fit, color='red', label='Ordinary Linear Regression Fit')

# Bayesian fit line
plt.plot(sorted_x, bayes_fit, color='green', linestyle='--', label='Bayesian Linear Fit')

plt.xlabel('Fake X')
plt.ylabel('Fake Y')
plt.title('Fake Data with OLS and Bayesian Fit')
plt.legend()
plt.show()


# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# Set seed for reproducibility
np.random.seed(42)

x = np.linspace(0, 10, 30)

# Larger, heteroscedastic y-errors
y_err = np.random.uniform(2.0, 9.0, size=len(x))  # wide range of uncertainty

# True model
true_slope = 2.0
true_intercept = 10.0

# Generate noisy observations
y = true_slope * x + true_intercept + np.random.normal(0, y_err)

# Add outliers
outlier_indices = np.random.choice(np.arange(len(x)), size=3, replace=False)
y[outlier_indices] += np.random.normal(10, 5, size=3)

# Plot it
plt.errorbar(x, y, yerr=y_err, fmt='o', label='Data with $y_{err}$')
plt.plot(x, true_slope * x + true_intercept, 'k--', label='True Line')
plt.xlabel("x")
plt.ylabel("y")
plt.title("Noisy Data with high variance/error")
plt.legend()
plt.show()


# %%
lin_slope, lin_intercept, r_value, p_value, std_err = stats.linregress(x, y);print(f"OLS Results:\n  Slope = {lin_slope:.2f}\n  Intercept = {lin_intercept:.2f}\n  Std Error = {std_err:.2f}")
residuals = y - (lin_slope * x + lin_intercept)
sigma_ols = np.std(residuals)
print(f"Estimated sigma = {sigma_ols:.2f}")



import pymc as pm
import arviz as az

import pymc as pm
import arviz as az

n = len(x)
coords = {"obs_id": np.arange(n)}

with pm.Model(coords=coords) as group_model:
    # Hyperpriors for group-level distributions
    mu_alpha = pm.Normal("mu_alpha", mu=0, sigma=10)
    sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=20)

    mu_beta = pm.Normal("mu_beta", mu=0, sigma=20)
    sigma_beta = pm.HalfNormal("sigma_beta", sigma=10)

    # Per-observation (group-specific) priors
    alpha = pm.Normal("alpha", mu=mu_alpha, sigma=sigma_alpha, dims="obs_id")
    beta = pm.Normal("beta", mu=mu_beta, sigma=sigma_beta, dims="obs_id")

    # Common residual noise
    sigma = pm.HalfNormal("sigma", sigma=10)

    # Linear model for each observation
    mu = alpha + beta * x

    # Robust likelihood to handle outliers
    y_obs = pm.StudentT("y_obs", nu=4, mu=mu, sigma=sigma, observed=y, dims="obs_id")

    # Sampling
    idata = pm.sample(4000, tune=2000, target_accept=0.95, return_inferencedata=True)





# %%
az.plot_trace(idata, var_names=["mu_alpha", "mu_beta", "sigma", "sigma_alpha", "sigma_beta"])
plt.tight_layout()
plt.show()

mu_beta_mean = idata.posterior["mu_beta"].mean().item()
mu_alpha_mean = idata.posterior["mu_alpha"].mean().item()

plt.errorbar(x, y, yerr=y_err, fmt='o', label="Data")
plt.plot(x, mu_beta_mean * x + mu_alpha_mean, label="Pooled Bayesian Fit", color='green')
plt.plot(x, true_slope * x + true_intercept, 'k--', label='True Line')
plt.legend()
plt.title("Partial Pooling: One Group Per Observation")
plt.xlabel("x")
plt.ylabel("y")
plt.show()


# %%
# Now we are going to apply the same model to the ARIEL data. df_toi['Star Temperature [K]'] (y) vs df_toi['Planet Temperature [K]'] (x)

planet_temp = df_toi['Planet Temperature [K]'].fillna(0)
stellar_temp = df_toi['Star Temperature [K]'].fillna(0)
stellar_temp_upper = df_toi['Star Temperature Error Upper [K]'].fillna(0)
stellar_temp_lower = df_toi['Star Temperature Error Lower [K]'].fillna(0)



# %%

plt.errorbar(
    np.log1p(df_toi['Planet Temperature [K]']),
    np.log1p(df_toi['Star Temperature [K]']),
    yerr=np.log1p([np.abs(stellar_temp_lower), stellar_temp_upper]),
    fmt='o',                # marker style: 'o' = circle
    linestyle='none',       # disables connecting lines
    markersize=3,
    alpha=0.7
)
plt.xlabel("Planet Temperature [K]")
plt.ylabel("Star Temperature [K]")
plt.grid(True)
plt.show()

# %%
mj= df_toi['Planet Mass [Mjup]'].fillna(0)
plt.scatter(
    df_toi['Planet Period [days]'],
    mass_mj,
    marker='o',     # correct usage
    s=10,           # point size (alternative to markersize)
    alpha=0.7
)

plt.xlabel('Planet Period [days]')
plt.ylabel('Planet Mass [Mjup]')
plt.title('Planet Mass vs Period')
plt.xlim(20)
plt.grid(True)
plt.show()


# %%
# Ensure required columns are present and fill NAs
planet_period = df_toi['Planet Period [days]'].fillna(0)
planet_mass = df_toi['Planet Mass [Mjup]'].fillna(0)
planet_temp = df_toi['Planet Temperature [K]'].fillna(0)

# Apply filters for Hot Jupiter criteria
hot_jupiters = df_toi[
    (planet_period < 10) &
    (planet_mass > 0.36) &
    (planet_temp > 1500)
]

# Show result summary
print(f"Number of Hot Jupiter candidates: {len(hot_jupiters)}")
hot_jupiters[['Planet Name', 'Planet Period [days]', 'Planet Mass [Mjup]', 'Planet Temperature [K]']].head()


# %%

plt.scatter(
    hot_jupiters['Planet Period [days]'],
    hot_jupiters['Planet Mass [Mjup]'],
    marker='o',
    s=10,
    alpha=0.7
)

# %%

# We know that a hot Jupiter's dayside temperature is proportional to the irradiation temp.
#which is approx gven the formula: T_0 = T_eff * (R_star / (a))**0.5

T_0 = hot_jupiters['Star Temperature [K]'] * (hot_jupiters['Star Radius [Rs]'] / hot_jupiters['Planet Semi-major Axis [au]'])**0.5

# Using this intuition we plot mu_day = m(T_0-<T_0>) + b. where <T_0> is the mean temperature of the hot Jupiters.
# The hierarchical mean is now a line describing the relationship between the irradiation temperature and the dayside temperature.
# Using the following weakly informative priors as hyperparameters:
# T_d ~ N(mu_day, sigma_day)
# m ~ N(1,0.5), b ~ N(2200,500), sigma_day ~ HalfNormal(500 K) 
# Calculate best fit hierarchical parameters mu_day, m, b, sigma_m.


import pymc as pm
import numpy as np
import arviz as az

# Compute T_0
T_0 = hot_jupiters['Star Temperature [K]'].values * (
    hot_jupiters['Star Radius [Rs]'].values / hot_jupiters['Planet Semi-major Axis [au]'].values
)**0.5

# Observed dayside temperatures
T_d = hot_jupiters['Planet Temperature [K]'].values
T_0_centered = T_0 - np.mean(T_0)

n_planets = len(T_0)
coords = {"planet": np.arange(n_planets)}

with pm.Model(coords=coords) as hot_jupiter_mod:
    # Hyperpriors
    mu_m = pm.Normal("mu_m", mu=1.0, sigma=0.5)
    sigma_m = pm.HalfNormal("sigma_m", sigma=0.5)
    
    mu_b = pm.Normal("mu_b", mu=2200, sigma=500)
    sigma_b = pm.HalfNormal("sigma_b", sigma=500)

    # Planet-level slope and intercept
    m = pm.Normal("m", mu=mu_m, sigma=sigma_m, dims="planet")
    b = pm.Normal("b", mu=mu_b, sigma=sigma_b, dims="planet")

    # Observation noise
    sigma_day = pm.HalfNormal("sigma_day", sigma=500)

    # Model mean
    mu_day = m * T_0_centered + b

    # Likelihood
    T_d_obs = pm.Normal("T_d_obs", mu=mu_day, sigma=sigma_day, observed=T_d, dims="planet")

    # Sampling
    idata = pm.sample(4000, tune=2000, target_accept=0.95, return_inferencedata=True)

# %%

# --- Center the T0 predictor ---
T_0_centered = T_0 
n_planets = len(T_0)



# Measurement uncertainty (from asymmetric error bars)
T_d_err_low = hot_jupiters['Star Temperature Error Lower [K]'].values*(hot_jupiters['Star Temperature [K]'].values / hot_jupiters['Planet Temperature [K]'].values)**0.5
T_d_err_high = hot_jupiters['Star Temperature Error Upper [K]'].values*(hot_jupiters['Star Temperature [K]'].values / hot_jupiters['Planet Temperature [K]'].values)**0.5
T_d_sigma = 0.5 * (T_d_err_low + T_d_err_high)

coords = {"planet": np.arange(n_planets)}
# %%

# Actual pipeline that works

import numpy as np
import pandas as pd

np.random.seed(42)

# Provided temperature data stats
n = 876
hot_temp = np.random.normal(loc=2045.96, scale=563.82, size=n)
hot_temp = np.clip(hot_temp, 1501.65, 5321.54)  # enforce realistic bounds

# Group assignment (e.g. 5 groups)
n_groups = 100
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
