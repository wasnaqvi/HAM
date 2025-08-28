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


