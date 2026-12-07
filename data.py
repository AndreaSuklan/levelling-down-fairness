"""Load the benchmark datasets used by Friedler et al. (2019).

Each loader returns a dict with
  X       : pandas DataFrame of model features (protected attribute excluded)
  y       : numpy array, 1 = favourable outcome
  s_bin   : protected attribute with 2 groups (as in Friedler et al.)
  s_multi : the same attribute with 3+ groups
  priv    : privileged group of s_bin (binary-only methods use it)
"""
import os
import sys
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/algofairness/fairness-comparison/master/fairness/data/raw/"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def read_result(path, cmd):
    """Read a results CSV, or exit with the command that creates it."""
    if not os.path.exists(path):
        sys.exit(f"{os.path.relpath(path)} not found: run `{cmd}` first.")
    return pd.read_csv(path)


def _read(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        pd.read_csv(URL + name).to_csv(path, index=False)
    return pd.read_csv(path)


def _encode(df, numeric, categorical):
    X = pd.concat([df[numeric].astype(float),
                   pd.get_dummies(df[categorical].astype(str), drop_first=False).astype(float)],
                  axis=1)
    return X.reset_index(drop=True)


def load_adult():
    df = _read("adult.csv")
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)
    y = (df["income-per-year"].str.strip().str.startswith(">50K")).astype(int).values
    numeric = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    # Friedler et al.'s features: race and sex dropped
    categorical = ["workclass", "education", "marital-status", "occupation", "relationship",
                   "native-country"]
    race = df["race"].str.strip().to_numpy(dtype=str)
    return dict(name="adult", X=_encode(df, numeric, categorical), y=y,
                s_bin=np.where(race == "White", "White", "Non-white"),
                s_multi=race, priv="White", attr="race")


def load_compas():
    df = _read("propublica-recidivism.csv")
    # ProPublica / Friedler et al. filtering
    df = df[(df.days_b_screening_arrest <= 30) & (df.days_b_screening_arrest >= -30)
            & (df.is_recid != -1) & (df.c_charge_degree != "O") & (df.score_text != "N/A")]
    df = df.reset_index(drop=True)
    y = (df["two_year_recid"] == 0).astype(int).values  # favourable = no recidivism
    numeric = ["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]
    # Friedler et al.'s features: race and sex dropped
    categorical = ["age_cat", "c_charge_degree", "c_charge_desc"]
    race = df["race"].to_numpy(dtype=str)
    # Asian (n=31) and Native American (n=11) merged into Other
    multi = np.where(np.isin(race, ["Asian", "Native American"]), "Other", race)
    return dict(name="compas", X=_encode(df, numeric, categorical), y=y,
                s_bin=np.where(race == "Caucasian", "Caucasian", "Non-Caucasian"),
                s_multi=multi, priv="Caucasian", attr="race")


def load_german():
    df = _read("german.csv")
    y = (df["credit"] == 1).astype(int).values
    numeric = ["month", "credit_amount", "investment_as_income_percentage", "residence_since",
               "number_of_credits", "people_liable_for"]
    # Friedler et al.'s features: age and personal_status (sex) dropped
    categorical = ["status", "credit_history", "purpose", "savings", "employment",
                   "other_debtors", "property", "installment_plans", "housing", "skill_level",
                   "telephone", "foreign_worker"]
    age = df["age"].values
    # Friedler et al.: age >= 25 privileged
    multi = pd.cut(age, [0, 24, 35, 50, 200], labels=["<25", "25-35", "36-50", ">50"]).astype(str)
    return dict(name="german", X=_encode(df, numeric, categorical), y=y,
                s_bin=np.where(age >= 25, ">=25", "<25"),
                s_multi=np.asarray(multi), priv=">=25", attr="age")


LOADERS = {"adult": load_adult, "compas": load_compas, "german": load_german}
