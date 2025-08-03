#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  9 09:37:29 2025

@author: felixganga
"""


import streamlit as st
import pandas as pd
import numpy as np
import pickle
import subprocess
import os
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from matplotlib.image import imread
from sklearn.neighbors import NearestNeighbors

# === PARAMÈTRES ===
API_URL        = "http://127.0.0.1:8000/credit"
DATA_PATH      = "/Users/felixganga/Documents/OpenClass_Data/test_7/X_rfecv_test.csv"
FULL_DATA_PATH = "/Users/felixganga/Documents/OpenClass_Data/test_7/full_df_sample.csv"   # adapte vers ton full_df.csv
MODEL_PATH     = "/Users/felixganga/Documents/OpenClass_Data/test_7/lgbm_optimise.pkl"
LOGO_PATH      = "./Data/logo.png"

# === CHARGEMENT DATA & MODÈLE ===
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    if 'DAYS_BIRTH' in df.columns:
        df['YEARS_BIRTH'] = (df['DAYS_BIRTH'] / -365).astype(int)
    return df

@st.cache_data
def load_full_data():
    df = pd.read_csv(FULL_DATA_PATH)
    if 'DAYS_BIRTH' in df.columns:
        df['YEARS_BIRTH'] = (df['DAYS_BIRTH'] / -365).astype(int)
    return df

@st.cache_resource
def load_model():
    return pickle.load(open(MODEL_PATH, "rb"))

df_full = load_full_data()   # pour l’onglet 2
df       = load_data()       # pour onglets 1 & 3
model    = load_model()

id_col        = "Unnamed: 0.1"
ignore        = ['Unnamed: 0', id_col, 'INDEX', 'TARGET']
full_features = [c for c in df_full.columns if c not in ignore]

# === ONGLET 1 : TABLEAU CLIENTÈLE ===
def tab_client():
    st.markdown("### Tableau clientèle")
    d = df.copy()
    filters = {
        'CODE_GENDER':     "Sexe",
        'YEARS_BIRTH':     "Âge",
        'FLAG_OWN_CAR':    "Possession voiture",
        'FLAG_OWN_REALTY': "Possession immobilier"
    }
    sel = {}
    for col, label in filters.items():
        if col in d.columns:
            opts = d[col].astype(str).unique().tolist()
            sel[col] = st.selectbox(label, ['All'] + sorted(opts), key=col)
    df_f = d
    for col, choice in sel.items():
        if choice != 'All':
            df_f = df_f[df_f[col].astype(str) == choice]
    cols = [id_col, 'CODE_GENDER', 'YEARS_BIRTH', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'AMT_CREDIT', 'AMT_ANNUITY']
    display = [c for c in cols if c in df_f.columns]
    st.dataframe(df_f[display], use_container_width=True)
    st.write(f"**Total clients :** {len(df_f)}")

# === ONGLET 2 : COMPARAISON CLIENTÈLE ===
def comparaison_client(idx_client):
    st.markdown("### Comparaison clientèle")
    d = df_full.copy()
    max_n = len(d)
    size  = st.slider("Taille du groupe", 2, max_n, value=min(500, max_n))
    total = st.checkbox("Profil global (tous clients)", value=True)

    X     = d[full_features]
    neigh = NearestNeighbors(n_neighbors=size).fit(X)
    idxs  = neigh.kneighbors(X.iloc[[idx_client]], return_distance=False)[0]
    group = d if total else d.iloc[idxs]

    # Seulement KDE sur YEARS_BIRTH et AMT_CREDIT
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, title in zip(
        axes,
        ['YEARS_BIRTH', 'AMT_CREDIT'],
        ["Âge (années)", "Montant du crédit"]
    ):
        sns.kdeplot(group[col], ax=ax, color='blue', label='Groupe')
        sns.kdeplot([d.loc[idx_client, col]], ax=ax, color='black', label='Client', lw=3)
        ax.axvline(d.loc[idx_client, col], color='red', linestyle='--')
        ax.set_title(title)
        ax.legend()
    st.pyplot(fig, use_container_width=True)

# === ONGLET 3 : VISUALISATION SCORE & SHAP ===
def show_score_and_shap(client_id):
    st.markdown("### Score & explication SHAP")
    resp = requests.get(API_URL, params={"id_client": client_id})
    resp.raise_for_status()
    pred, proba = resp.json()["prediction"], resp.json()["proba"]
    label = "✅ Accordé" if pred == 0 else "❌ Refusé"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=proba,
        title={'text': label},
        gauge={'axis': {'range': [0, 1]}}
    ))
    st.plotly_chart(fig, use_container_width=True)

    res     = subprocess.run(
        ["python", "shap_service.py", str(client_id)],
        capture_output=True, text=True
    )
    img_path = res.stdout.strip()
    if os.path.exists(img_path):
        st.image(img_path, caption=f"SHAP client {client_id}", use_column_width=True)
    else:
        st.error("Impossible de générer l'explication SHAP.")

# === APPLICATION PRINCIPALE ===
st.set_page_config(page_title="Dashboard Crédit", layout="wide")
if os.path.exists(LOGO_PATH):
    st.sidebar.image(imread(LOGO_PATH), use_column_width=True)

st.sidebar.title("Navigation")
pages = ["Tableau clientèle", "Comparaison clientèle", "Visualisation score"]
choice = st.sidebar.radio("Aller à", pages)

if choice == pages[0]:
    tab_client()
elif choice == pages[1]:
    client_ids = df_full[id_col].unique().tolist()
    cid = st.sidebar.selectbox("Client", client_ids)
    idx = df_full.index[df_full[id_col] == cid][0]
    if st.sidebar.button("Montrer comparaison"):
        comparaison_client(idx)
else:
    client_ids = df[id_col].unique().tolist()
    cid = st.sidebar.selectbox("Client", client_ids)
    if st.sidebar.button("Montrer score & SHAP"):
        show_score_and_shap(cid)



