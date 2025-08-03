#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 24 16:23:02 2025

@author: felixganga
"""

#!/usr/bin/env python3
# shap_service.py

import sys
import pickle
import pandas as pd
import shap
import matplotlib.pyplot as plt

def main(client_id):
    # 1) Charger les données et le pipeline
    DATA_PATH  = "/Users/felixganga/Documents/OpenClass_Data/test_7/X_rfecv_test.csv"
    MODEL_PATH = "/Users/felixganga/Documents/OpenClass_Data/test_7/lgbm_optimise.pkl"
    
    df = pd.read_csv(DATA_PATH)
    pipeline = pickle.load(open(MODEL_PATH, "rb"))
    
    # 2) Extraire le classifieur LightGBM du pipeline
    clf = pipeline.named_steps['classifier']
    
    # 3) Préparer X pour ce client
    id_col = "Unnamed: 0.1"
    ignore = ['Unnamed: 0', 'Unnamed: 0.1', 'INDEX', 'TARGET']
    features = [c for c in df.columns if c not in ignore]
    
    X = df[df[id_col] == client_id][features]
    if X.shape[0] == 0:
        raise ValueError(f"Aucun enregistrement pour client_id={client_id}")
    
    # 4) Calculer SHAP
    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X)
    
    # 5) Dessiner et sauver un summary bar plot
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_vals[1] if isinstance(shap_vals, list) else shap_vals,
        X,
        plot_type="bar",
        show=False
    )
    out_path = f"/tmp/shap_{client_id}.png"
    plt.savefig(out_path, bbox_inches="tight")
    print(out_path)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python shap_service.py <client_id>")
        sys.exit(1)
    cid = int(sys.argv[1])
    main(cid)

