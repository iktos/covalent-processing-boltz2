"""
Copyright (C) Iktos - All Rights Reserved

Correlate Boltz-2 affinity predictions with experimental IC50 data from CovalentInDB.

Workflow:
1. Load experimental activity data (CovInDB_P0DTD1_Cys145_553entries.csv)
2. Filter for exact IC50 values (nM and µM converted to nM)
3. Match to pipeline entries by canonical SMILES
4. Load Boltz-2 affinity predictions from predictions/*/affinity_*.json
5. Transform: pIC50_pred = 6 - affinity_pred_value
6. Compute Pearson/Spearman correlations, RMSE, MAE
7. Generate scatter plot
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREDICTIONS_DIR = os.path.join(BASE_DIR, "predictions")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def canonical(smi):
    """Canonicalize SMILES with RDKit."""
    if pd.isna(smi):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def load_activity_data():
    """Load and filter IC50 data from CovalentInDB."""
    df = pd.read_csv(os.path.join(BASE_DIR, "CovInDB_P0DTD1_Cys145_553entries.csv"))
    df["canon_smi"] = df["Smiles"].apply(canonical)

    # Exact IC50 in nM
    ic50_nm = df[
        (df["Activity_type"] == "IC<sub>50</sub>")
        & (df["Relation"] == "=")
        & (df["Unit"] == "nM")
    ].copy()

    # Exact IC50 in µM -> convert to nM
    ic50_um = df[
        (df["Activity_type"] == "IC<sub>50</sub>")
        & (df["Relation"] == "=")
        & (df["Unit"] == "uM")
    ].copy()
    ic50_um["Value"] = ic50_um["Value"] * 1000

    return pd.concat([ic50_nm, ic50_um], ignore_index=True)


def load_affinity_predictions():
    """Load all Boltz-2 affinity JSON files."""
    records = []
    for entry in os.listdir(PREDICTIONS_DIR):
        aff_file = os.path.join(PREDICTIONS_DIR, entry, f"affinity_{entry}.json")
        if os.path.isfile(aff_file):
            with open(aff_file) as fp:
                data = json.load(fp)
            data["ID"] = entry
            records.append(data)
    return pd.DataFrame(records)


def main():
    # Load pipeline mapping table
    map_df = pd.read_csv(os.path.join(BASE_DIR, "intermediate_table_forstep2.csv"))
    map_df["canon_smi"] = map_df["smiles"].apply(canonical)

    # Load experimental IC50
    ic50_df = load_activity_data()
    print(f"Experimental IC50 entries (exact, nM): {len(ic50_df)}")

    # Match by canonical SMILES
    merged = ic50_df.merge(map_df[["ID", "canon_smi"]], on="canon_smi", how="inner")
    print(
        f"Matched to pipeline entries: {len(merged)} ({merged['ID'].nunique()} unique ligands)"
    )

    # Load Boltz-2 affinity predictions
    aff_df = load_affinity_predictions()
    print(f"Affinity predictions available: {len(aff_df)}")

    # Final merge
    final = merged.merge(aff_df, on="ID", how="inner")
    print(
        f"Final dataset: {len(final)} entries ({final['ID'].nunique()} unique ligands)"
    )

    if final["ID"].nunique() < 5:
        print("Too few matched compounds for meaningful analysis.")
        return

    # Compute pIC50
    final["pIC50_exp"] = -np.log10(final["Value"] * 1e-9)

    # Transform Boltz predictions: pIC50_pred = 6 - affinity_pred_value
    final["pIC50_pred"] = 6 - final["affinity_pred_value"]
    final["pIC50_pred1"] = 6 - final["affinity_pred_value1"]
    final["pIC50_pred2"] = 6 - final["affinity_pred_value2"]

    # Deduplicate: median pIC50 (exp and pred) per unique molecule (canonical SMILES)
    final_dedup = (
        final.groupby("canon_smi")
        .agg(
            {
                "pIC50_exp": "median",
                "pIC50_pred": "median",
                "pIC50_pred1": "median",
                "pIC50_pred2": "median",
                "ID": "first",
            }
        )
        .reset_index()
    )

    n = len(final_dedup)
    print(f"\n{'=' * 60}")
    print(f"CORRELATION ANALYSIS (n = {n} unique compounds)")
    print(f"{'=' * 60}")
    print(
        f"Experimental pIC50 range: [{final_dedup['pIC50_exp'].min():.2f}, {final_dedup['pIC50_exp'].max():.2f}]"
    )

    results = []
    for col, label in [
        ("pIC50_pred", "affinity_pred_value"),
        ("pIC50_pred1", "affinity_pred_value1"),
        ("pIC50_pred2", "affinity_pred_value2"),
    ]:
        valid = final_dedup[[col, "pIC50_exp"]].dropna()
        r, p_r = stats.pearsonr(valid[col], valid["pIC50_exp"])
        rho, p_rho = stats.spearmanr(valid[col], valid["pIC50_exp"])
        rmse = np.sqrt(np.mean((valid[col] - valid["pIC50_exp"]) ** 2))
        mae = np.mean(np.abs(valid[col] - valid["pIC50_exp"]))

        print(f"\n  {label} (pIC50_pred = 6 - {label}):")
        print(f"    Pearson r  = {r:.3f} (p = {p_r:.2e})")
        print(f"    Spearman ρ = {rho:.3f} (p = {p_rho:.2e})")
        print(f"    RMSE       = {rmse:.2f} pIC50 units")
        print(f"    MAE        = {mae:.2f} pIC50 units")
        print(f"    Pred range: [{valid[col].min():.2f}, {valid[col].max():.2f}]")

        results.append(
            {
                "metric": label,
                "n": len(valid),
                "pearson_r": r,
                "spearman_rho": rho,
                "rmse": rmse,
                "mae": mae,
            }
        )

    # Scatter plot for ensemble model (affinity_pred_value)
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    x = final_dedup["pIC50_pred"]
    y = final_dedup["pIC50_exp"]

    ax.scatter(x, y, alpha=0.7, edgecolors="k", linewidths=0.5, s=50, c="#4C72B0")

    # Identity line
    all_vals = np.concatenate([x, y])
    lims = [min(all_vals) - 0.3, max(all_vals) + 0.3]
    ax.plot(lims, lims, "--", color="grey", linewidth=1, label="y = x")

    # Linear fit
    slope, intercept = np.polyfit(x, y, 1)
    x_fit = np.linspace(x.min(), x.max(), 100)
    ax.plot(
        x_fit,
        slope * x_fit + intercept,
        "-",
        color="#C44E52",
        linewidth=1.5,
        label=f"Linear fit (r = {results[0]['pearson_r']:.2f})",
    )

    ax.set_xlabel("Predicted pIC50 (6 − affinity_pred_value)", fontsize=12)
    ax.set_ylabel("Experimental pIC50", fontsize=12)
    ax.set_title(
        f"Boltz-2 affinity prediction vs experimental IC50\n"
        f"(n = {n}, Spearman ρ = {results[0]['spearman_rho']:.2f})",
        fontsize=12,
    )
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "affinity_correlation.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\nScatter plot saved: {out_path}")

    # Save results table
    results_df = pd.DataFrame(results)
    results_path = os.path.join(BASE_DIR, "affinity_correlation_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"Results table saved: {results_path}")

    # Save per-compound data
    export_path = os.path.join(BASE_DIR, "affinity_correlation_data.csv")
    final_dedup.to_csv(export_path, index=False)
    print(f"Per-compound data saved: {export_path}")


if __name__ == "__main__":
    main()
