"""
Copyright (C) Iktos - All Rights Reserved

Statistical analysis of RMSD results for publication.

Produces:
- Summary statistics (all entries + non-redundant set)
- Figures: histogram, cumulative plot, boxplot by warhead type
- Deduplication based on identical smiles_after_reaction
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_merge():
    step2 = pd.read_csv(os.path.join(BASE_DIR, "intermediate_table_forstep2.csv"))
    step3 = pd.read_csv(os.path.join(BASE_DIR, "intermediate_table_forstep3.csv"))
    rmsd = pd.read_csv(os.path.join(BASE_DIR, "rmsd_results.csv"))

    df = (
        step2[["ID", "PDB", "WH_type", "smiles"]]
        .merge(step3[["ID", "smiles_after_reaction"]], on="ID")
        .merge(
            rmsd[
                [
                    "ID",
                    "rmsd",
                    "n_atoms_matched",
                    "n_atoms_pred",
                    "n_atoms_ref",
                    "method",
                    "mcs_reason",
                    "protein_ca_rmsd",
                ]
            ],
            on="ID",
        )
    )
    return df


def deduplicate(df):
    """Pool redundant entries (same molecule compared to different PDB refs).
    For molecules with multiple references, take the median RMSD."""
    grouped = (
        df.groupby("smiles_after_reaction")
        .agg(
            rmsd=("rmsd", "median"),
            n_refs=("ID", "count"),
            n_atoms_pred=("n_atoms_pred", "first"),
            WH_type=("WH_type", "first"),
            protein_ca_rmsd=("protein_ca_rmsd", "median"),
            method=("method", lambda x: "full" if (x == "full").all() else "MCS"),
        )
        .reset_index()
    )
    return grouped


def print_statistics(df, label):
    n = len(df)
    print(f"\n{'=' * 60}")
    print(f"  {label} (N = {n})")
    print(f"{'=' * 60}")
    print(f"  Mean RMSD:   {df['rmsd'].mean():.2f} ± {df['rmsd'].std():.2f} Å")
    print(f"  Median RMSD: {df['rmsd'].median():.2f} Å")
    print(f"  Min / Max:   {df['rmsd'].min():.2f} / {df['rmsd'].max():.2f} Å")
    print(
        f"  IQR:         {df['rmsd'].quantile(0.25):.2f} – {df['rmsd'].quantile(0.75):.2f} Å"
    )
    print()
    for thresh in [1, 2, 3, 5]:
        count = (df["rmsd"] < thresh).sum()
        print(f"  RMSD < {thresh} Å: {count:3d} / {n} ({count / n * 100:.1f}%)")
    print()
    print(
        f"  Method breakdown: full={(df['method'] == 'full').sum()}, MCS={(df['method'] == 'MCS').sum()}"
    )
    print()
    print("  Percentiles:")
    for p in [10, 25, 50, 75, 90, 95]:
        print(f"    P{p:2d}: {df['rmsd'].quantile(p / 100):.2f} Å")


def print_warhead_table(df):
    print(f"\n{'=' * 60}")
    print("  RMSD by warhead type")
    print(f"{'=' * 60}")
    print(
        f"{'Warhead':<30} {'N':>3} {'Median':>7} {'Mean±SD':>12} {'<2Å':>5} {'<3Å':>5}"
    )
    print("-" * 70)
    for wh, grp in sorted(df.groupby("WH_type"), key=lambda x: -len(x[1])):
        n = len(grp)
        med = grp["rmsd"].median()
        mean = grp["rmsd"].mean()
        sd = grp["rmsd"].std() if n > 1 else 0
        lt2 = (grp["rmsd"] < 2).sum()
        lt3 = (grp["rmsd"] < 3).sum()
        print(
            f"{wh:<30} {n:>3} {med:>6.2f}  {mean:>5.2f}±{sd:<5.2f} {lt2:>3}/{n:<2} {lt3:>3}/{n:<2}"
        )


def plot_histogram(df, filename):
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.arange(0, df["rmsd"].max() + 0.5, 0.5)
    ax.hist(df["rmsd"], bins=bins, color="#4C78A8", edgecolor="white", linewidth=0.5)
    ax.axvline(
        df["rmsd"].median(),
        color="#E45756",
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {df['rmsd'].median():.2f} Å",
    )
    ax.axvline(
        2.0, color="#54A24B", linestyle=":", linewidth=1.5, label="2 Å threshold"
    )
    ax.set_xlabel("Ligand RMSD (Å)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title(
        f"Ligand RMSD distribution (N={len(df)} unique molecules)", fontsize=12
    )
    ax.legend(fontsize=10)
    ax.set_xlim(0, None)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: figures/{filename}")


def plot_cumulative(df, filename):
    sorted_rmsd = np.sort(df["rmsd"].values)
    cumulative = np.arange(1, len(sorted_rmsd) + 1) / len(sorted_rmsd) * 100

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sorted_rmsd, cumulative, color="#4C78A8", linewidth=2)
    ax.axhline(50, color="grey", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.axvline(
        2.0,
        color="#54A24B",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label=f"2 Å: {(df['rmsd'] < 2).sum() / len(df) * 100:.0f}%",
    )
    ax.axvline(
        3.0,
        color="#F58518",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label=f"3 Å: {(df['rmsd'] < 3).sum() / len(df) * 100:.0f}%",
    )
    ax.set_xlabel("Ligand RMSD (Å)", fontsize=11)
    ax.set_ylabel("Cumulative % of entries", fontsize=11)
    ax.set_title(f"Cumulative RMSD distribution (N={len(df)})", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim(0, sorted_rmsd[-1] + 0.5)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: figures/{filename}")


def plot_boxplot_warhead(df, filename):
    wh_order = df.groupby("WH_type")["rmsd"].median().sort_values().index.tolist()
    wh_counts = df["WH_type"].value_counts()
    # Only show warhead types with >= 2 entries
    wh_order = [w for w in wh_order if wh_counts[w] >= 2]
    df_plot = df[df["WH_type"].isin(wh_order)]

    fig, ax = plt.subplots(figsize=(8, 5))
    data_by_wh = [df_plot[df_plot["WH_type"] == w]["rmsd"].values for w in wh_order]
    labels = [f"{w}\n(n={wh_counts[w]})" for w in wh_order]

    bp = ax.boxplot(
        data_by_wh,
        labels=labels,
        patch_artist=True,
        vert=True,
        medianprops=dict(color="#E45756", linewidth=2),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#4C78A8")
        patch.set_alpha(0.6)

    ax.axhline(2.0, color="#54A24B", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_ylabel("Ligand RMSD (Å)", fontsize=11)
    ax.set_title("RMSD by warhead type", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: figures/{filename}")


def plot_rmsd_vs_size(df, filename):
    fig, ax = plt.subplots(figsize=(6, 4))
    full = df[df["method"] == "full"]
    mcs = df[df["method"] == "MCS"]
    ax.scatter(
        full["n_atoms_pred"],
        full["rmsd"],
        alpha=0.6,
        s=30,
        color="#4C78A8",
        label=f"Full match (n={len(full)})",
        edgecolors="none",
    )
    if len(mcs) > 0:
        ax.scatter(
            mcs["n_atoms_pred"],
            mcs["rmsd"],
            alpha=0.6,
            s=30,
            color="#F58518",
            label=f"MCS match (n={len(mcs)})",
            edgecolors="none",
            marker="^",
        )
    ax.axhline(2.0, color="#54A24B", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Number of heavy atoms (prediction)", fontsize=11)
    ax.set_ylabel("Ligand RMSD (Å)", fontsize=11)
    ax.set_title("RMSD vs. ligand size", fontsize=12)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: figures/{filename}")


def save_results_table(df_all, df_unique):
    output_all = os.path.join(BASE_DIR, "rmsd_results_with_analysis.csv")
    df_all["is_redundant"] = df_all.duplicated("smiles_after_reaction", keep="first")
    df_all.to_csv(output_all, index=False)
    print("\n  Saved full table: rmsd_results_with_analysis.csv")

    output_unique = os.path.join(BASE_DIR, "rmsd_results_nonredundant.csv")
    df_unique.to_csv(output_unique, index=False)
    print("  Saved non-redundant table: rmsd_results_nonredundant.csv")


def main():
    df = load_and_merge()
    df_unique = deduplicate(df)

    print("\n" + "=" * 60)
    print("  RMSD ANALYSIS FOR PUBLICATION")
    print("  Covalent co-folding with Boltz-2")
    print("=" * 60)
    n_pooled = (df_unique["n_refs"] > 1).sum()
    print(f"\n  Dataset: {len(df)} total entries, {len(df_unique)} unique molecules")
    print(
        f"  Deduplication: median RMSD pooling for {n_pooled} molecules with multiple PDB references"
    )

    print_statistics(df, "ALL ENTRIES (N=172)")
    print_statistics(df_unique, "NON-REDUNDANT SET (N=140, unique molecules)")
    print_warhead_table(df_unique)

    # Correlation analysis
    print(f"\n{'=' * 60}")
    print("  CORRELATION ANALYSIS (non-redundant)")
    print(f"{'=' * 60}")
    r_size, p_size = stats.spearmanr(df_unique["n_atoms_pred"], df_unique["rmsd"])
    print(f"  RMSD vs ligand size: Spearman ρ={r_size:.3f}, p={p_size:.2e}")
    r_ca, p_ca = stats.spearmanr(df_unique["protein_ca_rmsd"], df_unique["rmsd"])
    print(f"  RMSD vs protein CA RMSD: Spearman ρ={r_ca:.3f}, p={p_ca:.2e}")

    # Figures
    print(f"\n{'=' * 60}")
    print("  GENERATING FIGURES")
    print(f"{'=' * 60}")
    plot_histogram(df_unique, "rmsd_histogram.png")
    plot_cumulative(df_unique, "rmsd_cumulative.png")
    plot_boxplot_warhead(df_unique, "rmsd_boxplot_warhead.png")
    plot_rmsd_vs_size(df_unique, "rmsd_vs_size.png")

    save_results_table(df, df_unique)


if __name__ == "__main__":
    main()
