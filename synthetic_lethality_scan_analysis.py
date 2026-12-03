#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Publication-oriented counterfactual synthetic-lethality scan.

Core task
---------
For each driver gene and each wild-type DepMap cell line, set the driver mutation
status from 0 -> 1 in silico, then compare predicted target-gene dependency before
and after the intervention. For lower-is-stronger GeneEffect scores:

    delta = perturbed_prediction - baseline_prediction
    cf_sl_score = -delta

Thus cf_sl_score > 0 means the virtual driver mutation makes the target more
essential / more negatively dependent.

This script preserves all analysis-ready outputs rather than only significant hits.
It also validates counterfactual signals against observed mutant-vs-WT dependency
when measured DepMap GeneEffect is available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import (
    binomtest,
    mannwhitneyu,
    pearsonr,
    spearmanr,
    ttest_1samp,
    ttest_ind,
    wilcoxon,
)
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

warnings.filterwarnings("ignore", category=RuntimeWarning)


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def safe_name(x: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(x))


def bh_fdr(p: Sequence[float]) -> np.ndarray:
    arr = np.asarray(p, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    ok = np.isfinite(arr)
    if ok.any():
        out[ok] = multipletests(arr[ok], method="fdr_bh")[1]
    return out


def finite_pair(x: Sequence[float], y: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def safe_corr(x, y, method="pearson") -> float:
    x, y = finite_pair(x, y)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    try:
        return float(pearsonr(x, y)[0] if method == "pearson" else spearmanr(x, y)[0])
    except Exception:
        return np.nan


def percentile_bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator,
                                 n_boot: int = 500, alpha: float = 0.05) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or n_boot <= 0:
        return np.nan, np.nan
    means = np.empty(n_boot, dtype=float)
    n = len(values)
    for i in range(n_boot):
        means[i] = np.mean(values[rng.integers(0, n, size=n)])
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_effect_stats(deltas: Sequence[float], rng: np.random.Generator,
                        n_bootstrap: int = 500) -> Dict[str, float]:
    """Statistics for counterfactual delta = perturbed - baseline.

    Returned cf_sl_score is positive when perturbation increases target dependency
    for lower-is-stronger dependency scores.
    """
    x = np.asarray(deltas, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {}
    mean_delta = float(np.mean(x))
    median_delta = float(np.median(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else np.nan
    sem = float(sd / np.sqrt(n)) if n > 1 and np.isfinite(sd) else np.nan
    cf_score = -mean_delta
    cf_median_score = -median_delta
    dz = float(-mean_delta / sd) if n > 1 and np.isfinite(sd) and sd > 0 else np.nan
    direction_fraction = float(np.mean(x < 0))

    try:
        t_p = float(ttest_1samp(x, 0.0, alternative="less", nan_policy="omit").pvalue) if n > 1 else np.nan
    except TypeError:
        t_res = ttest_1samp(x, 0.0, nan_policy="omit")
        t_p = float(t_res.pvalue / 2 if t_res.statistic < 0 else 1 - t_res.pvalue / 2)

    try:
        if n > 0 and np.any(x != 0):
            w_p = float(wilcoxon(x, alternative="less", zero_method="wilcox").pvalue)
        else:
            w_p = 1.0
    except Exception:
        w_p = np.nan

    try:
        sign_p = float(binomtest(int(np.sum(x < 0)), n=n, p=0.5, alternative="greater").pvalue)
    except Exception:
        sign_p = np.nan

    lo, hi = percentile_bootstrap_mean_ci(x, rng, n_boot=n_bootstrap)
    # Convert delta CI to SL-score CI by sign reversal.
    score_ci_low = -hi if np.isfinite(hi) else np.nan
    score_ci_high = -lo if np.isfinite(lo) else np.nan

    return {
        "n_cf_samples": int(n),
        "mean_delta": mean_delta,
        "median_delta": median_delta,
        "delta_sd": sd,
        "delta_sem": sem,
        "cf_sl_score": cf_score,
        "cf_median_sl_score": cf_median_score,
        "cf_effect_dz": dz,
        "cf_direction_fraction": direction_fraction,
        "cf_ttest_p": t_p,
        "cf_wilcoxon_p": w_p,
        "cf_sign_p": sign_p,
        "cf_bootstrap_ci_low": score_ci_low,
        "cf_bootstrap_ci_high": score_ci_high,
        "delta_q05": float(np.quantile(x, 0.05)),
        "delta_q25": float(np.quantile(x, 0.25)),
        "delta_q75": float(np.quantile(x, 0.75)),
        "delta_q95": float(np.quantile(x, 0.95)),
    }


def observed_group_stats(mut_values: Sequence[float], wt_values: Sequence[float]) -> Dict[str, float]:
    """Observed mutant-vs-WT dependency statistics, lower dependency = stronger."""
    mut = np.asarray(mut_values, dtype=float)
    wt = np.asarray(wt_values, dtype=float)
    mut = mut[np.isfinite(mut)]
    wt = wt[np.isfinite(wt)]
    nm, nw = len(mut), len(wt)
    if nm < 2 or nw < 2:
        return {
            "n_mutant": nm, "n_wildtype": nw,
            "observed_sl_score": np.nan,
            "observed_mannwhitney_p": np.nan,
            "observed_welch_p": np.nan,
        }

    mut_mean, wt_mean = float(np.mean(mut)), float(np.mean(wt))
    score = wt_mean - mut_mean  # positive = mutant is more dependent
    mut_sd = float(np.std(mut, ddof=1))
    wt_sd = float(np.std(wt, ddof=1))
    pooled_num = (nm - 1) * mut_sd**2 + (nw - 1) * wt_sd**2
    pooled_den = max(nm + nw - 2, 1)
    pooled_sd = math.sqrt(max(pooled_num / pooled_den, 0.0))
    cohens_d_sl = float(score / pooled_sd) if pooled_sd > 0 else np.nan

    try:
        mw = mannwhitneyu(mut, wt, alternative="less")
        mw_p = float(mw.pvalue)
        # Positive when mutant tends to have lower dependency values.
        cliffs_sl = float(1.0 - 2.0 * mw.statistic / (nm * nw))
    except Exception:
        mw_p, cliffs_sl = np.nan, np.nan

    try:
        welch_p = float(ttest_ind(mut, wt, equal_var=False, alternative="less", nan_policy="omit").pvalue)
    except TypeError:
        r = ttest_ind(mut, wt, equal_var=False, nan_policy="omit")
        welch_p = float(r.pvalue / 2 if r.statistic < 0 else 1 - r.pvalue / 2)

    return {
        "n_mutant": int(nm),
        "n_wildtype": int(nw),
        "mutant_dependency_mean": mut_mean,
        "wildtype_dependency_mean": wt_mean,
        "mutant_dependency_median": float(np.median(mut)),
        "wildtype_dependency_median": float(np.median(wt)),
        "observed_sl_score": score,
        "observed_cohens_d": cohens_d_sl,
        "observed_cliffs_delta": cliffs_sl,
        "observed_mannwhitney_p": mw_p,
        "observed_welch_p": welch_p,
    }


def file_info(path: Optional[str]) -> Dict[str, object]:
    if not path:
        return {"path": None, "exists": False}
    p = Path(path)
    info = {"path": str(p.resolve()) if p.exists() else str(p), "exists": p.exists()}
    if p.exists() and p.is_file():
        st = p.stat()
        info.update({"size_bytes": st.st_size, "mtime": st.st_mtime})
    return info


def load_list(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def normalize_gene_name(g: str) -> str:
    g = str(g).strip()
    # DepMap often stores "GENE (EntrezID)".
    if " (" in g and g.endswith(")"):
        g = g.rsplit(" (", 1)[0]
    return g


def read_dependency_aligned(path: str, samples: Sequence[str], dep_genes: Sequence[str]) -> pd.DataFrame:
    dep = pd.read_csv(path, index_col=0)
    dep.index = dep.index.astype(str)
    dep.columns = [normalize_gene_name(c) for c in dep.columns]
    # Collapse duplicate normalized gene names by mean.
    if dep.columns.duplicated().any():
        dep = dep.T.groupby(level=0).mean().T
    missing_samples = [s for s in samples if str(s) not in dep.index]
    if missing_samples:
        raise ValueError(f"Dependency file missing {len(missing_samples)} dataset samples; examples: {missing_samples[:5]}")
    missing_genes = [g for g in dep_genes if normalize_gene_name(g) not in dep.columns]
    if missing_genes:
        raise ValueError(f"Dependency file missing {len(missing_genes)} dependency genes after normalization; examples: {missing_genes[:5]}")
    dep = dep.loc[[str(s) for s in samples], [normalize_gene_name(g) for g in dep_genes]].copy()
    dep.columns = [normalize_gene_name(g) for g in dep_genes]
    return dep


def align_fingerprints(fp_path: str, dep_genes: Sequence[str], tcga_genes: Sequence[str],
                       fp_gene_file: Optional[str], missing_mode: str) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:
    if not os.path.exists(fp_path):
        raise FileNotFoundError(
            f"Gene fingerprint file not found: {fp_path}. Random/identity fallback is disabled for formal analysis."
        )
    fp = np.load(fp_path)
    if fp.ndim != 2:
        raise ValueError(f"Fingerprint array must be 2D, got shape={fp.shape}")

    if fp_gene_file:
        fp_genes = [normalize_gene_name(x) for x in load_list(fp_gene_file)]
        if len(fp_genes) != fp.shape[0]:
            raise ValueError(f"Fingerprint gene-name count {len(fp_genes)} != fingerprint rows {fp.shape[0]}")
        source = "explicit_gene_file"
    else:
        if fp.shape[0] != len(tcga_genes):
            raise ValueError(
                "No --gene_fingerprint_genes_file supplied and fingerprint rows do not match TCGA gene list. "
                "Provide explicit fingerprint gene names to avoid silent gene-order errors."
            )
        fp_genes = [normalize_gene_name(x) for x in tcga_genes]
        source = "assumed_tcga_gene_order_shape_matched"

    gene_to_row = {}
    for i, g in enumerate(fp_genes):
        if g not in gene_to_row:
            gene_to_row[g] = i

    aligned, rows, kept_genes = [], [], []
    for g0 in dep_genes:
        g = normalize_gene_name(g0)
        if g in gene_to_row:
            aligned.append(fp[gene_to_row[g]])
            kept_genes.append(g)
            rows.append({"gene": g, "status": "matched", "fingerprint_row": gene_to_row[g], "alignment_source": source})
        elif missing_mode == "zero":
            aligned.append(np.zeros(fp.shape[1], dtype=fp.dtype))
            kept_genes.append(g)
            rows.append({"gene": g, "status": "missing_zero_filled", "fingerprint_row": -1, "alignment_source": source})
        else:
            rows.append({"gene": g, "status": "excluded_missing_fingerprint", "fingerprint_row": -1, "alignment_source": source})

    if not aligned:
        raise ValueError("No dependency genes could be aligned to fingerprint rows.")
    return np.asarray(aligned, dtype=np.float32), pd.DataFrame(rows), kept_genes


def load_optional_table(path: Optional[str], sample_id_col: str = "sample_id") -> Optional[pd.DataFrame]:
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if sample_id_col in df.columns:
        df = df.set_index(sample_id_col)
    else:
        # If first column looks like index, accept it.
        first = df.columns[0]
        if df[first].astype(str).is_unique:
            df = df.set_index(first)
    df.index = df.index.astype(str)
    return df


def build_known_sl_set(path: Optional[str]) -> set:
    if not path:
        return set()
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "driver" in cols and "target" in cols:
        a, b = cols["driver"], cols["target"]
    elif "gene_a" in cols and "gene_b" in cols:
        a, b = cols["gene_a"], cols["gene_b"]
    else:
        raise ValueError("Known-SL file requires driver,target or gene_a,gene_b columns")
    out = set()
    for x, y in zip(df[a], df[b]):
        x, y = normalize_gene_name(x), normalize_gene_name(y)
        out.add((x, y))
        out.add((y, x))
    return out


def annotate_druggability(df: pd.DataFrame, path: Optional[str]) -> pd.DataFrame:
    if not path:
        return df
    d = pd.read_csv(path)
    gene_col = next((c for c in d.columns if c.lower() in {"gene", "target", "symbol", "gene_symbol"}), None)
    if gene_col is None:
        raise ValueError("Druggability file needs a gene/target/symbol/gene_symbol column")
    d = d.copy()
    d[gene_col] = d[gene_col].map(normalize_gene_name)
    d = d.drop_duplicates(gene_col)
    rename = {c: f"druggability_{c}" for c in d.columns if c != gene_col}
    d = d.rename(columns=rename)
    return df.merge(d, how="left", left_on="target", right_on=gene_col).drop(columns=[gene_col], errors="ignore")


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def make_plots(pair_df: pd.DataFrame, out_dir: Path, top_n: int = 25) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"Plotting skipped: {e}")
        return

    fig_dir = ensure_dir(out_dir / "figures")

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    if {"cf_sl_score", "cf_ttest_fdr_global"}.issubset(pair_df.columns):
        x = pair_df["cf_sl_score"].to_numpy(float)
        q = pair_df["cf_ttest_fdr_global"].to_numpy(float)
        y = -np.log10(np.clip(q, 1e-300, 1.0))
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(x, y, s=10, alpha=0.55)
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Counterfactual SL score (-mean delta)")
        ax.set_ylabel("-log10(global FDR)")
        ax.set_title("Counterfactual driver-target scan")
        save(fig, "counterfactual_volcano")

    tmp = pair_df.dropna(subset=["cf_sl_score"]).sort_values("cf_sl_score", ascending=False).head(top_n).copy()
    if len(tmp):
        tmp["pair"] = tmp["driver"] + " → " + tmp["target"]
        fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(tmp))))
        ax.barh(np.arange(len(tmp)), tmp["cf_sl_score"].iloc[::-1])
        ax.set_yticks(np.arange(len(tmp)))
        ax.set_yticklabels(tmp["pair"].iloc[::-1])
        ax.set_xlabel("Counterfactual SL score")
        ax.set_title(f"Top {len(tmp)} counterfactual candidates")
        save(fig, "top_counterfactual_candidates")

    if {"observed_sl_score", "cf_sl_score"}.issubset(pair_df.columns):
        z = pair_df.dropna(subset=["observed_sl_score", "cf_sl_score"])
        if len(z) >= 3:
            r = safe_corr(z["cf_sl_score"], z["observed_sl_score"], "spearman")
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(z["cf_sl_score"], z["observed_sl_score"], s=10, alpha=0.55)
            ax.axhline(0, linewidth=1)
            ax.axvline(0, linewidth=1)
            ax.set_xlabel("Counterfactual SL score")
            ax.set_ylabel("Observed mutant-vs-WT SL score")
            ax.set_title(f"Counterfactual vs observed effects (Spearman={r:.3f})")
            save(fig, "counterfactual_vs_observed")

    # Driver × top-target heatmap.
    if len(pair_df):
        top_targets = (pair_df.groupby("target")["cf_sl_score"].max().sort_values(ascending=False).head(30).index)
        hm = pair_df[pair_df["target"].isin(top_targets)].pivot_table(index="driver", columns="target", values="cf_sl_score", aggfunc="mean")
        if hm.shape[0] and hm.shape[1]:
            fig, ax = plt.subplots(figsize=(max(8, 0.35 * hm.shape[1]), max(4, 0.45 * hm.shape[0])))
            im = ax.imshow(hm.to_numpy(), aspect="auto")
            ax.set_yticks(np.arange(hm.shape[0]))
            ax.set_yticklabels(hm.index)
            ax.set_xticks(np.arange(hm.shape[1]))
            ax.set_xticklabels(hm.columns, rotation=90)
            ax.set_title("Driver-target counterfactual SL scores")
            fig.colorbar(im, ax=ax, label="CF SL score")
            save(fig, "driver_target_heatmap")


# -----------------------------------------------------------------------------
# Deep validation for top pairs
# -----------------------------------------------------------------------------

def deep_validate_top_pairs(pair_df: pd.DataFrame, dep_df: pd.DataFrame, mut_df: pd.DataFrame,
                            sample_info: Optional[pd.DataFrame], cancer_col: str,
                            out_dir: Path, top_n: int, min_group: int) -> None:
    if top_n <= 0 or sample_info is None or cancer_col not in sample_info.columns:
        return
    top = pair_df.sort_values(["high_confidence", "cf_sl_score"], ascending=[False, False]).head(top_n)
    rows = []
    sample_rows = []
    common_ids = dep_df.index.intersection(sample_info.index).intersection(mut_df.index)
    for _, r in top.iterrows():
        d, t = r["driver"], r["target"]
        if d not in mut_df.columns or t not in dep_df.columns:
            continue
        for cancer, ids in sample_info.loc[common_ids].groupby(cancer_col).groups.items():
            ids = [i for i in ids if i in dep_df.index and i in mut_df.index]
            status = mut_df.loc[ids, d].astype(float) > 0.5
            mut_ids = list(np.asarray(ids)[status.to_numpy()])
            wt_ids = list(np.asarray(ids)[~status.to_numpy()])
            st = observed_group_stats(dep_df.loc[mut_ids, t], dep_df.loc[wt_ids, t])
            if st.get("n_mutant", 0) >= min_group and st.get("n_wildtype", 0) >= min_group:
                rows.append({"driver": d, "target": t, "cancer_type": cancer, **st})
            for sid in ids:
                sample_rows.append({
                    "sample_id": sid,
                    "driver": d,
                    "target": t,
                    "cancer_type": cancer,
                    "driver_mutant": int(float(mut_df.loc[sid, d]) > 0.5),
                    "observed_dependency": dep_df.loc[sid, t],
                })
    dv = ensure_dir(out_dir / "deep_validation")
    if rows:
        x = pd.DataFrame(rows)
        x["observed_mannwhitney_fdr"] = bh_fdr(x["observed_mannwhitney_p"])
        x.to_csv(dv / "top_pairs_per_cancer_observed_stats.csv.gz", index=False, compression="gzip")
    if sample_rows:
        pd.DataFrame(sample_rows).to_csv(dv / "top_pairs_sample_level_observed_data.csv.gz", index=False, compression="gzip")


# -----------------------------------------------------------------------------
# Main scan
# -----------------------------------------------------------------------------

def main(args) -> None:
    rng = set_seed(args.seed)
    out_dir = Path(args.out_dir)
    manifest_dir = ensure_dir(out_dir / "00_manifest")
    sample_dir = ensure_dir(out_dir / "01_sample_level")
    pair_dir = ensure_dir(out_dir / "02_pair_level")
    matrix_dir = ensure_dir(out_dir / "03_matrices")
    stats_dir = ensure_dir(out_dir / "04_statistics")
    ensure_dir(out_dir / "05_models")

    json_dump(vars(args), manifest_dir / "arguments.json")
    json_dump({
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
    }, manifest_dir / "software_versions.json")

    file_manifest = []
    for key in [
        "gene_names_file", "meth_features_file", "mut_genes_file", "cnv_features_file",
        "depmap_omics_dir", "dependency_file", "gene_fingerprint_npy", "gene_fingerprint_genes_file",
        "pathway_gmt", "pathway_relation_file", "pretrain_model_path", "dependency_head_path",
        "sample_info_file", "known_sl_pairs", "druggability_file",
    ]:
        if hasattr(args, key):
            rec = {"argument": key, **file_info(getattr(args, key))}
            file_manifest.append(rec)
    pd.DataFrame(file_manifest).to_csv(manifest_dir / "input_file_manifest.csv", index=False)

    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
    print(f"Using device: {device}")

    # Import project modules only when running the real scan. This keeps helper
    # statistics importable for unit tests outside the project tree.
    project_root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from model.Transformed_model import TransformedNet
    from model.DependencyPredictor import DependencyPredictor
    from dataset.depmap_dataset import DepMapDataset
    from model.pathway_utils import load_pathway_gene_map, get_pathway_attention_bias

    # 1) TCGA feature lists.
    tcga_genes = [normalize_gene_name(x) for x in pd.read_csv(args.gene_names_file)["gene_symbol"].tolist()]
    tcga_meth = load_list(args.meth_features_file)
    tcga_mut = [normalize_gene_name(x) for x in load_list(args.mut_genes_file)]
    tcga_cnv = load_list(args.cnv_features_file)

    # 2) Dependency-head config.
    config_path = args.dependency_head_config or args.dependency_head_path.replace(".pt", "_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    json_dump(config, manifest_dir / "dependency_head_config.json")

    # 3) Build feature extractor.
    pathway_gene_map = load_pathway_gene_map(args.pathway_gmt, tcga_genes)
    pathway_ids = list(pathway_gene_map.keys())
    try:
        pathway_attention_bias = get_pathway_attention_bias(
            args.pathway_relation_file, pathway_ids,
            species_prefix=args.species_prefix, temperature=args.pathway_temperature,
        )
    except TypeError:
        # Compatibility with older pathway_utils without temperature argument.
        pathway_attention_bias = get_pathway_attention_bias(
            args.pathway_relation_file, pathway_ids,
            species_prefix=args.species_prefix,
        )

    omics_data_type = ["gaussian", "gaussian", "gaussian", "gaussian"]
    pretrained_net = TransformedNet(
        modal_num=4,
        modal_dim=config["modal_dim"],
        latent_dim=config["latent_dim"],
        encoder_hidden_dims=config["encoder_hidden_dims"],
        decoder_hidden_dims=config["decoder_hidden_dims"],
        omics_data_type=omics_data_type,
        kl_loss_weight=config["kl_loss_weight"],
        transformer_layers=config["transformer_layers"],
        transformer_heads=config["transformer_heads"],
        transformer_dim=config["transformer_dim"],
        use_moe=config["use_moe"],
        num_experts=config["num_experts"],
        expert_hidden_dim=config["expert_hidden_dim"],
        use_pathway_prior=config["use_pathway_prior"],
        pathway_gene_map=pathway_gene_map,
        pathway_attention_bias=pathway_attention_bias,
    )
    pretrained_net.load_state_dict(torch.load(args.pretrain_model_path, map_location="cpu"))
    pretrained_net = pretrained_net.to(device).eval()
    for p in pretrained_net.parameters():
        p.requires_grad = False

    dep_head = DependencyPredictor(
        pretrained_net,
        config["emb_dim"],
        config["fingerprint_dim"],
        config["regressor_hidden_dims"],
        config["dropout"],
    )
    dep_head.load_state_dict(torch.load(args.dependency_head_path, map_location="cpu"), strict=True)
    dep_head = dep_head.to(device).eval()
    for p in dep_head.parameters():
        p.requires_grad = False

    # 4) DepMap dataset and exact alignment.
    dataset = DepMapDataset(
        omics_dir=args.depmap_omics_dir,
        dependency_file=args.dependency_file,
        gene_fingerprints_npy=args.gene_fingerprint_npy,
        tcga_gene_list=tcga_genes,
        tcga_meth_list=tcga_meth,
        tcga_mut_list=tcga_mut,
        tcga_cnv_list=tcga_cnv,
    )
    samples = [str(x) for x in dataset.samples]
    raw_dep_genes = [normalize_gene_name(x) for x in dataset.dep_genes]

    # Mutation columns are the only requirement for a driver. A driver does NOT
    # need to be a dependency target.
    if hasattr(dataset, "mut") and hasattr(dataset.mut, "columns"):
        mut_columns = [normalize_gene_name(x) for x in dataset.mut.columns]
    else:
        mut_columns = tcga_mut[: dataset.mut_arr.shape[1]]
    mut_df = pd.DataFrame(np.asarray(dataset.mut_arr), index=samples, columns=mut_columns)
    # Collapse duplicate normalized mutation columns by max (any mutation = 1).
    if mut_df.columns.duplicated().any():
        mut_df = mut_df.T.groupby(level=0).max().T
    mut_gene_to_col = {g: i for i, g in enumerate(mut_df.columns)}

    dep_df_full = read_dependency_aligned(args.dependency_file, samples, raw_dep_genes)

    # 5) Fingerprint alignment. Targets lacking fingerprints can be excluded or zero-filled.
    fp_aligned, fp_manifest, fp_kept_genes = align_fingerprints(
        args.gene_fingerprint_npy, raw_dep_genes, tcga_genes,
        args.gene_fingerprint_genes_file, args.missing_fingerprint,
    )
    fp_manifest.to_csv(manifest_dir / "fingerprint_alignment.csv", index=False)
    # fp_aligned follows fp_kept_genes, not necessarily all dep genes.
    fp_gene_to_row = {g: i for i, g in enumerate(fp_kept_genes)}
    fingerprint_tensor_all = torch.tensor(fp_aligned, dtype=torch.float32, device=device)

    # 6) Select driver and target universes.
    if args.driver_genes.lower() == "all":
        drivers = list(mut_df.columns)
    else:
        drivers = [normalize_gene_name(x) for x in args.driver_genes.split(",") if x.strip()]
    drivers = [d for d in drivers if d in mut_df.columns]
    if args.max_drivers and args.max_drivers > 0:
        drivers = drivers[: args.max_drivers]

    if args.target_genes.lower() == "all":
        requested_targets = list(raw_dep_genes)
    else:
        requested_targets = [normalize_gene_name(x) for x in args.target_genes.split(",") if x.strip()]
    targets = [t for t in requested_targets if t in dep_df_full.columns and t in fp_gene_to_row]
    if args.max_targets and args.max_targets > 0:
        targets = targets[: args.max_targets]
    if not drivers:
        raise ValueError("No requested driver genes are present in the aligned mutation matrix.")
    if not targets:
        raise ValueError("No requested target genes remain after dependency/fingerprint alignment.")

    pd.DataFrame({"sample_id": samples}).to_csv(manifest_dir / "sample_universe.csv", index=False)
    pd.DataFrame({"driver": drivers}).to_csv(manifest_dir / "driver_universe.csv", index=False)
    pd.DataFrame({"target": targets}).to_csv(manifest_dir / "target_universe.csv", index=False)
    mut_df.to_csv(matrix_dir / "aligned_mutation_matrix.csv.gz", compression="gzip")
    dep_df_full.to_csv(matrix_dir / "aligned_observed_dependency_matrix.csv.gz", compression="gzip")
    np.save(matrix_dir / "aligned_target_fingerprints.npy", np.stack([fp_aligned[fp_gene_to_row[t]] for t in targets]))

    sample_info = load_optional_table(args.sample_info_file, args.sample_id_col)
    if sample_info is not None:
        sample_info = sample_info.reindex(samples)
        sample_info.to_csv(matrix_dir / "aligned_sample_info.csv.gz", compression="gzip")

    known_sl = build_known_sl_set(args.known_sl_pairs)

    alignment_summary = {
        "n_samples": len(samples),
        "n_dependency_genes": len(raw_dep_genes),
        "n_mutation_columns": mut_df.shape[1],
        "n_drivers_scanned": len(drivers),
        "n_targets_scanned": len(targets),
        "fingerprint_dim": int(fp_aligned.shape[1]),
        "n_targets_excluded_missing_fingerprint": int((fp_manifest["status"] == "excluded_missing_fingerprint").sum()),
    }
    json_dump(alignment_summary, manifest_dir / "alignment_summary.json")

    target_indices = [fp_gene_to_row[t] for t in targets]
    target_fingerprints_full = fingerprint_tensor_all[target_indices]

    # Helper functions bound to dataset/model.
    def get_omics_tensors(sample_idx: int) -> Dict[str, torch.Tensor]:
        return {
            "gex": torch.as_tensor(dataset.expr_arr[sample_idx], dtype=torch.float32, device=device).unsqueeze(0),
            "methy": torch.as_tensor(dataset.meth_arr[sample_idx], dtype=torch.float32, device=device).unsqueeze(0),
            "mut": torch.as_tensor(dataset.mut_arr[sample_idx], dtype=torch.float32, device=device).unsqueeze(0),
            "cna": torch.as_tensor(dataset.cnv_arr[sample_idx], dtype=torch.float32, device=device).unsqueeze(0),
        }

    # Need mapping from normalized mutation gene -> original dataset mutation position.
    # mut_df may have collapsed duplicates; for perturbation use the first matching original column.
    original_mut_cols = [normalize_gene_name(x) for x in (dataset.mut.columns if hasattr(dataset, "mut") else tcga_mut)]
    original_mut_gene_to_col = {}
    for i, g in enumerate(original_mut_cols):
        original_mut_gene_to_col.setdefault(g, i)

    def perturb_mutation(sample_omics: Dict[str, torch.Tensor], driver_gene: str, new_status: float = 1.0):
        if driver_gene not in original_mut_gene_to_col:
            raise KeyError(f"Driver {driver_gene} not in original mutation columns")
        new_omics = {k: v.clone() for k, v in sample_omics.items()}
        new_omics["mut"][0, original_mut_gene_to_col[driver_gene]] = float(new_status)
        return new_omics

    def predict_targets(sample_omics: Dict[str, torch.Tensor], target_fps: torch.Tensor) -> np.ndarray:
        preds = []
        n_total = target_fps.size(0)
        for start in range(0, n_total, args.target_batch_size):
            fps = target_fps[start:start + args.target_batch_size]
            n = fps.size(0)
            input_x = [sample_omics[k].repeat(n, 1) for k in ["gex", "methy", "mut", "cna"]]
            raw_expr = input_x[0]
            with torch.no_grad():
                y = dep_head(input_x, n, raw_expression=raw_expr, fingerprints=fps)
            preds.append(np.asarray(y.detach().cpu()).reshape(-1))
        return np.concatenate(preds)

    # Main counterfactual scan.
    pair_rows: List[Dict[str, object]] = []
    selection_rows = []
    driver_summary_rows = []
    sample_to_idx = {s: i for i, s in enumerate(samples)}

    for driver in drivers:
        status = mut_df[driver].astype(float) > args.mutation_threshold
        all_wt_ids = list(mut_df.index[~status])
        all_mut_ids = list(mut_df.index[status])
        if len(all_wt_ids) < args.min_wt_samples:
            print(f"Skip {driver}: only {len(all_wt_ids)} WT samples")
            driver_summary_rows.append({"driver": driver, "status": "skipped_low_wt", "n_wt": len(all_wt_ids), "n_mut": len(all_mut_ids)})
            continue
        selected_wt = all_wt_ids
        if args.max_samples_per_driver and len(selected_wt) > args.max_samples_per_driver:
            selected_wt = list(rng.choice(np.asarray(selected_wt), size=args.max_samples_per_driver, replace=False))
        selection_rows.extend({"driver": driver, "sample_id": sid, "selected_for_counterfactual": True} for sid in selected_wt)
        print(f"Driver {driver}: WT selected {len(selected_wt)}/{len(all_wt_ids)}, observed mutants={len(all_mut_ids)}")

        baseline_mat = np.full((len(selected_wt), len(targets)), np.nan, dtype=np.float32)
        perturbed_mat = np.full_like(baseline_mat, np.nan)
        for i, sid in enumerate(tqdm(selected_wt, desc=f"Counterfactual {driver}")):
            s_idx = sample_to_idx[sid]
            omics = get_omics_tensors(s_idx)
            base = predict_targets(omics, target_fingerprints_full)
            pert = predict_targets(perturb_mutation(omics, driver, 1.0), target_fingerprints_full)
            baseline_mat[i] = base
            perturbed_mat[i] = pert

        delta_mat = perturbed_mat - baseline_mat
        # Save sample-level data per driver. This is the canonical source for all
        # later re-analysis, including subgrouping and alternative statistics.
        long_parts = []
        for i, sid in enumerate(selected_wt):
            long_parts.append(pd.DataFrame({
                "sample_id": sid,
                "driver": driver,
                "target": targets,
                "baseline_prediction": baseline_mat[i],
                "perturbed_prediction": perturbed_mat[i],
                "delta": delta_mat[i],
                "sample_cf_sl_score": -delta_mat[i],
                "original_driver_status": 0,
                "perturbed_driver_status": 1,
            }))
        sample_long = pd.concat(long_parts, ignore_index=True)
        if sample_info is not None:
            meta = sample_info.copy()
            meta["sample_id"] = meta.index
            sample_long = sample_long.merge(meta.reset_index(drop=True), on="sample_id", how="left")
        sample_long.to_csv(sample_dir / f"counterfactual_sample_level__{safe_name(driver)}.csv.gz", index=False, compression="gzip")

        if args.save_driver_matrices:
            pd.DataFrame(baseline_mat, index=selected_wt, columns=targets).to_csv(
                matrix_dir / f"baseline_predictions__{safe_name(driver)}.csv.gz", compression="gzip")
            pd.DataFrame(perturbed_mat, index=selected_wt, columns=targets).to_csv(
                matrix_dir / f"perturbed_predictions__{safe_name(driver)}.csv.gz", compression="gzip")
            pd.DataFrame(delta_mat, index=selected_wt, columns=targets).to_csv(
                matrix_dir / f"counterfactual_delta__{safe_name(driver)}.csv.gz", compression="gzip")

        # Pair-level statistics + observed validation.
        for j, target in enumerate(targets):
            if args.exclude_self_pairs and driver == target:
                continue
            st = paired_effect_stats(delta_mat[:, j], rng, args.bootstrap_iterations)
            if not st:
                continue
            obs = observed_group_stats(dep_df_full.loc[all_mut_ids, target], dep_df_full.loc[all_wt_ids, target])
            row = {
                "driver": driver,
                "target": target,
                "n_wt_total": len(all_wt_ids),
                "n_mut_total": len(all_mut_ids),
                **st,
                **obs,
                "known_sl": int((driver, target) in known_sl) if known_sl else np.nan,
            }
            pair_rows.append(row)

        driver_summary_rows.append({
            "driver": driver,
            "status": "completed",
            "n_wt": len(all_wt_ids),
            "n_mut": len(all_mut_ids),
            "n_cf_selected": len(selected_wt),
            "n_targets": len(targets) - int(args.exclude_self_pairs and driver in targets),
        })

    if not pair_rows:
        raise RuntimeError("No driver-target pairs were produced. Check mutation prevalence and target alignment.")

    pair_df = pd.DataFrame(pair_rows)

    # Multiple-testing correction: per-driver and global, for counterfactual and observed tests.
    for pcol, stem in [
        ("cf_ttest_p", "cf_ttest"),
        ("cf_wilcoxon_p", "cf_wilcoxon"),
        ("cf_sign_p", "cf_sign"),
        ("observed_mannwhitney_p", "observed_mannwhitney"),
        ("observed_welch_p", "observed_welch"),
    ]:
        if pcol not in pair_df.columns:
            continue
        pair_df[f"{stem}_fdr_global"] = bh_fdr(pair_df[pcol])
        pair_df[f"{stem}_fdr_per_driver"] = np.nan
        for d in pair_df["driver"].unique():
            m = pair_df["driver"] == d
            pair_df.loc[m, f"{stem}_fdr_per_driver"] = bh_fdr(pair_df.loc[m, pcol])

    pair_df["direction_concordant_observed"] = np.where(
        pair_df["observed_sl_score"].notna(),
        (pair_df["cf_sl_score"] > 0) & (pair_df["observed_sl_score"] > 0),
        np.nan,
    )
    pair_df["counterfactual_significant"] = (
        (pair_df["cf_sl_score"] >= args.min_cf_sl_score)
        & (pair_df["cf_direction_fraction"] >= args.min_direction_fraction)
        & (pair_df["cf_ttest_fdr_per_driver"] <= args.fdr_alpha)
    )
    pair_df["observed_supported"] = (
        (pair_df["observed_sl_score"] > 0)
        & (pair_df["observed_mannwhitney_fdr_per_driver"] <= args.observed_fdr_alpha)
        & (pair_df["n_mutant"] >= args.min_mutant_samples)
        & (pair_df["n_wildtype"] >= args.min_wt_samples)
    )
    pair_df["high_confidence"] = pair_df["counterfactual_significant"]
    if args.require_observed_support:
        pair_df["high_confidence"] &= pair_df["observed_supported"]

    # Transparent evidence count rather than an opaque model score.
    evidence_terms = [
        pair_df["counterfactual_significant"].astype(int),
        pair_df["observed_supported"].astype(int),
        pair_df["direction_concordant_observed"].fillna(False).astype(int),
    ]
    if known_sl:
        evidence_terms.append(pair_df["known_sl"].fillna(0).astype(int))
    pair_df["evidence_count"] = sum(evidence_terms)

    pair_df = annotate_druggability(pair_df, args.druggability_file)
    pair_df = pair_df.sort_values(
        ["high_confidence", "evidence_count", "cf_sl_score", "cf_ttest_fdr_global"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    # Save ALL tested pairs, not only significant hits.
    pair_df.to_csv(pair_dir / "all_tested_driver_target_pairs.csv.gz", index=False, compression="gzip")
    pair_df[pair_df["counterfactual_significant"]].to_csv(pair_dir / "counterfactual_significant_pairs.csv", index=False)
    pair_df[pair_df["observed_supported"]].to_csv(pair_dir / "observed_supported_pairs.csv", index=False)
    pair_df[pair_df["high_confidence"]].to_csv(pair_dir / "high_confidence_sl_candidates.csv", index=False)

    pd.DataFrame(selection_rows).to_csv(manifest_dir / "counterfactual_selected_wt_samples.csv", index=False)
    pd.DataFrame(driver_summary_rows).to_csv(stats_dir / "driver_scan_summary.csv", index=False)

    # Concordance summaries.
    valid = pair_df.dropna(subset=["cf_sl_score", "observed_sl_score"])
    concordance = {
        "n_pairs_with_observed_effect": int(len(valid)),
        "pearson_cf_vs_observed": safe_corr(valid["cf_sl_score"], valid["observed_sl_score"], "pearson"),
        "spearman_cf_vs_observed": safe_corr(valid["cf_sl_score"], valid["observed_sl_score"], "spearman"),
        "direction_concordance_fraction": float(valid["direction_concordant_observed"].mean()) if len(valid) else np.nan,
        "n_counterfactual_significant": int(pair_df["counterfactual_significant"].sum()),
        "n_observed_supported": int(pair_df["observed_supported"].sum()),
        "n_high_confidence": int(pair_df["high_confidence"].sum()),
    }
    json_dump(concordance, stats_dir / "counterfactual_observed_concordance.json")

    # Known-SL recovery at K.
    if known_sl:
        known_rows = []
        ranked = pair_df.sort_values("cf_sl_score", ascending=False)
        total_known_in_universe = int(ranked["known_sl"].fillna(0).sum())
        for k in args.topk_values:
            kk = min(k, len(ranked))
            hit = int(ranked.head(kk)["known_sl"].fillna(0).sum())
            known_rows.append({
                "k": kk,
                "known_sl_hits": hit,
                "precision_at_k": hit / kk if kk else np.nan,
                "recall_at_k": hit / total_known_in_universe if total_known_in_universe else np.nan,
                "known_sl_in_tested_universe": total_known_in_universe,
            })
        pd.DataFrame(known_rows).to_csv(stats_dir / "known_sl_recovery_at_k.csv", index=False)

    # Top-pair cancer stratification and raw observed sample data.
    deep_validate_top_pairs(
        pair_df, dep_df_full, mut_df, sample_info, args.cancer_col,
        out_dir, args.top_pairs_for_deep_validation, args.min_group_per_cancer,
    )

    # Per-driver top candidates.
    top_per_driver = (
        pair_df.sort_values(["driver", "cf_sl_score"], ascending=[True, False])
        .groupby("driver", group_keys=False)
        .head(args.top_per_driver)
    )
    top_per_driver.to_csv(pair_dir / "top_candidates_per_driver.csv", index=False)

    make_plots(pair_df, out_dir, top_n=args.top_plot_n)

    final_summary = {
        **alignment_summary,
        **concordance,
        "n_all_tested_pairs": int(len(pair_df)),
        "output_directory": str(out_dir.resolve()),
    }
    json_dump(final_summary, out_dir / "run_summary.json")
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))
    print(f"Done. Full analysis saved to: {out_dir.resolve()}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Publication-oriented virtual mutation synthetic-lethality scan")
    p.add_argument("--project_root", default=None, help="Project root containing model/ and dataset/")
    p.add_argument("--gene_names_file", default="../TCGA_PanCancer_Dataset/gene_names.csv")
    p.add_argument("--meth_features_file", default="../TCGA_PanCancer_Dataset/tcga_meth_features.txt")
    p.add_argument("--mut_genes_file", default="../TCGA_PanCancer_Dataset/tcga_mut_genes.txt")
    p.add_argument("--cnv_features_file", default="../TCGA_PanCancer_Dataset/tcga_cnv_features.txt")
    p.add_argument("--depmap_omics_dir", default="../TCGA_PanCancer_Dataset/omics")
    p.add_argument("--dependency_file", default="../dataset/dependency.csv")
    p.add_argument("--gene_fingerprint_npy", default="../TCGA_PanCancer_Dataset/gene_fingerprints.npy")
    p.add_argument("--gene_fingerprint_genes_file", default=None,
                   help="One gene name per fingerprint row. Strongly recommended.")
    p.add_argument("--missing_fingerprint", choices=["exclude", "zero"], default="exclude")
    p.add_argument("--pathway_gmt", default="../TCGA_PanCancer_Dataset/Reactome_2024.gmt")
    p.add_argument("--pathway_relation_file", default="../TCGA_PanCancer_Dataset/ReactomePathwaysRelation.txt")
    p.add_argument("--species_prefix", default="R-HSA")
    p.add_argument("--pathway_temperature", type=float, default=1e-3)
    p.add_argument("--pretrain_model_path", default="../result/model/model_dict/TCGA_pancancer_pretrain_model_fold0_best.pt")
    p.add_argument("--dependency_head_path", default="../result/dependency_head.pt")
    p.add_argument("--dependency_head_config", default=None)

    p.add_argument("--sample_info_file", default=None,
                   help="Optional CSV with sample_id and cancer_type/lineage columns.")
    p.add_argument("--sample_id_col", default="sample_id")
    p.add_argument("--cancer_col", default="cancer_type")
    p.add_argument("--known_sl_pairs", default=None,
                   help="Optional CSV with driver,target or gene_a,gene_b.")
    p.add_argument("--druggability_file", default=None,
                   help="Optional CSV with gene plus druggability annotations.")

    p.add_argument("--driver_genes", default="KRAS,TP53,PTEN,BRAF,EGFR")
    p.add_argument("--target_genes", default="all")
    p.add_argument("--max_drivers", type=int, default=None)
    p.add_argument("--max_targets", type=int, default=None)
    p.add_argument("--max_samples_per_driver", type=int, default=50,
                   help="Counterfactual WT sample cap; use 0 for all WT samples.")
    p.add_argument("--min_wt_samples", type=int, default=10)
    p.add_argument("--min_mutant_samples", type=int, default=5)
    p.add_argument("--mutation_threshold", type=float, default=0.5)
    p.add_argument("--target_batch_size", type=int, default=512)
    p.add_argument("--exclude_self_pairs", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--bootstrap_iterations", type=int, default=500)
    p.add_argument("--fdr_alpha", type=float, default=0.05)
    p.add_argument("--observed_fdr_alpha", type=float, default=0.10)
    p.add_argument("--min_cf_sl_score", type=float, default=0.10)
    p.add_argument("--min_direction_fraction", type=float, default=0.60)
    p.add_argument("--require_observed_support", action=argparse.BooleanOptionalAction, default=False)

    p.add_argument("--save_driver_matrices", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--top_pairs_for_deep_validation", type=int, default=100)
    p.add_argument("--min_group_per_cancer", type=int, default=3)
    p.add_argument("--top_per_driver", type=int, default=50)
    p.add_argument("--top_plot_n", type=int, default=25)
    p.add_argument("--topk_values", type=int, nargs="+", default=[20, 50, 100, 200, 500])
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", default="../result/synthetic_lethality_scan_analysis")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
