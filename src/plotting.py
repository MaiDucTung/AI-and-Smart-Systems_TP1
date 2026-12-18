from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PALETTE = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def plot_fig01_eda(df_unscaled: pd.DataFrame, splits: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    ax = axes[0]
    y_all = df_unscaled["target"].to_numpy()
    bins = np.linspace(y_all.min(), y_all.max(), 18)
    ax.hist(
        splits["y_train"], bins=bins, alpha=0.55, label=f"Train (n={len(splits['y_train'])})", color="#1f77b4", edgecolor="white"
    )
    ax.hist(
        splits["y_val"], bins=bins, alpha=0.65, label=f"Validation (n={len(splits['y_val'])})", color="#ff7f0e", edgecolor="white"
    )
    ax.hist(
        splits["y_test"], bins=bins, alpha=0.65, label=f"Test (n={len(splits['y_test'])})", color="#2ca02c", edgecolor="white"
    )
    ax.axvline(np.mean(y_all), color="#d62728", linestyle="--", linewidth=1.4, label=f"Mean = {np.mean(y_all):.1f}")
    ax.axvline(np.median(y_all), color="#111111", linestyle=":", linewidth=1.4, label=f"Median = {np.median(y_all):.1f}")
    ax.set_title("(a) Target Distribution Across Stratified Splits")
    ax.set_xlabel("Diabetes Progression 1 Year After Baseline (y)")
    ax.set_ylabel("Patient Count")
    ax.legend(frameon=True, loc="upper right")
    ax2 = axes[1]
    corr = df_unscaled.corr()
    cols = list(corr.columns)
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)
    im = ax2.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax2.set_xticks(range(len(cols)))
    ax2.set_yticks(range(len(cols)))
    ax2.set_xticklabels(cols, rotation=35, ha="right")
    ax2.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.iloc[i, j]
            text_color = "white" if abs(val) >= 0.55 else "black"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=text_color)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Pearson r")
    ax2.set_title("(b) Correlation Matrix (Highlighting Lipid Collinearity s1-s5)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig01_eda_distributions_correlations.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig02_ridge_curve(ridge_study: dict, n_val: int, out_dir: Path) -> None:
    """Fig 2: Ridge training and validation error vs logarithmic lambda (Q5)."""
    df = ridge_study["curve_df"]
    best_lam = ridge_study["best_lambda"]

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    lam = df["lambda"].to_numpy()
    cv_tr = df["cv_train_rmse_mean"].to_numpy()
    cv_va = df["cv_val_rmse_mean"].to_numpy()
    cv_sd = df["cv_val_rmse_std"].to_numpy()
    ho_va = df["val_rmse"].to_numpy()

    ax.plot(lam, cv_tr, color="#1f77b4", linewidth=2.0, label="5-Fold CV Training RMSE")
    ax.plot(lam, cv_va, color="#d62728", linewidth=2.2, label="5-Fold CV Validation RMSE (mean)")
    ax.fill_between(lam, cv_va - cv_sd, cv_va + cv_sd, color="#d62728", alpha=0.14, label="5-Fold CV Validation ± 1 SD")
    ax.plot(lam, ho_va, color="#2ca02c", linestyle="--", linewidth=1.8, label=f"Hold-out Validation RMSE (n={n_val})")
    ax.axvline(best_lam, color="#111111", linestyle=":", linewidth=1.6, label=f"Selected λ* = {best_lam:.2f} (CV min)")

    ax.set_xscale("log")
    ax.set_xlabel("Regularization Strength λ (log scale)")
    ax.set_ylabel("Root Mean Squared Error (RMSE)")
    ax.set_title("Q5: Ridge Regression Bias-Variance Trade-off Across λ")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig02_ridge_validation_curve.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig03_lasso_enet_paths(lasso_enet: dict, feature_names: list[str], out_dir: Path) -> None:
    """Fig 3: Lasso and Elastic Net coefficient paths vs lambda (Q6)."""
    lasso_path = lasso_enet["lasso_path_df"]
    enet_path = lasso_enet["enet_path_df"]
    best_lasso = lasso_enet["best_lasso_lambda"]
    best_enet_a = lasso_enet["best_enet_alpha"]
    best_enet_l1 = lasso_enet["best_enet_l1"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)

    for idx_ax, (ax, path_df, best_a, title) in enumerate(
        [
            (
                axes[0],
                lasso_path,
                best_lasso,
                f"(a) Lasso Coefficient Paths (Selected λ* = {best_lasso:.3f})",
            ),
            (
                axes[1],
                enet_path,
                best_enet_a,
                f"(b) Elastic Net Paths (l1_ratio = {best_enet_l1:.2f}, λ* = {best_enet_a:.3f})",
            ),
        ]
    ):
        lam = path_df["lambda"].to_numpy()
        for i, fname in enumerate(feature_names):
            lw = 2.2 if fname in {"bmi", "s5", "bp", "s1", "s2", "s3", "sex"} else 1.2
            ls = "-" if i < 7 else "--"
            ax.plot(lam, path_df[fname].to_numpy(), label=fname, color=PALETTE[i % len(PALETTE)], linewidth=lw, linestyle=ls)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.axvline(best_a, color="#111111", linestyle=":", linewidth=1.7, label=f"CV λ* = {best_a:.3f}")
        ax.set_xscale("log")
        ax.set_xlabel("Regularization Strength λ (log scale)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.4)

    axes[0].set_ylabel("Standardized Regression Coefficient β_j")
    axes[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True, title="Predictor")

    fig.tight_layout()
    fig.savefig(out_dir / "fig03_lasso_elasticnet_paths.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig04_tree_tuning(tree_study: dict, out_dir: Path) -> None:
    """Fig 4: Hyperparameter tuning surfaces for Random Forest & Gradient Boosting (Q7)."""
    rf_df = tree_study["rf_cv_df"].copy()
    gbr_df = tree_study["gbr_cv_df"].copy()
    rf_best = tree_study["rf_entry"]["params"]
    gbr_best = tree_study["gbr_entry"]["params"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))
    ax1 = axes[0]
    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(True)
    sub_rf = rf_df[rf_df["param_model__max_features"] == rf_best["max_features"]].copy()
    sub_rf["depth_label"] = sub_rf["param_model__max_depth"].apply(lambda x: "None" if x is None or pd.isna(x) else str(int(x)))
    sub_rf["cv_rmse"] = -sub_rf["mean_test_score"]
    depth_order = ["2", "3", "4", "5", "6", "8", "None"]
    piv_rf = sub_rf.pivot(index="depth_label", columns="param_model__min_samples_leaf", values="cv_rmse").loc[depth_order]

    im1 = ax1.imshow(piv_rf.to_numpy(), cmap="YlGnBu", aspect="auto")
    ax1.set_xticks(range(len(piv_rf.columns)))
    ax1.set_xticklabels([str(c) for c in piv_rf.columns])
    ax1.set_yticks(range(len(piv_rf.index)))
    ax1.set_yticklabels(list(piv_rf.index))
    for i in range(piv_rf.shape[0]):
        for j in range(piv_rf.shape[1]):
            val = piv_rf.iloc[i, j]
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.0, color="black" if val < piv_rf.to_numpy().mean() else "white")
    ax1.set_xlabel("min_samples_leaf")
    ax1.set_ylabel("max_depth")
    ax1.set_title(f"(a) Random Forest 5-Fold CV RMSE (max_features={rf_best['max_features']})")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="CV RMSE")
    ax2 = axes[1]
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)
    sub_gbr = gbr_df[
        (gbr_df["param_model__n_estimators"] == gbr_best["n_estimators"])
        & (gbr_df["param_model__min_samples_leaf"] == gbr_best["min_samples_leaf"])
    ].copy()
    sub_gbr["cv_rmse"] = -sub_gbr["mean_test_score"]
    piv_gbr = sub_gbr.pivot(index="param_model__max_depth", columns="param_model__learning_rate", values="cv_rmse")

    im2 = ax2.imshow(piv_gbr.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(piv_gbr.columns)))
    ax2.set_xticklabels([str(c) for c in piv_gbr.columns])
    ax2.set_yticks(range(len(piv_gbr.index)))
    ax2.set_yticklabels([str(r) for r in piv_gbr.index])
    for i in range(piv_gbr.shape[0]):
        for j in range(piv_gbr.shape[1]):
            val = piv_gbr.iloc[i, j]
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.5, color="black" if val < piv_gbr.to_numpy().mean() else "white")
    ax2.set_xlabel("learning_rate")
    ax2.set_ylabel("max_depth")
    ax2.set_title(
        f"(b) Gradient Boosting CV RMSE (n_est={gbr_best['n_estimators']}, min_leaf={gbr_best['min_samples_leaf']})"
    )
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="CV RMSE")

    fig.tight_layout()
    fig.savefig(out_dir / "fig04_tree_complexity_tuning.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig05_mlp_curves(mlp_study: dict, n_train: int, out_dir: Path) -> None:
    """Fig 5: Epoch-by-epoch learning curves for Small vs Overparameterized MLP (Q8)."""
    s_df = mlp_study["small_history_df"]
    l_df = mlp_study["large_history_df"]
    s_params = mlp_study["small_params"]
    l_params = mlp_study["large_params"]
    s_best = mlp_study["small_best_epoch"]
    l_best = mlp_study["large_best_epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True)

    ax1 = axes[0]
    ax1.plot(s_df["epoch"], s_df["train_rmse"], label="Training RMSE", color="#1f77b4", linewidth=2.0)
    ax1.plot(s_df["epoch"], s_df["val_rmse"], label="Validation RMSE", color="#d62728", linewidth=2.0)
    ax1.axvline(s_best, color="#111111", linestyle=":", linewidth=1.5, label=f"Best Val Epoch = {s_best}")
    ax1.set_title(f"(a) Deliberately Small MLP (16,) — {s_params} params ({s_params/n_train:.2f}× n_train)")
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("RMSE")
    ax1.set_ylim(25, 165)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(frameon=True, loc="upper right")

    ax2 = axes[1]
    ax2.plot(l_df["epoch"], l_df["train_rmse"], label="Training RMSE (memorization)", color="#1f77b4", linewidth=2.0)
    ax2.plot(l_df["epoch"], l_df["val_rmse"], label="Validation RMSE (overfitting)", color="#d62728", linewidth=2.0)
    ax2.axvline(l_best, color="#111111", linestyle=":", linewidth=1.5, label=f"Best Val Epoch = {l_best}")
    ax2.set_title(f"(b) Overparameterized MLP (64, 32) — {l_params} params ({l_params/n_train:.2f}× n_train)")
    ax2.set_xlabel("Training Epoch")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig05_mlp_learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig06_bootstrap_comparison(metrics_df: pd.DataFrame, retained_name: str, out_dir: Path) -> None:
    """Fig 6: Test-set MAE, RMSE, and R^2 with 95% bootstrap confidence intervals (Q9)."""
    df = metrics_df.copy()
    y_pos = np.arange(len(df))
    colors = ["#2ca02c" if m == retained_name else "#1f77b4" for m in df["model"]]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), sharey=True)

    specs = [
        ("test_rmse", "test_rmse_ci_low", "test_rmse_ci_high", "(a) Test RMSE (Lower is Better)", "RMSE"),
        ("test_mae", "test_mae_ci_low", "test_mae_ci_high", "(b) Test MAE (Lower is Better)", "MAE"),
        ("test_r2", "test_r2_ci_low", "test_r2_ci_high", "(c) Test R² (Higher is Better)", "R² Score"),
    ]

    for ax, (col, lo, hi, title, xlabel) in zip(axes, specs):
        vals = df[col].to_numpy()
        err_low = vals - df[lo].to_numpy()
        err_high = df[hi].to_numpy() - vals
        for i in range(len(df)):
            ax.errorbar(
                vals[i],
                y_pos[i],
                xerr=[[err_low[i]], [err_high[i]]],
                fmt="o",
                color=colors[i],
                ecolor=colors[i],
                elinewidth=2.0,
                capsize=4,
                markersize=7,
            )
            ax.text(vals[i], y_pos[i] - 0.27, f"{vals[i]:.2f}", ha="center", va="top", fontsize=8.0)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="x", linestyle=":", alpha=0.45)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(list(df["model"]))
    axes[0].invert_yaxis()

    fig.suptitle("Q9: Untouched Test-Set Performance with 95% Bootstrap Confidence Intervals (B = 2,000)", y=1.02, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig06_model_comparison_bootstrap.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig07_predicted_vs_true(
    final_pipe, retained_name: str, splits: dict, test_diag: pd.DataFrame, out_dir: Path
) -> None:
    """Fig 7: Scatter plot of predicted vs true disease progression on Validation and Test (Q10)."""
    y_val = splits["y_val"].to_numpy(dtype=float)
    p_val = final_pipe.predict(splits["X_val"])
    y_test = splits["y_test"].to_numpy(dtype=float)
    p_test = final_pipe.predict(splits["X_test"])

    rmse_test = float(np.sqrt(np.mean((y_test - p_test) ** 2)))
    slope, intercept, r_val, _, _ = stats.linregress(y_test, p_test)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharex=True, sharey=True)
    lims = [20, 360]
    grid_x = np.linspace(lims[0], lims[1], 100)
    ax1 = axes[0]
    ax1.fill_between(grid_x, grid_x - rmse_test, grid_x + rmse_test, color="#2ca02c", alpha=0.11, label=f"±1 Test RMSE ({rmse_test:.1f})")
    ax1.plot(grid_x, grid_x, color="#111111", linestyle="--", linewidth=1.6, label="Identity Line (ŷ = y)")
    ax1.plot(grid_x, intercept + slope * grid_x, color="#d62728", linewidth=1.7, label=f"Calibration Fit (ŷ = {slope:.2f}y + {intercept:.1f})")
    ax1.scatter(y_test, p_test, color="#1f77b4", alpha=0.80, edgecolors="white", s=48, label=f"Test Patients (n={len(y_test)})")
    for pid, row in test_diag.head(3).iterrows():
        ax1.annotate(
            f"ID {pid}\n(e={row['residual']:+.0f})",
            xy=(row["y_true"], row["y_pred"]),
            xytext=(8, -12 if row["residual"] > 0 else 10),
            textcoords="offset points",
            fontsize=7.8,
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.8},
        )

    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("True Disease Progression (y)")
    ax1.set_ylabel("Predicted Disease Progression (ŷ)")
    ax1.set_title(f"(a) Untouched Test Set — {retained_name} (r = {r_val:.3f})")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(frameon=True, loc="upper left")
    ax2 = axes[1]
    slope_v, int_v, r_v, _, _ = stats.linregress(y_val, p_val)
    ax2.plot(grid_x, grid_x, color="#111111", linestyle="--", linewidth=1.6, label="Identity Line (ŷ = y)")
    ax2.plot(grid_x, int_v + slope_v * grid_x, color="#ff7f0e", linewidth=1.7, label=f"Calibration Fit (ŷ = {slope_v:.2f}y + {int_v:.1f})")
    ax2.scatter(y_val, p_val, color="#9467bd", alpha=0.80, edgecolors="white", s=48, label=f"Validation Patients (n={len(y_val)})")
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("True Disease Progression (y)")
    ax2.set_title(f"(b) Hold-out Validation Set — {retained_name} (r = {r_v:.3f})")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig07_predicted_vs_true.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig08_residuals_and_influence(
    test_diag: pd.DataFrame, train_diag: pd.DataFrame, retained_name: str, out_dir: Path
) -> None:
    """Fig 8: Residual vs predicted, residual distribution, and Cook's distance influence plot (Q11)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
    ax1 = axes[0]
    yp = test_diag["y_pred"].to_numpy()
    res = test_diag["residual"].to_numpy()
    sd_res = float(np.std(res, ddof=1))
    ax1.axhline(0.0, color="#111111", linestyle="--", linewidth=1.4)
    ax1.axhline(2.0 * sd_res, color="#d62728", linestyle=":", linewidth=1.2, label=f"±2 SD (±{2*sd_res:.1f})")
    ax1.axhline(-2.0 * sd_res, color="#d62728", linestyle=":", linewidth=1.2)
    ax1.scatter(yp, res, color="#1f77b4", alpha=0.8, edgecolors="white", s=46)
    for pid, row in test_diag.head(3).iterrows():
        y_off = -11 if row["residual"] > 90 else 4
        ax1.annotate(f"ID {pid}", (row["y_pred"], row["residual"]), xytext=(5, y_off), textcoords="offset points", fontsize=7.8)
    ax1.set_ylim(-140, 145)
    ax1.set_xlabel("Predicted Progression (ŷ)")
    ax1.set_ylabel("Residual (e = y - ŷ)")
    ax1.set_title(f"(a) Test Residuals vs. Predicted ({retained_name})")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(frameon=True, loc="upper right")
    ax2 = axes[1]
    ax2.hist(res, bins=14, density=True, alpha=0.65, color="#1f77b4", edgecolor="white", label="Test Residuals")
    xr = np.linspace(res.min() - 15, res.max() + 15, 150)
    ax2.plot(xr, stats.norm.pdf(xr, loc=np.mean(res), scale=sd_res), color="#d62728", linewidth=2.0, label="Normal PDF")
    ax2.axvline(0.0, color="#111111", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Residual (e = y - ŷ)")
    ax2.set_ylabel("Density")
    ax2.set_title("(b) Test Residual Distribution")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(frameon=True, loc="upper right")
    ax3 = axes[2]
    n_tr = len(train_diag)
    p = 11
    lev = train_diag["leverage_hii"].to_numpy()
    stud = train_diag["studentized_resid_ols"].to_numpy()
    cooks = train_diag["cooks_distance"].to_numpy()
    sizes = 30 + 2600 * cooks

    sc = ax3.scatter(lev, stud, s=sizes, c=cooks, cmap="viridis", alpha=0.78, edgecolors="black", linewidths=0.5)
    ax3.axhline(0.0, color="#111111", linewidth=0.9)
    ax3.axhline(2.0, color="#d62728", linestyle=":", linewidth=1.1)
    ax3.axhline(-2.0, color="#d62728", linestyle=":", linewidth=1.1)
    ax3.axvline(2.0 * p / n_tr, color="#ff7f0e", linestyle="--", linewidth=1.3, label=f"2p/n = {2*p/n_tr:.3f}")
    for pid, row in train_diag.head(4).iterrows():
        x_off = -56 if row["leverage_hii"] > 0.16 else 5
        y_off = 10 if row["leverage_hii"] > 0.16 else 4
        ax3.annotate(
            f"ID {pid}\n(D={row['cooks_distance']:.3f})",
            (row["leverage_hii"], row["studentized_resid_ols"]),
            xytext=(x_off, y_off),
            textcoords="offset points",
            fontsize=7.3,
        )
    ax3.set_xlim(0.0, max(lev) + 0.025)
    fig.colorbar(sc, ax=ax3, fraction=0.046, pad=0.04, label="Cook's D")
    ax3.set_xlabel("Hat-Matrix Leverage (h_ii)")
    ax3.set_ylabel("Studentized Residual")
    ax3.set_title("(c) Training Influence Diagnostics (Bubble ~ Cook's D)")
    ax3.grid(True, linestyle=":", alpha=0.4)
    ax3.legend(frameon=True, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig08_residual_and_influence_analysis.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig09_importance_comparison(imp_df: pd.DataFrame, out_dir: Path) -> None:
    """Fig 9: Linear standardized coefficients vs nonlinear permutation importance (Q12)."""
    df = imp_df.copy()
    features = list(df["feature"])
    y_pos = np.arange(len(features))
    h = 0.20

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    ax1 = axes[0]
    ax1.barh(y_pos - 1.5 * h, df["coef_ols"], height=h, label="OLS (unpenalized)", color="#7f7f7f")
    ax1.barh(y_pos - 0.5 * h, df["coef_ridge"], height=h, label="Ridge", color="#1f77b4")
    ax1.barh(y_pos + 0.5 * h, df["coef_lasso"], height=h, label="Lasso", color="#d62728")
    ax1.barh(y_pos + 1.5 * h, df["coef_elastic_net"], height=h, label="Elastic Net", color="#2ca02c")
    ax1.axvline(0.0, color="black", linewidth=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(features)
    ax1.invert_yaxis()
    ax1.set_xlabel("Standardized Coefficient β_j (Target Units per +1 SD)")
    ax1.set_title("(a) Linear Models: Collinearity Distortion in OLS vs. Shrinkage")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax1.legend(frameon=True, loc="lower right")
    ax2 = axes[1]
    h2 = 0.34
    ax2.barh(
        y_pos - h2 / 2,
        df["perm_rmse_test_rf_mean"],
        xerr=df["perm_rmse_test_rf_std"],
        height=h2,
        label="Random Forest",
        color="#ff7f0e",
        alpha=0.88,
        capsize=3,
    )
    ax2.barh(
        y_pos + h2 / 2,
        df["perm_rmse_test_gbr_mean"],
        xerr=df["perm_rmse_test_gbr_std"],
        height=h2,
        label="Gradient Boosting",
        color="#9467bd",
        alpha=0.88,
        capsize=3,
    )
    ax2.axvline(0.0, color="black", linewidth=0.9)
    ax2.set_xlabel("Permutation Importance: Increase in Test RMSE When Shuffled (±1 SD)")
    ax2.set_title("(b) Nonlinear Tree Ensembles: Permutation Importance")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax2.legend(frameon=True, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig09_feature_importance_comparison.png", bbox_inches="tight")
    plt.close(fig)
