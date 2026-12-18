import json
from pathlib import Path

from config import DATA_DIR, FIGURES_DIR, TP6Config
from data_utils import (
    compute_descriptive_statistics,
    create_splits_and_cv,
    export_base_data_artifacts,
    load_diabetes_datasets,
)
from evaluation import (
    compare_linear_and_nonlinear_importance,
    compute_residual_and_influence_diagnostics,
    evaluate_all_models,
)
from models import (
    fit_baselines,
    fit_lasso_and_elasticnet,
    fit_mlp_study,
    fit_ridge_study,
    fit_tree_ensembles,
)
from plotting import (
    plot_fig01_eda,
    plot_fig02_ridge_curve,
    plot_fig03_lasso_enet_paths,
    plot_fig04_tree_tuning,
    plot_fig05_mlp_curves,
    plot_fig06_bootstrap_comparison,
    plot_fig07_predicted_vs_true,
    plot_fig08_residuals_and_influence,
    plot_fig09_importance_comparison,
)


def select_retained_model(metrics_df) -> str:
    candidates = metrics_df[metrics_df["model"] != "Constant Mean"].copy()
    best_row = candidates.sort_values("cv_val_rmse_mean", ascending=True).iloc[0]
    return str(best_row["model"])


def run_pipeline() -> None:
    cfg = TP6Config()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("TP6: Medical Regression - Diabetes Progression")
    print(f"Seed: {cfg.seed} | Data dir: {DATA_DIR} | Figures dir: {FIGURES_DIR}")
    df_scaled, df_unscaled = load_diabetes_datasets()
    stats_scaled = compute_descriptive_statistics(df_scaled)
    stats_unscaled = compute_descriptive_statistics(df_unscaled)
    splits = create_splits_and_cv(df_unscaled, cfg)
    export_base_data_artifacts(
        df_scaled, df_unscaled, stats_scaled, stats_unscaled, splits, DATA_DIR
    )
    print(
        f"Splits created -> Train: {len(splits['X_train'])}, "
        f"Val: {len(splits['X_val'])}, Test (untouched): {len(splits['X_test'])}"
    )
    baselines = fit_baselines(splits)

    ridge_study = fit_ridge_study(splits, cfg)
    ridge_study["curve_df"].to_csv(DATA_DIR / "q5_ridge_lambda_curve.csv", index=False)
    ridge_study["coef_df"].to_csv(DATA_DIR / "q5_ridge_coef_paths.csv", index=False)
    lasso_enet = fit_lasso_and_elasticnet(splits, cfg)
    lasso_enet["lasso_cv_df"].to_csv(DATA_DIR / "q6_lasso_lambda_curve.csv", index=False)
    lasso_enet["lasso_path_df"].to_csv(DATA_DIR / "q6_lasso_coef_paths.csv", index=False)
    lasso_enet["enet_path_df"].to_csv(DATA_DIR / "q6_elasticnet_coef_paths.csv", index=False)
    tree_study = fit_tree_ensembles(splits, cfg)
    tree_study["rf_cv_df"].to_csv(DATA_DIR / "q7_random_forest_cv_grid.csv", index=False)
    tree_study["gbr_cv_df"].to_csv(DATA_DIR / "q7_gradient_boosting_cv_grid.csv", index=False)
    mlp_study = fit_mlp_study(splits, cfg)
    mlp_study["small_history_df"].to_csv(DATA_DIR / "q8_mlp_small_learning_curve.csv", index=False)
    mlp_study["large_history_df"].to_csv(DATA_DIR / "q8_mlp_large_learning_curve.csv", index=False)
    all_models = {
        "Constant Mean": baselines["Constant Mean"],
        "OLS": baselines["OLS"],
        "Ridge": ridge_study["model_entry"],
        "Lasso": lasso_enet["lasso_entry"],
        "Elastic Net": lasso_enet["enet_entry"],
        "Random Forest": tree_study["rf_entry"],
        "Gradient Boosting": tree_study["gbr_entry"],
        "Small MLP (16,)": mlp_study["mlp_entry"],
    }
    metrics_df = evaluate_all_models(all_models, splits, cfg)
    metrics_df.to_csv(DATA_DIR / "q9_model_comparison_metrics.csv", index=False)
    retained_name = select_retained_model(metrics_df)
    print(f"Retained final model (selected strictly on 5-fold CV RMSE): {retained_name}")
    test_diag, train_diag = compute_residual_and_influence_diagnostics(
        all_models[retained_name]["pipeline"],
        all_models["OLS"]["pipeline"],
        splits,
    )
    test_diag.to_csv(DATA_DIR / "q10_q11_test_predictions_and_residuals.csv", index_label="patient_id")
    train_diag.to_csv(DATA_DIR / "q11_train_influence_diagnostics.csv", index_label="patient_id")
    imp_df = compare_linear_and_nonlinear_importance(all_models, splits, cfg)
    imp_df.to_csv(DATA_DIR / "q12_feature_importance_comparison.csv", index=False)
    manifest = {
        "seed": cfg.seed,
        "n_total": int(len(df_unscaled)),
        "n_train": int(len(splits["X_train"])),
        "n_val": int(len(splits["X_val"])),
        "n_test": int(len(splits["X_test"])),
        "cv_folds": cfg.cv_folds,
        "bootstrap_iterations": cfg.bootstrap_iterations,
        "retained_model_by_cv": retained_name,
        "ridge_best_lambda": ridge_study["best_lambda"],
        "lasso_best_lambda": lasso_enet["best_lasso_lambda"],
        "elasticnet_best_params": {
            "lambda": lasso_enet["best_enet_alpha"],
            "l1_ratio": lasso_enet["best_enet_l1"],
        },
        "random_forest_best_params": tree_study["rf_entry"]["params"],
        "gradient_boosting_best_params": tree_study["gbr_entry"]["params"],
        "mlp_small_params": {
            "hidden_layers": list(cfg.mlp_small_hidden),
            "trainable_parameters": mlp_study["small_params"],
            "best_val_epoch": mlp_study["small_best_epoch"],
        },
        "mlp_large_params": {
            "hidden_layers": list(cfg.mlp_large_hidden),
            "trainable_parameters": mlp_study["large_params"],
            "best_val_epoch": mlp_study["large_best_epoch"],
        },
    }
    (DATA_DIR / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    plot_fig01_eda(df_unscaled, splits, FIGURES_DIR)
    plot_fig02_ridge_curve(ridge_study, len(splits["X_val"]), FIGURES_DIR)
    plot_fig03_lasso_enet_paths(lasso_enet, splits["feature_names"], FIGURES_DIR)
    plot_fig04_tree_tuning(tree_study, FIGURES_DIR)
    plot_fig05_mlp_curves(mlp_study, len(splits["X_train"]), FIGURES_DIR)
    plot_fig06_bootstrap_comparison(metrics_df, retained_name, FIGURES_DIR)
    plot_fig07_predicted_vs_true(
        all_models[retained_name]["pipeline"], retained_name, splits, test_diag, FIGURES_DIR
    )
    plot_fig08_residuals_and_influence(test_diag, train_diag, retained_name, FIGURES_DIR)
    plot_fig09_importance_comparison(imp_df, FIGURES_DIR)

    print("\n=== Summary Table (Validation & Untouched Test Set) ===")
    cols_show = [
        "model",
        "cv_val_rmse_mean",
        "val_rmse",
        "val_r2",
        "test_mae",
        "test_rmse",
        "test_rmse_ci_low",
        "test_rmse_ci_high",
        "test_r2",
    ]
    print(metrics_df[cols_show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nAll data tables exported to data/ and 9 figures saved to figures/.")


if __name__ == "__main__":
    run_pipeline()
