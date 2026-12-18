import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from config import TP6Config


def bootstrap_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:

    rng = np.random.default_rng(seed)
    n = len(y_true)
    maes = np.empty(n_boot, dtype=float)
    rmses = np.empty(n_boot, dtype=float)
    r2s = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        maes[b] = mean_absolute_error(yt, yp)
        rmses[b] = root_mean_squared_error(yt, yp)
        r2s[b] = r2_score(yt, yp)

    alpha_low = (1.0 - ci) / 2.0 * 100.0
    alpha_high = (1.0 + ci) / 2.0 * 100.0

    return {
        "mae_ci_low": float(np.percentile(maes, alpha_low)),
        "mae_ci_high": float(np.percentile(maes, alpha_high)),
        "rmse_ci_low": float(np.percentile(rmses, alpha_low)),
        "rmse_ci_high": float(np.percentile(rmses, alpha_high)),
        "r2_ci_low": float(np.percentile(r2s, alpha_low)),
        "r2_ci_high": float(np.percentile(r2s, alpha_high)),
    }


def evaluate_all_models(models_dict: dict, splits: dict, cfg: TP6Config) -> pd.DataFrame:
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    y_test_arr = y_test.to_numpy(dtype=float)

    rows = []
    for name, info in models_dict.items():
        pipe = info["pipeline"]
        cv_info = info["cv"]

        pred_train = pipe.predict(X_train)
        pred_val = pipe.predict(X_val)
        pred_test = pipe.predict(X_test)

        boot = bootstrap_regression_metrics(
            y_test_arr,
            np.asarray(pred_test, dtype=float),
            n_boot=cfg.bootstrap_iterations,
            ci=cfg.bootstrap_ci,
            seed=cfg.seed,
        )

        rows.append(
            {
                "model": name,
                "hyperparameters": str(info["params"]),
                "train_mae": float(mean_absolute_error(y_train, pred_train)),
                "train_rmse": float(root_mean_squared_error(y_train, pred_train)),
                "train_r2": float(r2_score(y_train, pred_train)),
                "cv_val_mae_mean": cv_info["cv_val_mae_mean"],
                "cv_val_rmse_mean": cv_info["cv_val_rmse_mean"],
                "cv_val_rmse_std": cv_info["cv_val_rmse_std"],
                "cv_val_r2_mean": cv_info["cv_val_r2_mean"],
                "val_mae": float(mean_absolute_error(y_val, pred_val)),
                "val_rmse": float(root_mean_squared_error(y_val, pred_val)),
                "val_r2": float(r2_score(y_val, pred_val)),
                "test_mae": float(mean_absolute_error(y_test, pred_test)),
                "test_mae_ci_low": boot["mae_ci_low"],
                "test_mae_ci_high": boot["mae_ci_high"],
                "test_rmse": float(root_mean_squared_error(y_test, pred_test)),
                "test_rmse_ci_low": boot["rmse_ci_low"],
                "test_rmse_ci_high": boot["rmse_ci_high"],
                "test_r2": float(r2_score(y_test, pred_test)),
                "test_r2_ci_low": boot["r2_ci_low"],
                "test_r2_ci_high": boot["r2_ci_high"],
            }
        )

    return pd.DataFrame(rows)


def compute_residual_and_influence_diagnostics(
    final_pipeline, ols_pipeline, splits: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    y_test_pred = final_pipeline.predict(X_test)
    test_resid = y_test.to_numpy(dtype=float) - y_test_pred
    resid_sd = float(np.std(test_resid, ddof=1))

    test_diag = X_test.copy()
    test_diag["y_true"] = y_test
    test_diag["y_pred"] = y_test_pred
    test_diag["residual"] = test_resid
    test_diag["abs_residual"] = np.abs(test_resid)
    test_diag["std_residual"] = test_resid / resid_sd
    test_diag = test_diag.sort_values("abs_residual", ascending=False)

    scaler = ols_pipeline.named_steps["scaler"]
    Z_train = scaler.transform(X_train)
    n, p_no_int = Z_train.shape
    p = p_no_int + 1
    X_design = np.column_stack([np.ones(n), Z_train])

    xtx_inv = np.linalg.pinv(X_design.T @ X_design)
    leverage = np.einsum("ij,jk,ik->i", X_design, xtx_inv, X_design)

    y_tr_pred_ols = ols_pipeline.predict(X_train)
    e_ols = y_train.to_numpy(dtype=float) - y_tr_pred_ols
    mse_ols = float(np.sum(e_ols ** 2) / (n - p))

    denom = np.maximum(1.0 - leverage, 1e-8)
    studentized_resid = e_ols / np.sqrt(mse_ols * denom)
    cooks_d = (e_ols ** 2 / (p * mse_ols)) * (leverage / (denom ** 2))
    y_tr_pred_final = final_pipeline.predict(X_train)
    e_final = y_train.to_numpy(dtype=float) - y_tr_pred_final

    train_diag = X_train.copy()
    train_diag["y_true"] = y_train
    train_diag["y_pred_final"] = y_tr_pred_final
    train_diag["residual_final"] = e_final
    train_diag["abs_residual_final"] = np.abs(e_final)
    train_diag["leverage_hii"] = leverage
    train_diag["studentized_resid_ols"] = studentized_resid
    train_diag["cooks_distance"] = cooks_d
    train_diag["high_cooks_flag"] = cooks_d > (4.0 / n)
    train_diag["high_leverage_flag"] = leverage > (2.0 * p / n)
    train_diag = train_diag.sort_values("cooks_distance", ascending=False)

    return test_diag, train_diag


def compare_linear_and_nonlinear_importance(
    models_dict: dict, splits: dict, cfg: TP6Config
) -> pd.DataFrame:
    """
    Q12: Compare standardized linear coefficients (OLS, Ridge, Lasso, Elastic Net)
    with permutation importance (decrease in R^2 and increase in RMSE) from
    Random Forest and Gradient Boosting on the validation/test data.
    """
    feature_names = splits["feature_names"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    df_imp = pd.DataFrame({"feature": feature_names})

    for lin_name in ["OLS", "Ridge", "Lasso", "Elastic Net"]:
        coefs = models_dict[lin_name]["pipeline"].named_steps["model"].coef_
        df_imp[f"coef_{lin_name.lower().replace(' ', '_')}"] = coefs

    for tree_name, short in [("Random Forest", "rf"), ("Gradient Boosting", "gbr")]:
        pipe = models_dict[tree_name]["pipeline"]
        perm_val = permutation_importance(
            pipe,
            X_val,
            y_val,
            scoring="neg_root_mean_squared_error",
            n_repeats=cfg.permutation_repeats,
            random_state=cfg.seed,
        )
        perm_test = permutation_importance(
            pipe,
            X_test,
            y_test,
            scoring="neg_root_mean_squared_error",
            n_repeats=cfg.permutation_repeats,
            random_state=cfg.seed,
        )
        df_imp[f"perm_rmse_val_{short}_mean"] = perm_val.importances_mean
        df_imp[f"perm_rmse_val_{short}_std"] = perm_val.importances_std
        df_imp[f"perm_rmse_test_{short}_mean"] = perm_test.importances_mean
        df_imp[f"perm_rmse_test_{short}_std"] = perm_test.importances_std

    df_imp = df_imp.sort_values(
        "coef_ridge", key=lambda s: np.abs(s), ascending=False
    ).reset_index(drop=True)
    return df_imp
