import copy
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import TP6Config


SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def make_scaled_pipeline(estimator) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def cv_metrics_summary(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv) -> dict:
    res = cross_validate(
        pipeline, X, y, cv=cv, scoring=SCORING, return_train_score=True
    )
    return {
        "cv_train_rmse_mean": float(-np.mean(res["train_rmse"])),
        "cv_val_mae_mean": float(-np.mean(res["test_mae"])),
        "cv_val_mae_std": float(np.std(-res["test_mae"], ddof=1)),
        "cv_val_rmse_mean": float(-np.mean(res["test_rmse"])),
        "cv_val_rmse_std": float(np.std(-res["test_rmse"], ddof=1)),
        "cv_val_r2_mean": float(np.mean(res["test_r2"])),
        "cv_val_r2_std": float(np.std(res["test_r2"], ddof=1)),
    }


def fit_baselines(splits: dict) -> dict:
    X_train, y_train = splits["X_train"], splits["y_train"]
    kf = splits["kf_train"]

    mean_pipe = Pipeline([("model", DummyRegressor(strategy="mean"))])
    mean_cv = cv_metrics_summary(mean_pipe, X_train, y_train, kf)
    mean_pipe.fit(X_train, y_train)

    ols_pipe = make_scaled_pipeline(LinearRegression())
    ols_cv = cv_metrics_summary(ols_pipe, X_train, y_train, kf)
    ols_pipe.fit(X_train, y_train)

    return {
        "Constant Mean": {"pipeline": mean_pipe, "cv": mean_cv, "params": {}},
        "OLS": {"pipeline": ols_pipe, "cv": ols_cv, "params": {}},
    }


def fit_ridge_study(splits: dict, cfg: TP6Config) -> dict:
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    kf = splits["kf_train"]

    records = []
    coef_records = []
    feature_names = splits["feature_names"]

    for alpha in cfg.ridge_alphas:
        pipe = make_scaled_pipeline(Ridge(alpha=float(alpha)))
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=kf, scoring=SCORING, return_train_score=True
        )
        pipe.fit(X_train, y_train)
        pred_train = pipe.predict(X_train)
        pred_val = pipe.predict(X_val)

        records.append(
            {
                "lambda": float(alpha),
                "train_rmse": float(root_mean_squared_error(y_train, pred_train)),
                "val_rmse": float(root_mean_squared_error(y_val, pred_val)),
                "train_mae": float(mean_absolute_error(y_train, pred_train)),
                "val_mae": float(mean_absolute_error(y_val, pred_val)),
                "cv_train_rmse_mean": float(-np.mean(cv_res["train_rmse"])),
                "cv_train_rmse_std": float(np.std(-cv_res["train_rmse"], ddof=1)),
                "cv_val_rmse_mean": float(-np.mean(cv_res["test_rmse"])),
                "cv_val_rmse_std": float(np.std(-cv_res["test_rmse"], ddof=1)),
                "cv_val_mae_mean": float(-np.mean(cv_res["test_mae"])),
                "cv_val_r2_mean": float(np.mean(cv_res["test_r2"])),
            }
        )
        row_coef = {"lambda": float(alpha)}
        for fname, cval in zip(feature_names, pipe.named_steps["model"].coef_):
            row_coef[fname] = float(cval)
        coef_records.append(row_coef)

    curve_df = pd.DataFrame(records)
    coef_df = pd.DataFrame(coef_records)
    best_idx = int(curve_df["cv_val_rmse_mean"].idxmin())
    best_lambda = float(curve_df.loc[best_idx, "lambda"])

    best_pipe = make_scaled_pipeline(Ridge(alpha=best_lambda))
    best_cv = cv_metrics_summary(best_pipe, X_train, y_train, kf)
    best_pipe.fit(X_train, y_train)

    return {
        "model_entry": {
            "pipeline": best_pipe,
            "cv": best_cv,
            "params": {"lambda": best_lambda},
        },
        "curve_df": curve_df,
        "coef_df": coef_df,
        "best_lambda": best_lambda,
    }


def fit_lasso_and_elasticnet(splits: dict, cfg: TP6Config) -> dict:
    X_train, y_train = splits["X_train"], splits["y_train"]
    kf = splits["kf_train"]
    feature_names = splits["feature_names"]
    lasso_records = []
    lasso_path_rows = []
    for alpha in cfg.lasso_alphas:
        pipe = make_scaled_pipeline(
            Lasso(alpha=float(alpha), max_iter=20000, random_state=cfg.seed)
        )
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=kf, scoring=SCORING, return_train_score=True
        )
        pipe.fit(X_train, y_train)
        coefs = pipe.named_steps["model"].coef_
        lasso_records.append(
            {
                "lambda": float(alpha),
                "cv_train_rmse_mean": float(-np.mean(cv_res["train_rmse"])),
                "cv_val_rmse_mean": float(-np.mean(cv_res["test_rmse"])),
                "cv_val_rmse_std": float(np.std(-cv_res["test_rmse"], ddof=1)),
                "n_nonzero": int(np.sum(np.abs(coefs) > 1e-8)),
            }
        )
        row_c = {"lambda": float(alpha)}
        for fn, cv_val in zip(feature_names, coefs):
            row_c[fn] = float(cv_val)
        lasso_path_rows.append(row_c)

    lasso_cv_df = pd.DataFrame(lasso_records)
    lasso_path_df = pd.DataFrame(lasso_path_rows)
    best_lasso_lambda = float(
        lasso_cv_df.loc[int(lasso_cv_df["cv_val_rmse_mean"].idxmin()), "lambda"]
    )
    best_lasso_pipe = make_scaled_pipeline(
        Lasso(alpha=best_lasso_lambda, max_iter=20000, random_state=cfg.seed)
    )
    best_lasso_cv = cv_metrics_summary(best_lasso_pipe, X_train, y_train, kf)
    best_lasso_pipe.fit(X_train, y_train)
    enet_base = make_scaled_pipeline(
        ElasticNet(max_iter=20000, random_state=cfg.seed)
    )
    enet_grid = GridSearchCV(
        enet_base,
        param_grid={
            "model__alpha": [float(a) for a in cfg.enet_alphas],
            "model__l1_ratio": list(cfg.enet_l1_ratios),
        },
        scoring="neg_root_mean_squared_error",
        cv=kf,
        n_jobs=-1,
    )
    enet_grid.fit(X_train, y_train)
    best_enet_alpha = float(enet_grid.best_params_["model__alpha"])
    best_enet_l1 = float(enet_grid.best_params_["model__l1_ratio"])

    enet_path_rows = []
    for alpha in cfg.lasso_alphas:
        p = make_scaled_pipeline(
            ElasticNet(
                alpha=float(alpha),
                l1_ratio=best_enet_l1,
                max_iter=20000,
                random_state=cfg.seed,
            )
        )
        p.fit(X_train, y_train)
        row_e = {"lambda": float(alpha)}
        for fn, cv_val in zip(feature_names, p.named_steps["model"].coef_):
            row_e[fn] = float(cv_val)
        enet_path_rows.append(row_e)
    enet_path_df = pd.DataFrame(enet_path_rows)

    best_enet_pipe = make_scaled_pipeline(
        ElasticNet(
            alpha=best_enet_alpha,
            l1_ratio=best_enet_l1,
            max_iter=20000,
            random_state=cfg.seed,
        )
    )
    best_enet_cv = cv_metrics_summary(best_enet_pipe, X_train, y_train, kf)
    best_enet_pipe.fit(X_train, y_train)

    return {
        "lasso_entry": {
            "pipeline": best_lasso_pipe,
            "cv": best_lasso_cv,
            "params": {"lambda": best_lasso_lambda},
        },
        "enet_entry": {
            "pipeline": best_enet_pipe,
            "cv": best_enet_cv,
            "params": {"lambda": best_enet_alpha, "l1_ratio": best_enet_l1},
        },
        "lasso_cv_df": lasso_cv_df,
        "lasso_path_df": lasso_path_df,
        "enet_path_df": enet_path_df,
        "best_lasso_lambda": best_lasso_lambda,
        "best_enet_alpha": best_enet_alpha,
        "best_enet_l1": best_enet_l1,
    }


def fit_tree_ensembles(splits: dict, cfg: TP6Config) -> dict:
    X_train, y_train = splits["X_train"], splits["y_train"]
    kf = splits["kf_train"]
    rf_base = make_scaled_pipeline(RandomForestRegressor(random_state=cfg.seed))
    rf_search = GridSearchCV(
        rf_base,
        param_grid=cfg.rf_param_grid,
        scoring="neg_root_mean_squared_error",
        cv=kf,
        return_train_score=True,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    rf_results_df = pd.DataFrame(rf_search.cv_results_)
    best_rf_pipe = rf_search.best_estimator_
    best_rf_cv = cv_metrics_summary(best_rf_pipe, X_train, y_train, kf)
    best_rf_pipe.fit(X_train, y_train)
    gbr_base = make_scaled_pipeline(GradientBoostingRegressor(random_state=cfg.seed))
    gbr_search = GridSearchCV(
        gbr_base,
        param_grid=cfg.gbr_param_grid,
        scoring="neg_root_mean_squared_error",
        cv=kf,
        return_train_score=True,
        n_jobs=-1,
    )
    gbr_search.fit(X_train, y_train)
    gbr_results_df = pd.DataFrame(gbr_search.cv_results_)
    best_gbr_pipe = gbr_search.best_estimator_
    best_gbr_cv = cv_metrics_summary(best_gbr_pipe, X_train, y_train, kf)
    best_gbr_pipe.fit(X_train, y_train)

    clean_rf_params = {
        k.replace("model__", ""): v for k, v in rf_search.best_params_.items()
    }
    clean_gbr_params = {
        k.replace("model__", ""): v for k, v in gbr_search.best_params_.items()
    }

    return {
        "rf_entry": {
            "pipeline": best_rf_pipe,
            "cv": best_rf_cv,
            "params": clean_rf_params,
        },
        "gbr_entry": {
            "pipeline": best_gbr_pipe,
            "cv": best_gbr_cv,
            "params": clean_gbr_params,
        },
        "rf_cv_df": rf_results_df,
        "gbr_cv_df": gbr_results_df,
    }


def count_mlp_parameters(n_features: int, hidden_layers: tuple[int, ...]) -> int:
    sizes = [n_features, *hidden_layers, 1]
    total = 0
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        total += n_in * n_out + n_out
    return total


def _train_mlp_epoch_wise(
    X_train_std: np.ndarray,
    y_train_arr: np.ndarray,
    X_val_std: np.ndarray,
    y_val_arr: np.ndarray,
    hidden_layers: tuple[int, ...],
    alpha: float,
    lr: float,
    epochs: int,
    seed: int,
    batch_size: int = 32,
) -> tuple[MLPRegressor, pd.DataFrame, int]:
    rng = np.random.default_rng(seed)
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=alpha,
        learning_rate_init=lr,
        random_state=seed,
    )

    n = len(X_train_std)
    history = []
    best_val_rmse = float("inf")
    best_epoch = 1
    best_coefs = None
    best_intercepts = None

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            mlp.partial_fit(X_train_std[idx], y_train_arr[idx])

        pred_tr = mlp.predict(X_train_std)
        pred_va = mlp.predict(X_val_std)
        tr_rmse = float(root_mean_squared_error(y_train_arr, pred_tr))
        va_rmse = float(root_mean_squared_error(y_val_arr, pred_va))

        history.append(
            {
                "epoch": epoch,
                "train_rmse": tr_rmse,
                "val_rmse": va_rmse,
                "train_mse": tr_rmse ** 2,
                "val_mse": va_rmse ** 2,
                "train_r2": float(r2_score(y_train_arr, pred_tr)),
                "val_r2": float(r2_score(y_val_arr, pred_va)),
            }
        )

        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_epoch = epoch
            best_coefs = copy.deepcopy(mlp.coefs_)
            best_intercepts = copy.deepcopy(mlp.intercepts_)

    mlp.coefs_ = best_coefs
    mlp.intercepts_ = best_intercepts
    return mlp, pd.DataFrame(history), best_epoch


class PreFittedScaledMLP:

    def __init__(self, scaler: StandardScaler, mlp: MLPRegressor):
        self.scaler = scaler
        self.mlp = mlp
        self.named_steps = {"scaler": scaler, "model": mlp}

    def predict(self, X) -> np.ndarray:
        return self.mlp.predict(self.scaler.transform(X))


def fit_mlp_study(splits: dict, cfg: TP6Config) -> dict:
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    kf = splits["kf_train"]

    scaler = StandardScaler().fit(X_train)
    X_tr_std = scaler.transform(X_train)
    X_va_std = scaler.transform(X_val)
    y_tr_arr = y_train.to_numpy(dtype=float)
    y_va_arr = y_val.to_numpy(dtype=float)

    n_features = X_train.shape[1]
    small_params = count_mlp_parameters(n_features, cfg.mlp_small_hidden)
    large_params = count_mlp_parameters(n_features, cfg.mlp_large_hidden)

    small_mlp, small_hist, small_best_epoch = _train_mlp_epoch_wise(
        X_tr_std,
        y_tr_arr,
        X_va_std,
        y_va_arr,
        hidden_layers=cfg.mlp_small_hidden,
        alpha=cfg.mlp_alpha,
        lr=cfg.mlp_lr,
        epochs=cfg.mlp_epochs,
        seed=cfg.seed,
    )

    large_mlp, large_hist, large_best_epoch = _train_mlp_epoch_wise(
        X_tr_std,
        y_tr_arr,
        X_va_std,
        y_va_arr,
        hidden_layers=cfg.mlp_large_hidden,
        alpha=1e-3,
        lr=cfg.mlp_lr,
        epochs=cfg.mlp_epochs,
        seed=cfg.seed,
    )
    cv_mlp_pipe = make_scaled_pipeline(
        MLPRegressor(
            hidden_layer_sizes=cfg.mlp_small_hidden,
            activation="relu",
            solver="adam",
            alpha=cfg.mlp_alpha,
            batch_size=32,
            learning_rate_init=cfg.mlp_lr,
            max_iter=small_best_epoch,
            early_stopping=False,
            random_state=cfg.seed,
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        small_cv = cv_metrics_summary(cv_mlp_pipe, X_train, y_train, kf)

    wrapped_small = PreFittedScaledMLP(scaler, small_mlp)

    return {
        "mlp_entry": {
            "pipeline": wrapped_small,
            "cv": small_cv,
            "params": {
                "hidden_layer_sizes": cfg.mlp_small_hidden,
                "alpha": cfg.mlp_alpha,
                "lr": cfg.mlp_lr,
                "best_epoch": small_best_epoch,
                "n_trainable_params": small_params,
            },
        },
        "small_history_df": small_hist,
        "large_history_df": large_hist,
        "small_params": small_params,
        "large_params": large_params,
        "small_best_epoch": small_best_epoch,
        "large_best_epoch": large_best_epoch,
    }
