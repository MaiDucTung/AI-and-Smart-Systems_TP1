from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"


@dataclass(frozen=True)
class TP6Config:
    seed: int = 42
    # 60% train (n=265), 20% validation (n=88), 20% untouched test (n=89)
    test_size: float = 0.20
    val_size_of_dev: float = 0.25
    cv_folds: int = 5
    bootstrap_iterations: int = 2000
    bootstrap_ci: float = 0.95
    permutation_repeats: int = 50

    ridge_alphas: np.ndarray = field(
        default_factory=lambda: np.logspace(-3, 4, 71)
    )

    lasso_alphas: np.ndarray = field(
        default_factory=lambda: np.logspace(-2, 2.2, 60)
    )

    enet_alphas: np.ndarray = field(
        default_factory=lambda: np.logspace(-2, 2.0, 45)
    )
    enet_l1_ratios: tuple = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)

    rf_param_grid: dict = field(
        default_factory=lambda: {
            "model__n_estimators": [300],
            "model__max_depth": [2, 3, 4, 5, 6, 8, None],
            "model__min_samples_leaf": [1, 3, 5, 8, 12, 18],
            "model__max_features": ["sqrt", 0.5, 1.0],
        }
    )

    gbr_param_grid: dict = field(
        default_factory=lambda: {
            "model__n_estimators": [50, 100, 150, 250],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "model__max_depth": [1, 2, 3, 4],
            "model__min_samples_leaf": [3, 5, 10, 15],
            "model__subsample": [0.8],
        }
    )

    # Deliberately small MLP parameters
    mlp_small_hidden: tuple = (16,)
    mlp_large_hidden: tuple = (64, 32)
    mlp_epochs: int = 350
    mlp_lr: float = 0.01
    mlp_alpha: float = 1.0  # L2 weight decay


FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Biological sex (binary coded)",
    "bmi": "Body mass index (kg/m^2)",
    "bp": "Average arterial blood pressure (mm Hg)",
    "s1": "tc: Total serum cholesterol (mg/dL)",
    "s2": "ldl: Low-density lipoproteins (mg/dL)",
    "s3": "hdl: High-density lipoproteins (mg/dL)",
    "s4": "tch: Total cholesterol / HDL ratio",
    "s5": "ltg: Natural log of serum triglycerides level",
    "s6": "glu: Blood sugar / fasting glucose level (mg/dL)",
    "target": "Quantitative measure of diabetes progression 1 year after baseline",
}
