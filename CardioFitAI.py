"""Heart disease risk prediction from biking and smoking habits.

Pipeline: load -> validate -> clean -> split -> feature transformation (fitted on
the training split only) -> train several neural regressors (plus an Optuna-tuned
MLP) -> cross-validate -> ensemble -> evaluate on the held-out test split ->
report, plots, optional SHAP explanation and saved artifacts.
"""

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Must be set before TensorFlow is imported to take effect.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)
from tensorflow.keras.regularizers import l1_l2

try:
    import shap
except ImportError:  # SHAP is optional; the explanation step is skipped without it.
    shap = None

logger = logging.getLogger(__name__)

# Column names of the dataset.
BIKING = "biking"
SMOKING = "smoking"
TARGET = "heart.disease"
INPUT_COLUMNS = (BIKING, SMOKING)
REQUIRED_COLUMNS = (BIKING, SMOKING, TARGET)

BIN_LABELS = ("low", "medium", "high")
MIN_LAYER_UNITS = 8


@dataclass(frozen=True)
class Config:
    """All tunable settings of the pipeline."""

    data_path: Path = Path("data/heart_data.csv")
    output_dir: Path = Path("outputs")
    model_dir: Path = Path("models")
    log_dir: Path = Path("logs")

    test_size: float = 0.2
    validation_size: float = 0.2  # fraction of the non-test data
    random_state: int = 42

    epochs: int = 1000
    batch_size: int = 32
    patience: int = 50
    min_delta: float = 0.001
    learning_rate: float = 0.001
    use_lr_scheduler: bool = True
    lr_scheduler_patience: int = 20

    # Assumption: squares and the interaction term are already engineered
    # explicitly, so the default adds no further polynomial expansion.
    polynomial_degree: int = 1
    feature_selection_k: Optional[int] = None  # None keeps all features

    cv_folds: int = 5
    cv_epochs: int = 50
    run_cross_validation: bool = True

    tune_hyperparameters: bool = True
    tuning_trials: int = 50
    tuning_epochs: int = 100
    tuning_patience: int = 10

    ensemble_method: str = "weighted"  # "weighted" or "average"

    shap_samples: int = 100
    demo_samples: int = 5


# --------------------------------------------------------------------------- #
# Data loading, validation and cleaning
# --------------------------------------------------------------------------- #
class DataLoader:
    """Reads the dataset from disk."""

    def load(self, path: Path) -> pd.DataFrame:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        df = pd.read_csv(path)
        logger.info("Dataset loaded: %s", df.shape)
        return df


class DataValidator:
    """Checks that the dataset can be used for modelling."""

    def validate(self, df: pd.DataFrame) -> None:
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if df.empty:
            raise ValueError("Dataset is empty")

        for column in REQUIRED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise ValueError(f"Column {column} must be numeric")
            if np.isinf(df[column]).any():
                raise ValueError(f"Infinite values found in {column}")


class DataCleaner:
    """Removes duplicates, imputes missing values and removes outliers."""

    IQR_MULTIPLIER = 1.5
    SKEW_THRESHOLD = 1.0

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # Only the required columns are kept, so index/ID columns that some CSV
        # exports contain can never leak into the features.
        cleaned = df[list(REQUIRED_COLUMNS)].copy()

        before = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        logger.info("Removed %d duplicate rows", before - len(cleaned))

        cleaned = self._impute(cleaned)

        before = len(cleaned)
        cleaned = self._remove_outliers(cleaned)
        logger.info("Removed %d outlier rows", before - len(cleaned))
        return cleaned.reset_index(drop=True)

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        # Assumption: imputation statistics come from the full dataset; this is
        # a negligible leak because the data is expected to be nearly complete.
        for column in df.columns[df.isnull().any()]:
            skewed = abs(df[column].skew()) > self.SKEW_THRESHOLD
            fill_value = df[column].median() if skewed else df[column].mean()
            df[column] = df[column].fillna(fill_value)
            logger.warning("Imputed missing values in %s", column)
        return df

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        q1, q3 = df.quantile(0.25), df.quantile(0.75)
        iqr = q3 - q1
        is_outlier = (
            (df < q1 - self.IQR_MULTIPLIER * iqr) | (df > q3 + self.IQR_MULTIPLIER * iqr)
        ).any(axis=1)
        return df[~is_outlier]


@dataclass(frozen=True)
class DataSplits:
    """Feature frames and targets for each split."""

    x_train: pd.DataFrame
    y_train: np.ndarray
    x_val: pd.DataFrame
    y_val: np.ndarray
    x_test: pd.DataFrame
    y_test: np.ndarray


class DataSplitter:
    """Creates train / validation / test splits."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def split(self, df: pd.DataFrame) -> DataSplits:
        train_val, test = train_test_split(
            df, test_size=self._config.test_size, random_state=self._config.random_state
        )
        train, val = train_test_split(
            train_val,
            test_size=self._config.validation_size,
            random_state=self._config.random_state,
        )
        logger.info("Split sizes - train: %d, validation: %d, test: %d", len(train), len(val), len(test))
        return DataSplits(
            x_train=train[list(INPUT_COLUMNS)].reset_index(drop=True),
            y_train=train[TARGET].to_numpy(dtype=np.float32),
            x_val=val[list(INPUT_COLUMNS)].reset_index(drop=True),
            y_val=val[TARGET].to_numpy(dtype=np.float32),
            x_test=test[list(INPUT_COLUMNS)].reset_index(drop=True),
            y_test=test[TARGET].to_numpy(dtype=np.float32),
        )


# --------------------------------------------------------------------------- #
# Feature transformation (fitted on training data only)
# --------------------------------------------------------------------------- #
class FeatureEngineer:
    """Builds interaction, power, ratio and binned features."""

    def __init__(self) -> None:
        self._bin_edges: Dict[str, np.ndarray] = {}

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        for column in INPUT_COLUMNS:
            _, edges = pd.cut(df[column], bins=len(BIN_LABELS), retbins=True)
            edges = edges.astype(float)
            # Open outer edges so unseen values at inference time still get a bin.
            edges[0], edges[-1] = -np.inf, np.inf
            self._bin_edges[column] = edges
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._bin_edges:
            raise RuntimeError("FeatureEngineer must be fitted before transform")

        biking, smoking = df[BIKING].astype(float), df[SMOKING].astype(float)
        features = pd.DataFrame(
            {
                BIKING: biking,
                SMOKING: smoking,
                "biking_smoking_interaction": biking * smoking,
                "biking_squared": biking**2,
                "smoking_squared": smoking**2,
                "lifestyle_ratio": biking / (smoking + 1),  # +1 avoids division by zero
            }
        )
        for column, prefix in ((BIKING, "bike"), (SMOKING, "smoke")):
            binned = pd.cut(df[column], bins=self._bin_edges[column], labels=BIN_LABELS)
            for label in BIN_LABELS:
                features[f"{prefix}_{label}"] = (binned == label).astype(float)
        return features


class FeaturePipeline:
    """Engineer -> scale -> (optionally) select -> (optionally) expand features."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._engineer = FeatureEngineer()
        self._scaler = StandardScaler()
        self._selector: Optional[SelectKBest] = None
        self._poly: Optional[PolynomialFeatures] = None
        self.feature_names: List[str] = []

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        engineered = self._engineer.fit(df).transform(df)
        names = engineered.columns.tolist()
        x = self._scaler.fit_transform(engineered.to_numpy())

        k = self._config.feature_selection_k
        if k is not None:
            if not 1 <= k <= x.shape[1]:
                raise ValueError(f"feature_selection_k must be in [1, {x.shape[1]}], got {k}")
            self._selector = SelectKBest(score_func=f_regression, k=k)
            x = self._selector.fit_transform(x, y)
            names = [n for n, keep in zip(names, self._selector.get_support()) if keep]

        if self._config.polynomial_degree > 1:
            self._poly = PolynomialFeatures(degree=self._config.polynomial_degree, include_bias=False)
            x = self._poly.fit_transform(x)
            names = self._poly.get_feature_names_out(names).tolist()

        self.feature_names = names
        return x.astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = self._scaler.transform(self._engineer.transform(df).to_numpy())
        if self._selector is not None:
            x = self._selector.transform(x)
        if self._poly is not None:
            x = self._poly.transform(x)
        return x.astype(np.float32)


# --------------------------------------------------------------------------- #
# Model architectures
# --------------------------------------------------------------------------- #
class ModelBuilder:
    """Template: subclasses define the architecture, this class compiles it."""

    name = "model"

    def __init__(self, config: Config) -> None:
        self._config = config

    @property
    def learning_rate(self) -> float:
        return self._config.learning_rate

    def build(self, input_dim: int) -> keras.Model:
        inputs = keras.Input(shape=(input_dim,))
        model = keras.Model(inputs=inputs, outputs=self._architecture(inputs), name=self.name)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse",
            metrics=["mae"],
        )
        return model

    def _architecture(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        raise NotImplementedError


class MlpBuilder(ModelBuilder):
    name = "mlp"

    def _architecture(self, inputs):
        regularizer = l1_l2(l1=0.01, l2=0.01)
        x = inputs
        for units, dropout in ((128, 0.4), (64, 0.3), (32, 0.2)):
            x = layers.Dense(units, activation="relu", kernel_regularizer=regularizer)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(dropout)(x)
        x = layers.Dense(16, activation="relu")(x)
        return layers.Dense(1)(x)  # linear output for regression


class ResidualBuilder(ModelBuilder):
    name = "residual"

    def _architecture(self, inputs):
        x = layers.Dense(64, activation="relu")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        shortcut = x
        x = layers.Dense(64, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Add()([x, shortcut])

        x = layers.Dense(32, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        return layers.Dense(1)(x)


class AttentionBuilder(ModelBuilder):
    name = "attention"

    def _architecture(self, inputs):
        # Each input feature becomes one token of a sequence, embedded to 64 dims.
        x = layers.Reshape((inputs.shape[1], 1))(inputs)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.BatchNormalization()(x)

        attention = layers.MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
        x = layers.LayerNormalization()(layers.Add()([x, attention]))
        x = layers.GlobalAveragePooling1D()(x)

        x = layers.Dense(32, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(16, activation="relu")(x)
        return layers.Dense(1)(x)


class TunedMlpBuilder(ModelBuilder):
    """MLP whose depth, width, dropout, activation and learning rate are given."""

    name = "tuned_mlp"

    def __init__(self, config: Config, params: Dict) -> None:
        super().__init__(config)
        self._params = params

    @property
    def learning_rate(self) -> float:
        return float(self._params["learning_rate"])

    def _architecture(self, inputs):
        p = self._params
        x = inputs
        for layer_index in range(p["n_layers"]):
            units = max(MIN_LAYER_UNITS, p["units"] // (2**layer_index))
            x = layers.Dense(units, activation=p["activation"])(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(p["dropout_rate"])(x)
        return layers.Dense(1)(x)


# --------------------------------------------------------------------------- #
# Training and tuning
# --------------------------------------------------------------------------- #
class CallbackFactory:
    """Creates the Keras callbacks used for a training run."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def create(self, model_name: str) -> List[keras.callbacks.Callback]:
        c = self._config
        callbacks: List[keras.callbacks.Callback] = [
            EarlyStopping(
                monitor="val_loss",
                patience=c.patience,
                min_delta=c.min_delta,
                restore_best_weights=True,
            ),
            ModelCheckpoint(
                str(c.model_dir / f"best_{model_name}.keras"),
                monitor="val_loss",
                save_best_only=True,
            ),
            TensorBoard(log_dir=str(c.log_dir / "tensorboard" / model_name), histogram_freq=1),
        ]
        if c.use_lr_scheduler:
            callbacks.append(
                ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=c.lr_scheduler_patience, min_lr=1e-7
                )
            )
        return callbacks


class ModelTrainer:
    """Trains a model on the training split with validation-based early stopping."""

    def __init__(self, config: Config, callbacks: CallbackFactory) -> None:
        self._config = config
        self._callbacks = callbacks

    def train(
        self,
        name: str,
        model: keras.Model,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Dict[str, List[float]]:
        logger.info("Training %s model...", name)
        history = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=self._config.epochs,
            batch_size=self._config.batch_size,
            callbacks=self._callbacks.create(name),
            verbose=1,
        )
        return history.history


class HyperparameterTuner:
    """Searches MLP hyperparameters with Optuna."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def tune(
        self,
        input_dim: int,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Dict:
        c = self._config

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_layers": trial.suggest_int("n_layers", 2, 5),
                "units": trial.suggest_categorical("units", [32, 64, 128, 256]),
                "dropout_rate": trial.suggest_float("dropout_rate", 0.1, 0.5),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
                "activation": trial.suggest_categorical("activation", ["relu", "elu", "tanh"]),
            }
            model = TunedMlpBuilder(c, params).build(input_dim)
            history = model.fit(
                x_train,
                y_train,
                validation_data=(x_val, y_val),
                epochs=c.tuning_epochs,
                batch_size=c.batch_size,
                verbose=0,
                callbacks=[EarlyStopping(patience=c.tuning_patience, restore_best_weights=True)],
            )
            return float(min(history.history["val_loss"]))

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=c.random_state)
        )
        study.optimize(objective, n_trials=c.tuning_trials)
        logger.info("Best hyperparameters: %s", study.best_params)
        return study.best_params


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
class MetricsCalculator:
    """Computes regression metrics."""

    @staticmethod
    def compute(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        mse = mean_squared_error(y_true, y_pred)
        nonzero = y_true != 0
        if nonzero.any():
            mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
        else:
            mape = float("nan")  # undefined when every true value is zero
        return {
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
            "explained_variance": float(explained_variance_score(y_true, y_pred)),
            "max_error": float(max_error(y_true, y_pred)),
            "mape_percent": mape,
        }


class CrossValidator:
    """K-fold cross-validation; the feature pipeline is refitted inside each fold."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def run(self, builder: ModelBuilder, x: pd.DataFrame, y: np.ndarray) -> Dict[str, float]:
        c = self._config
        kfold = KFold(n_splits=c.cv_folds, shuffle=True, random_state=c.random_state)
        scores: Dict[str, List[float]] = {"mse": [], "mae": [], "r2": []}

        for fold, (train_idx, val_idx) in enumerate(kfold.split(x), start=1):
            logger.info("%s cross-validation fold %d/%d", builder.name, fold, c.cv_folds)
            pipeline = FeaturePipeline(c)
            x_train = pipeline.fit_transform(x.iloc[train_idx], y[train_idx])
            x_val = pipeline.transform(x.iloc[val_idx])

            model = builder.build(x_train.shape[1])
            model.fit(x_train, y[train_idx], epochs=c.cv_epochs, batch_size=c.batch_size, verbose=0)
            predictions = model.predict(x_val, verbose=0).ravel()

            scores["mse"].append(mean_squared_error(y[val_idx], predictions))
            scores["mae"].append(mean_absolute_error(y[val_idx], predictions))
            scores["r2"].append(r2_score(y[val_idx], predictions))

        results: Dict[str, float] = {}
        for metric, values in scores.items():
            results[f"cv_{metric}_mean"] = float(np.mean(values))
            results[f"cv_{metric}_std"] = float(np.std(values))
        return results


class SignificanceTester:
    """Paired t-tests on the absolute errors of each pair of models."""

    @staticmethod
    def test(y_true: np.ndarray, predictions: Dict[str, np.ndarray]) -> pd.DataFrame:
        names = list(predictions)
        p_values = pd.DataFrame(1.0, index=names, columns=names, dtype=float)
        for first in names:
            for second in names:
                if first == second:
                    continue
                errors_first = np.abs(y_true - predictions[first])
                errors_second = np.abs(y_true - predictions[second])
                p_values.loc[first, second] = stats.ttest_rel(errors_first, errors_second).pvalue
        return p_values


class EnsembleCombiner:
    """Combines model predictions by inverse-RMSE weighting or plain averaging."""

    EPSILON = 1e-12

    def __init__(self, method: str) -> None:
        if method not in ("weighted", "average"):
            raise ValueError(f"Unsupported ensemble method: {method}")
        self._method = method
        self.weights: Dict[str, float] = {}

    def fit(self, validation_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        if self._method == "weighted":
            raw = {n: 1.0 / max(m["rmse"], self.EPSILON) for n, m in validation_metrics.items()}
        else:
            raw = {n: 1.0 for n in validation_metrics}
        total = sum(raw.values())
        self.weights = {n: w / total for n, w in raw.items()}
        logger.info("Ensemble weights: %s", self.weights)
        return self.weights

    def combine(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        if not self.weights:
            raise RuntimeError("EnsembleCombiner must be fitted before combine")
        return sum(weight * predictions[name] for name, weight in self.weights.items())


# --------------------------------------------------------------------------- #
# Reporting, plots and persistence
# --------------------------------------------------------------------------- #
class DataVisualizer:
    """Plots exploratory analysis of the data."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def plot(
        self, df: pd.DataFrame, x_train: np.ndarray, y_train: np.ndarray, feature_names: Sequence[str]
    ) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", center=0, square=True, fmt=".2f", ax=axes[0, 0])
        axes[0, 0].set_title("Correlation Matrix")

        sns.histplot(df[TARGET], kde=True, ax=axes[0, 1])
        axes[0, 1].set(title="Heart Disease Risk Distribution", xlabel="Heart Disease Risk")

        axes[1, 0].scatter(df[BIKING], df[TARGET], alpha=0.6, label="Biking")
        axes[1, 0].scatter(df[SMOKING], df[TARGET], alpha=0.6, label="Smoking")
        axes[1, 0].set(title="Feature vs Target", xlabel="Feature Value", ylabel="Heart Disease Risk")
        axes[1, 0].legend()

        # Importances come from the training split only.
        forest = RandomForestRegressor(n_estimators=100, random_state=self._config.random_state)
        forest.fit(x_train, y_train)
        importance = pd.Series(forest.feature_importances_, index=list(feature_names)).sort_values()
        axes[1, 1].barh(importance.index, importance.values)
        axes[1, 1].set(title="Random Forest Feature Importance", xlabel="Importance")

        fig.tight_layout()
        fig.savefig(self._config.output_dir / "data_analysis.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


class EvaluationPlotter:
    """Plots model predictions and errors."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def plot(self, y_true: np.ndarray, predictions: Dict[str, np.ndarray]) -> None:
        self._plot_actual_vs_predicted(y_true, predictions)
        self._plot_errors(y_true, predictions)

    def _plot_actual_vs_predicted(self, y_true: np.ndarray, predictions: Dict[str, np.ndarray]) -> None:
        columns = min(3, len(predictions))
        rows = math.ceil(len(predictions) / columns)
        fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows), squeeze=False)
        flat_axes = axes.ravel()

        for ax, (name, y_pred) in zip(flat_axes, predictions.items()):
            ax.scatter(y_true, y_pred, alpha=0.6)
            ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--", lw=2)
            ax.set(xlabel="Actual", ylabel="Predicted", title=f"{name.upper()} - Actual vs Predicted")
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            ax.text(
                0.05,
                0.95,
                f"R² = {r2_score(y_true, y_pred):.3f}\nRMSE = {rmse:.3f}",
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )
        for ax in flat_axes[len(predictions):]:
            ax.set_visible(False)

        fig.tight_layout()
        fig.savefig(self._config.output_dir / "actual_vs_predicted.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _plot_errors(self, y_true: np.ndarray, predictions: Dict[str, np.ndarray]) -> None:
        fig, (ax_residuals, ax_errors) = plt.subplots(1, 2, figsize=(14, 5))

        for name, y_pred in predictions.items():
            ax_residuals.hist(y_true - y_pred, alpha=0.6, label=name, bins=20)
        ax_residuals.set(title="Residual Distribution", xlabel="Residuals", ylabel="Frequency")
        ax_residuals.legend()

        ax_errors.boxplot([np.abs(y_true - p) for p in predictions.values()])
        ax_errors.set_xticks(range(1, len(predictions) + 1))
        ax_errors.set_xticklabels(list(predictions))
        ax_errors.set(title="Absolute Error by Model", ylabel="Absolute Error")

        fig.tight_layout()
        fig.savefig(self._config.output_dir / "error_analysis.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


class ShapExplainer:
    """Optional SHAP feature-importance plot."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def explain(
        self,
        model: keras.Model,
        x_background: np.ndarray,
        x_samples: np.ndarray,
        feature_names: Sequence[str],
    ) -> None:
        if shap is None:
            logger.warning("SHAP is not installed; skipping the explanation step")
            return

        count = self._config.shap_samples
        try:
            explainer = shap.Explainer(
                lambda data: model.predict(data, verbose=0).ravel(), x_background[:count]
            )
            explanation = explainer(x_samples[:count])
            shap.summary_plot(
                explanation.values,
                x_samples[:count],
                feature_names=list(feature_names),
                plot_type="bar",
                show=False,
            )
            plt.title("SHAP Feature Importance")
            plt.savefig(self._config.output_dir / "shap_importance.png", dpi=300, bbox_inches="tight")
        except Exception:  # optional step: a SHAP failure must not abort the pipeline
            logger.exception("SHAP analysis failed")
        finally:
            plt.close("all")


class ReportWriter:
    """Writes the metrics as a Markdown report."""

    def write(self, metrics: Dict[str, Dict[str, float]], path: Path) -> None:
        lines = ["# Heart Disease Risk Prediction - Model Evaluation Report", ""]
        for name, values in metrics.items():
            lines.append(f"## {name.upper()}")
            lines.append("")
            lines.extend(f"- **{metric}**: {value:.4f}" for metric, value in values.items())
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")


class ArtifactStore:
    """Persists models, the fitted feature pipeline and run metadata."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def save(
        self,
        models: Dict[str, keras.Model],
        pipeline: FeaturePipeline,
        best_params: Dict,
        ensemble_weights: Dict[str, float],
        metrics: Dict[str, Dict[str, float]],
    ) -> None:
        c = self._config
        for name, model in models.items():
            model.save(c.model_dir / f"{name}_model.keras")
        joblib.dump(pipeline, c.model_dir / "feature_pipeline.joblib")

        self._write_json(c.model_dir / "best_params.json", best_params)
        self._write_json(c.model_dir / "ensemble_weights.json", ensemble_weights)
        self._write_json(c.output_dir / "metrics.json", metrics)
        self._write_json(c.output_dir / "config.json", asdict(c))

    @staticmethod
    def _write_json(path: Path, payload: Dict) -> None:
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


class PredictionDemo:
    """Logs example predictions next to the true values."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def show(
        self, x_test: np.ndarray, y_test: np.ndarray, predictions: Dict[str, np.ndarray]
    ) -> None:
        rng = np.random.default_rng(self._config.random_state)
        count = min(self._config.demo_samples, len(y_test))
        for index in rng.choice(len(y_test), count, replace=False):
            logger.info("Sample %d | features: %s | actual: %.2f", index, x_test[index], y_test[index])
            for name, values in predictions.items():
                logger.info(
                    "%10s: %6.2f (error: %5.2f)", name, values[index], abs(y_test[index] - values[index])
                )


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
class HeartRiskPipeline:
    """Runs the complete workflow by coordinating the components above."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._trainer = ModelTrainer(config, CallbackFactory(config))

    def run(self) -> Dict[str, Dict[str, float]]:
        c = self._config
        logger.info("Starting heart risk prediction pipeline")
        keras.utils.set_random_seed(c.random_state)

        df = self._load_clean_data()
        splits = DataSplitter(c).split(df)

        pipeline = FeaturePipeline(c)
        x_train = pipeline.fit_transform(splits.x_train, splits.y_train)
        x_val = pipeline.transform(splits.x_val)
        x_test = pipeline.transform(splits.x_test)
        input_dim = x_train.shape[1]

        DataVisualizer(c).plot(df, x_train, splits.y_train, pipeline.feature_names)

        builders: List[ModelBuilder] = [MlpBuilder(c), ResidualBuilder(c), AttentionBuilder(c)]
        best_params: Dict = {}
        if c.tune_hyperparameters:
            best_params = HyperparameterTuner(c).tune(input_dim, x_train, splits.y_train, x_val, splits.y_val)
            builders.append(TunedMlpBuilder(c, best_params))

        models = {}
        for builder in builders:
            model = builder.build(input_dim)
            self._trainer.train(builder.name, model, x_train, splits.y_train, x_val, splits.y_val)
            models[builder.name] = model

        metrics, test_predictions, ensemble = self._evaluate(models, x_val, splits.y_val, x_test, splits.y_test)

        if c.run_cross_validation:
            for builder in builders:
                metrics[f"{builder.name} [cv]"] = CrossValidator(c).run(builder, splits.x_train, splits.y_train)

        logger.info("Pairwise p-values (paired t-test on test errors):\n%s",
                    SignificanceTester.test(splits.y_test, test_predictions))
        EvaluationPlotter(c).plot(splits.y_test, test_predictions)

        best_name = min(models, key=lambda n: metrics[f"{n} [validation]"]["rmse"])
        ShapExplainer(c).explain(models[best_name], x_train, x_test, pipeline.feature_names)

        ReportWriter().write(metrics, c.output_dir / "evaluation_report.md")
        ArtifactStore(c).save(models, pipeline, best_params, ensemble.weights, metrics)
        PredictionDemo(c).show(x_test, splits.y_test, test_predictions)

        logger.info("Pipeline completed successfully")
        return metrics

    def _load_clean_data(self) -> pd.DataFrame:
        df = DataLoader().load(self._config.data_path)
        DataValidator().validate(df)
        return DataCleaner().clean(df)

    def _evaluate(
        self,
        models: Dict[str, keras.Model],
        x_val: np.ndarray,
        y_val: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], EnsembleCombiner]:
        """Weights are fitted on validation data; final quality is reported on test data."""
        val_predictions = {n: m.predict(x_val, verbose=0).ravel() for n, m in models.items()}
        test_predictions = {n: m.predict(x_test, verbose=0).ravel() for n, m in models.items()}

        calculator = MetricsCalculator()
        validation_metrics = {n: calculator.compute(y_val, p) for n, p in val_predictions.items()}

        ensemble = EnsembleCombiner(self._config.ensemble_method)
        ensemble.fit(validation_metrics)
        val_predictions["ensemble"] = ensemble.combine(val_predictions)
        test_predictions["ensemble"] = ensemble.combine(test_predictions)

        metrics: Dict[str, Dict[str, float]] = {}
        for name in test_predictions:
            metrics[f"{name} [validation]"] = calculator.compute(y_val, val_predictions[name])
            metrics[f"{name} [test]"] = calculator.compute(y_test, test_predictions[name])
        return metrics, test_predictions, ensemble


def prepare_directories(config: Config) -> None:
    for directory in (config.output_dir, config.model_dir, config.log_dir):
        directory.mkdir(parents=True, exist_ok=True)


def configure_logging(log_dir: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_dir / "heart_risk_predictor.log"), logging.StreamHandler()],
    )


def main() -> int:
    config = Config()
    prepare_directories(config)
    configure_logging(config.log_dir)
    try:
        HeartRiskPipeline(config).run()
    except Exception:
        logger.exception("Pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
