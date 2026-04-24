import os
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clearml import Task
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    AdaBoostRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.neural_network import MLPRegressor

PROJECT_NAME = "AI Studio User Preference"
TASK_NAME = "User Preference Step 2 Train Regression Models v1"

STEP1_PROJECT_NAME = "AI Studio User Preference"
STEP1_TASK_NAME = "User Preference Step 1 Build Training Dataset v1"
MODEL_DATASET_ARTIFACT_NAME = "preference_model_dataset"
FEATURE_SCHEMA_ARTIFACT_NAME = "feature_schema"

OUTPUT_DIR = Path("outputs")
PLOT_DIR = OUTPUT_DIR / "plots"
MODEL_DIR = Path("models")

METRICS_SUMMARY_PATH = OUTPUT_DIR / "user_preference_regression_metrics_summary.csv"
BEST_MODEL_INFO_PATH = OUTPUT_DIR / "user_preference_best_model_info.json"
TEST_PREDICTIONS_PATH = OUTPUT_DIR / "user_preference_test_predictions.csv"
EXAMPLE_PREDICTIONS_PATH = OUTPUT_DIR / "user_preference_example_predictions.csv"
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "user_preference_feature_importance.csv"
BEST_MODEL_PATH = MODEL_DIR / "user_preference_regression_model.pkl"
FINAL_MODEL_PATH = MODEL_DIR / "user_preference_regression_model_refit_full_dataset.pkl"
FEATURE_SCHEMA_OUTPUT_PATH = OUTPUT_DIR / "user_preference_feature_schema_used_for_training.json"


def download_artifact(project_name: str, task_name: str, artifact_name: str) -> str:
    previous_task = Task.get_task(
        project_name=project_name,
        task_name=task_name,
    )

    if previous_task is None:
        raise ValueError(f"Could not find ClearML task: {project_name} / {task_name}")

    artifact = previous_task.artifacts.get(artifact_name)
    if artifact is None:
        raise ValueError(
            f"Could not find artifact '{artifact_name}' in task '{task_name}'."
        )

    local_file = artifact.get_local_copy()
    if local_file is None or not os.path.exists(local_file):
        raise FileNotFoundError(
            f"Failed to download artifact '{artifact_name}' from ClearML."
        )

    return local_file


def report_current_figure(task, logger, title: str, series: str, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()

    logger.report_image(
        title=title,
        series=series,
        iteration=0,
        local_path=str(output_path),
    )

    task.upload_artifact(
        name=output_path.stem,
        artifact_object=str(output_path),
    )


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_clipped = np.clip(y_pred, 0, 1)

    mse = mean_squared_error(y_test, y_pred_clipped)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred_clipped)
    r2 = r2_score(y_test, y_pred_clipped)

    result = {
        "model": name,
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "prediction_min": float(y_pred_clipped.min()),
        "prediction_max": float(y_pred_clipped.max()),
        "prediction_mean": float(y_pred_clipped.mean()),
    }

    return result, model, y_pred_clipped


def build_candidate_models(tree_preprocessor, scaled_preprocessor):
    models = {
        "Linear Regression": (
            scaled_preprocessor,
            LinearRegression(),
        ),
        "Ridge Regression": (
            scaled_preprocessor,
            Ridge(alpha=1.0),
        ),
        "Decision Tree": (
            tree_preprocessor,
            DecisionTreeRegressor(random_state=42),
        ),
        "Random Forest": (
            tree_preprocessor,
            RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        ),
        "Extra Trees": (
            tree_preprocessor,
            ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        ),
        "Gradient Boosting": (
            tree_preprocessor,
            GradientBoostingRegressor(random_state=42),
        ),
        "AdaBoost": (
            tree_preprocessor,
            AdaBoostRegressor(random_state=42),
        ),
        "Hist Gradient Boosting": (
            tree_preprocessor,
            HistGradientBoostingRegressor(random_state=42),
        ),
        "MLP Neural Network": (
            scaled_preprocessor,
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                random_state=42,
            ),
        ),
    }

    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = (
            tree_preprocessor,
            LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                random_state=42,
                verbose=-1,
            ),
        )
        print("LightGBM is available and will be trained.")
    except ImportError:
        print("LightGBM is not installed. Skipping LightGBM.")

    return models


def plot_metric_bar(results_df: pd.DataFrame, metric: str, task, logger):
    lower_is_better = metric in ["mse", "rmse", "mae"]
    plot_df = results_df.sort_values(metric, ascending=not lower_is_better)

    plt.figure(figsize=(9, 5))
    bars = plt.barh(plot_df["model"], plot_df[metric])

    direction = "lower is better" if lower_is_better else "higher is better"
    plt.title(f"Model Comparison by {metric.upper()} ({direction})")
    plt.xlabel(metric.upper())
    plt.ylabel("Model")

    x_min = float(plot_df[metric].min())
    x_max = float(plot_df[metric].max())
    span = max(abs(x_max - x_min), 1e-6)

    for bar in bars:
        width = bar.get_width()
        if width >= 0:
            x_pos = width + span * 0.01
            ha = "left"
        else:
            x_pos = width - span * 0.01
            ha = "right"

        plt.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            ha=ha,
            fontsize=9,
        )

    output_path = PLOT_DIR / f"model_comparison_{metric}.png"
    report_current_figure(task, logger, f"Model Comparison by {metric.upper()}", "bar_chart", output_path)


def get_pipeline_feature_names(pipeline, categorical_features, numeric_features):
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = []

    cat_transformer = preprocessor.named_transformers_.get("cat")
    if cat_transformer is not None:
        try:
            cat_names = cat_transformer.get_feature_names_out(categorical_features)
            feature_names.extend(cat_names.tolist())
        except Exception:
            feature_names.extend(categorical_features)

    feature_names.extend(numeric_features)
    return feature_names


def build_feature_importance_df(pipeline, categorical_features, numeric_features):
    regressor = pipeline.named_steps["regressor"]

    if not hasattr(regressor, "feature_importances_"):
        return None

    feature_names = get_pipeline_feature_names(pipeline, categorical_features, numeric_features)
    importances = regressor.feature_importances_

    if len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    return pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def save_feature_importance_plot(feature_df: pd.DataFrame, task, logger, top_n=20):
    top_df = feature_df.head(top_n).copy().iloc[::-1]

    plt.figure(figsize=(10, 8))
    bars = plt.barh(top_df["feature"], top_df["importance"])
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title(f"Top {top_n} Feature Importances")

    for bar in bars:
        width = bar.get_width()
        plt.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            ha="left",
            fontsize=8,
        )

    report_current_figure(task, logger, "Feature Importance", "top_20", PLOT_DIR / "feature_importance_top_20.png")


def create_best_model_diagnostic_plots(y_test, y_pred_clipped, best_model_name: str, task, logger):
    residuals = y_test - y_pred_clipped

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred_clipped, alpha=0.4)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"Actual vs Predicted Preference Score: {best_model_name}")
    plt.xlabel("Actual Preference Score")
    plt.ylabel("Predicted Preference Score")
    report_current_figure(task, logger, "Actual vs Predicted Preference Score", best_model_name, PLOT_DIR / "actual_vs_predicted_preference_score.png")

    plt.figure(figsize=(8, 4))
    plt.hist(residuals, bins=40)
    plt.title(f"Residual Distribution: {best_model_name}")
    plt.xlabel("Residual = Actual - Predicted")
    plt.ylabel("Number of Samples")
    report_current_figure(task, logger, "Residual Distribution", best_model_name, PLOT_DIR / "residual_distribution.png")

    plt.figure(figsize=(8, 4))
    plt.scatter(y_pred_clipped, residuals, alpha=0.4)
    plt.axhline(0, linestyle="--")
    plt.title(f"Residuals vs Predicted Score: {best_model_name}")
    plt.xlabel("Predicted Preference Score")
    plt.ylabel("Residual")
    report_current_figure(task, logger, "Residuals vs Predicted Score", best_model_name, PLOT_DIR / "residuals_vs_predicted_score.png")

    plt.figure(figsize=(8, 4))
    plt.hist(y_pred_clipped, bins=40)
    plt.title(f"Predicted Preference Score Distribution: {best_model_name}")
    plt.xlabel("Predicted Preference Score")
    plt.ylabel("Number of Test Samples")
    report_current_figure(task, logger, "Predicted Preference Score Distribution", best_model_name, PLOT_DIR / "predicted_preference_score_distribution.png")


def main():
    task = Task.init(
        project_name=PROJECT_NAME,
        task_name=TASK_NAME,
    )
    logger = task.get_logger()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_dataset_path = download_artifact(
        STEP1_PROJECT_NAME,
        STEP1_TASK_NAME,
        MODEL_DATASET_ARTIFACT_NAME,
    )
    feature_schema_path = download_artifact(
        STEP1_PROJECT_NAME,
        STEP1_TASK_NAME,
        FEATURE_SCHEMA_ARTIFACT_NAME,
    )

    df = pd.read_csv(model_dataset_path)
    with open(feature_schema_path, "r", encoding="utf-8") as f:
        feature_schema = json.load(f)

    numeric_features = feature_schema["numeric_features"]
    categorical_features = feature_schema["categorical_features"]
    target_col = feature_schema["target_col"]

    missing_columns = [
        col for col in numeric_features + categorical_features + [target_col]
        if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Model dataset is missing required columns: {missing_columns}")

    df = df[numeric_features + categorical_features + [target_col]].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    X = df.drop(columns=[target_col])
    y = pd.to_numeric(df[target_col], errors="coerce")

    if y.isna().sum() > 0:
        raise ValueError("Target vector contains NaN values after preprocessing.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    tree_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    scaled_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )

    candidate_models = build_candidate_models(tree_preprocessor, scaled_preprocessor)

    results = []
    trained_models = {}
    test_predictions_by_model = {}

    for model_name, (preprocessor, regressor) in candidate_models.items():
        print(f"Training {model_name}...")

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ])

        metrics, trained_model, y_pred_clipped = evaluate_model(
            model_name,
            pipeline,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        results.append(metrics)
        trained_models[model_name] = trained_model
        test_predictions_by_model[model_name] = y_pred_clipped

        logger.report_scalar("mse", model_name, metrics["mse"], iteration=0)
        logger.report_scalar("rmse", model_name, metrics["rmse"], iteration=0)
        logger.report_scalar("mae", model_name, metrics["mae"], iteration=0)
        logger.report_scalar("r2", model_name, metrics["r2"], iteration=0)
        logger.report_scalar("prediction_min", model_name, metrics["prediction_min"], iteration=0)
        logger.report_scalar("prediction_max", model_name, metrics["prediction_max"], iteration=0)

    results_df = pd.DataFrame(results).sort_values(
        by=["rmse", "mae"],
        ascending=True,
    ).reset_index(drop=True)

    results_df.to_csv(METRICS_SUMMARY_PATH, index=False)
    task.upload_artifact(name="metrics_summary", artifact_object=str(METRICS_SUMMARY_PATH))

    logger.report_table(
        title="Model Comparison",
        series="Regression Metrics",
        iteration=0,
        table_plot=results_df,
    )

    for metric in ["mse", "rmse", "mae", "r2"]:
        plot_metric_bar(results_df, metric, task, logger)

    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]
    best_y_pred_clipped = test_predictions_by_model[best_model_name]

    print(f"Best model: {best_model_name}")

    test_predictions = X_test.copy()
    test_predictions["actual_preference_score"] = y_test.values
    test_predictions["predicted_preference_score"] = best_y_pred_clipped
    test_predictions["residual"] = test_predictions["actual_preference_score"] - test_predictions["predicted_preference_score"]
    test_predictions.to_csv(TEST_PREDICTIONS_PATH, index=False)
    task.upload_artifact(name="test_predictions", artifact_object=str(TEST_PREDICTIONS_PATH))

    example_predictions = test_predictions.head(20).copy()
    example_predictions.to_csv(EXAMPLE_PREDICTIONS_PATH, index=False)
    task.upload_artifact(name="example_predictions", artifact_object=str(EXAMPLE_PREDICTIONS_PATH))

    logger.report_table(
        title="Example Predictions",
        series=best_model_name,
        iteration=0,
        table_plot=example_predictions,
    )

    create_best_model_diagnostic_plots(
        y_test=y_test,
        y_pred_clipped=best_y_pred_clipped,
        best_model_name=best_model_name,
        task=task,
        logger=logger,
    )

    best_metrics = results_df.iloc[0].to_dict()
    best_model_info = {
        "best_model_name": best_model_name,
        "selection_metric": "lowest_test_rmse_then_lowest_test_mae",
        "metrics": best_metrics,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "full_dataset_rows": int(len(X)),
        "target_col": target_col,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "inference_note": "Use model.predict(candidate_rows), then clip predictions to [0, 1] before combining with review_quality_score.",
        "final_score_example": "overall_score = 0.4 * review_quality_score + 0.6 * user_preference_score",
    }

    summary_df = pd.DataFrame([{
        "best_model_name": best_model_name,
        "selection_metric": best_model_info["selection_metric"],
        "mse": best_metrics["mse"],
        "rmse": best_metrics["rmse"],
        "mae": best_metrics["mae"],
        "r2": best_metrics["r2"],
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }])

    logger.report_table(
        title="Best Model Summary",
        series="summary",
        iteration=0,
        table_plot=summary_df,
    )

    logger.report_scalar("Best Model", "mse", best_metrics["mse"], iteration=0)
    logger.report_scalar("Best Model", "rmse", best_metrics["rmse"], iteration=0)
    logger.report_scalar("Best Model", "mae", best_metrics["mae"], iteration=0)
    logger.report_scalar("Best Model", "r2", best_metrics["r2"], iteration=0)

    joblib.dump(best_model, BEST_MODEL_PATH)
    task.upload_artifact(name="best_user_preference_model", artifact_object=str(BEST_MODEL_PATH))

    final_model = clone(best_model)
    final_model.fit(X, y)
    joblib.dump(final_model, FINAL_MODEL_PATH)
    task.upload_artifact(name="best_user_preference_model_refit_full_dataset", artifact_object=str(FINAL_MODEL_PATH))

    with open(BEST_MODEL_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(best_model_info, f, indent=2)
    task.upload_artifact(name="best_model_info", artifact_object=str(BEST_MODEL_INFO_PATH))

    with open(FEATURE_SCHEMA_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2)
    task.upload_artifact(name="feature_schema_used_for_training", artifact_object=str(FEATURE_SCHEMA_OUTPUT_PATH))

    tree_models = [
        (name, model)
        for name, model in trained_models.items()
        if hasattr(model.named_steps["regressor"], "feature_importances_")
    ]

    if tree_models:
        best_tree_name, best_tree_model = min(
            tree_models,
            key=lambda item: float(results_df.loc[results_df["model"] == item[0], "rmse"].iloc[0]),
        )
        feature_importance_df = build_feature_importance_df(
            best_tree_model,
            categorical_features,
            numeric_features,
        )

        if feature_importance_df is not None:
            feature_importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
            task.upload_artifact(name="feature_importance_table", artifact_object=str(FEATURE_IMPORTANCE_PATH))

            logger.report_table(
                title="Feature Importance",
                series=f"Top Features ({best_tree_name})",
                iteration=0,
                table_plot=feature_importance_df.head(30),
            )

            save_feature_importance_plot(feature_importance_df, task, logger, top_n=20)

    print("Training complete")
    print(json.dumps(best_model_info, indent=2))


if __name__ == "__main__":
    main()
