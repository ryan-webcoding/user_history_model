import os
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clearml import Task

PROJECT_NAME = "AI Studio User Preference"
TASK_NAME = "User Preference Step 1 Build Training Dataset v1"

RAW_DATA_PROJECT_NAME = "AI Studio User Preference"
RAW_DATA_TASK_NAME = "User Preference Raw Dataset v1"
LISTINGS_ARTIFACT_NAME = "listings_csv"
EVENTS_ARTIFACT_NAME = "synthetic_browsing_events_csv"

OUTPUT_DIR = Path("outputs")
PLOT_DIR = OUTPUT_DIR / "plots"

TRAINING_TABLE_PATH = OUTPUT_DIR / "user_preference_training_table.csv"
MODEL_DATASET_PATH = OUTPUT_DIR / "user_preference_model_dataset.csv"
USER_FEATURES_PATH = OUTPUT_DIR / "user_preference_user_features.csv"
LISTING_FEATURES_PATH = OUTPUT_DIR / "user_preference_listing_features.csv"
FEATURE_SCHEMA_PATH = OUTPUT_DIR / "user_preference_feature_schema.json"

AMENITIES_WEIGHTS = {
    "wifi": 4, "ethernet": 2,
    "tv": 3, "hdtv": 3, "netflix": 2, "chromecast": 2,
    "apple tv": 2, "fire tv": 2, "roku": 2, "sound system": 3,
    "air conditioning": 5, "heating": 4, "fan": 1,
    "kitchen": 5, "refrigerator": 4, "fridge": 4, "oven": 4,
    "stove": 4, "cooktop": 4, "microwave": 3, "dishwasher": 3,
    "coffee maker": 2, "espresso": 2, "nespresso": 2, "kettle": 1, "toaster": 1,
    "washer": 4, "dryer": 4, "drying rack": 1,
    "shampoo": 1, "conditioner": 1, "body soap": 1, "body wash": 1,
    "bed linens": 3, "extra pillows": 2, "hangers": 1, "clothing storage": 2,
    "workspace": 3, "desk": 2,
    "balcony": 3, "backyard": 4, "bbq": 3, "grill": 3,
    "pool": 5, "hot tub": 5, "sauna": 5, "gym": 4, "exercise equipment": 3,
    "smoke alarm": 3, "carbon monoxide alarm": 3, "fire extinguisher": 2, "first aid kit": 2,
    "security camera": 3,
    "parking": 4, "ev charger": 5,
    "crib": 3, "high chair": 2, "children": 1,
    "elevator": 4, "private entrance": 4, "self check-in": 3, "self checkin": 3, "lockbox": 3,
    "cleaning": 3, "building staff": 3,
}

SORTED_AMENITY_KEYS = sorted(AMENITIES_WEIGHTS.keys(), key=len, reverse=True)

NUMERIC_FEATURES = [
    "property_price_norm",
    "property_accommodates_norm",
    "property_bathrooms_norm",
    "property_bedrooms_norm",
    "property_beds_norm",
    "property_minimum_nights_norm",
    "property_amenities_weight_norm",
    "property_review_scores_rating_norm",
    "privacy_type",
    "user_avg_price",
    "user_avg_accommodates",
    "user_avg_bathrooms",
    "user_avg_bedrooms",
    "user_avg_beds",
    "user_avg_minimum_nights",
    "user_avg_amenities",
    "user_avg_rating",
    "user_total_events",
    "user_strong_events",
    "user_strong_interaction_rate",
    "user_avg_final_event_weight",
    "user_max_final_event_weight",
    "user_days_since_last_event",
]

CATEGORICAL_FEATURES = [
    "user_group",
    "user_type",
    "property_group",
]

TARGET_COL = "preference_score"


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


def plot_bar_with_labels(counts: pd.Series, title: str, xlabel: str, ylabel: str, output_path: Path, task, logger, rotation=45):
    plt.figure(figsize=(10, 5))
    bars = plt.bar(counts.index.astype(str), counts.values)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation, ha="right")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    report_current_figure(task, logger, title, "bar_chart", output_path)


def plot_hist(series: pd.Series, title: str, xlabel: str, ylabel: str, output_path: Path, task, logger, bins=40):
    plt.figure(figsize=(8, 4))
    plt.hist(series.dropna(), bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    report_current_figure(task, logger, title, "histogram", output_path)


def clean_price(value):
    if pd.isna(value):
        return np.nan

    text = str(value).replace("$", "").replace(",", "").strip()
    if text == "":
        return np.nan

    try:
        return float(text)
    except ValueError:
        return np.nan


def get_privacy_type(property_type_value):
    text = str(property_type_value).strip().lower()

    if "shared" in text:
        return 0.0
    if "private" in text:
        return 0.5
    if "entire" in text:
        return 1.0
    return 1.0


def get_property_group(property_type_value):
    text = str(property_type_value).strip().lower()

    apartment_keywords = [
        "apartment", "rental unit", "condo", "loft", "serviced apartment", "aparthotel",
    ]

    house_keywords = [
        "home", "house", "townhouse", "villa", "bungalow", "cottage", "guesthouse",
        "guest suite", "vacation home", "casa particular", "farm stay", "chalet",
    ]

    nature_keywords = [
        "cabin", "treehouse", "yurt", "tent", "dome", "earthen home", "barn", "campsite",
        "camper", "rv", "island", "boat", "houseboat",
    ]

    hotel_keywords = ["hotel", "hostel", "resort", "holiday park"]
    unique_keywords = ["train", "tiny home", "entire place"]

    for keyword in apartment_keywords:
        if keyword in text:
            return "apartment"

    for keyword in house_keywords:
        if keyword in text:
            return "house"

    for keyword in nature_keywords:
        if keyword in text:
            return "nature"

    for keyword in hotel_keywords:
        if keyword in text:
            return "hotel"

    for keyword in unique_keywords:
        if keyword in text:
            return "unique"

    return "unique"


def normalize_amenity_text(text):
    text = str(text).lower().strip()
    text = text.replace("-", " ")
    text = text.replace("/", " ")
    text = " ".join(text.split())
    return text


def compute_amenities_weight(value):
    if pd.isna(value):
        return 0

    try:
        amenities_list = ast.literal_eval(str(value))
    except Exception:
        return 0

    if not isinstance(amenities_list, list):
        return 0

    total = 0

    for item in amenities_list:
        if not isinstance(item, str):
            continue

        item_lower = normalize_amenity_text(item)
        matched = False

        for key in SORTED_AMENITY_KEYS:
            if key in item_lower:
                if key == "dryer" and "hair dryer" in item_lower:
                    continue
                total += AMENITIES_WEIGHTS[key]
                matched = True
                break

        if not matched:
            total += 1

    return total


def min_max_normalize(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    min_val = series.min()
    max_val = series.max()

    if pd.isna(min_val) or pd.isna(max_val) or max_val == min_val:
        return pd.Series(0.5, index=series.index)

    return (series - min_val) / (max_val - min_val)


def safe_median_fill(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    median_value = numeric.median()
    if pd.isna(median_value):
        median_value = 0
    return numeric.fillna(median_value)


def prepare_listing_features(listings_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    needed_cols = [
        "id",
        "property_type",
        "room_type",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "price",
        "amenities",
        "minimum_nights",
        "review_scores_rating",
    ]

    missing_needed = [c for c in needed_cols if c not in listings_raw.columns]
    if missing_needed:
        raise ValueError(f"Missing required columns in listings.csv: {missing_needed}")

    listings = listings_raw[needed_cols].copy()

    listings["price"] = listings["price"].apply(clean_price)
    listings["price"] = listings["price"].fillna(listings["price"].median())

    for col in ["accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]:
        listings[col] = safe_median_fill(listings[col])

    listings["review_scores_rating"] = pd.to_numeric(listings["review_scores_rating"], errors="coerce")
    listings["review_scores_rating"] = listings["review_scores_rating"].fillna(
        listings["review_scores_rating"].median()
    )

    listings["privacy_type"] = listings["property_type"].apply(get_privacy_type)
    listings["property_group"] = listings["property_type"].apply(get_property_group)
    listings["amenities_weight"] = listings["amenities"].apply(compute_amenities_weight)

    listings["price_norm"] = min_max_normalize(listings["price"])
    listings["accommodates_norm"] = min_max_normalize(listings["accommodates"])
    listings["bathrooms_norm"] = min_max_normalize(listings["bathrooms"])
    listings["bedrooms_norm"] = min_max_normalize(listings["bedrooms"])
    listings["beds_norm"] = min_max_normalize(listings["beds"])
    listings["minimum_nights_norm"] = min_max_normalize(listings["minimum_nights"])
    listings["amenities_weight_norm"] = min_max_normalize(listings["amenities_weight"])
    listings["review_scores_rating_norm"] = min_max_normalize(listings["review_scores_rating"])

    feature_cols = [
        "id",
        "privacy_type",
        "property_group",
        "price_norm",
        "accommodates_norm",
        "bathrooms_norm",
        "bedrooms_norm",
        "beds_norm",
        "minimum_nights_norm",
        "amenities_weight_norm",
        "review_scores_rating_norm",
    ]

    listings_model = listings[feature_cols].copy()
    listings_model = listings_model.rename(columns={
        "id": "property_id",
        "price_norm": "property_price_norm",
        "accommodates_norm": "property_accommodates_norm",
        "bathrooms_norm": "property_bathrooms_norm",
        "bedrooms_norm": "property_bedrooms_norm",
        "beds_norm": "property_beds_norm",
        "minimum_nights_norm": "property_minimum_nights_norm",
        "amenities_weight_norm": "property_amenities_weight_norm",
        "review_scores_rating_norm": "property_review_scores_rating_norm",
    })

    return listings, listings_model


def prepare_events(events_raw: pd.DataFrame, listings_model: pd.DataFrame) -> pd.DataFrame:
    required_event_cols = [
        "user_id",
        "user_group",
        "user_type",
        "property_id",
        "event_type",
        "event_age_days",
        "final_event_weight",
        "hidden_match_score",
    ]

    missing_cols = [col for col in required_event_cols if col not in events_raw.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in synthetic_browsing_events.csv: {missing_cols}")

    events = events_raw.copy()

    if "event_id" not in events.columns:
        events["event_id"] = np.arange(len(events))

    positive_events = ["save_property", "contact_host"]

    events["preference_score"] = pd.to_numeric(
        events["hidden_match_score"],
        errors="coerce",
    ).clip(0, 1)

    events["strong_interaction"] = events["event_type"].isin(positive_events).astype(int)

    events["property_id"] = events["property_id"].astype(str)
    listings_model["property_id"] = listings_model["property_id"].astype(str)

    event_property = events.merge(
        listings_model,
        on="property_id",
        how="left",
    )

    missing_rate = event_property["property_price_norm"].isna().mean()
    print(f"Missing property feature rate after join: {missing_rate:.6f}")

    if missing_rate > 0:
        event_property = event_property.dropna(subset=["property_price_norm"])

    return event_property


def build_user_features(event_property: pd.DataFrame) -> pd.DataFrame:
    user_features = event_property.groupby("user_id").agg(
        user_avg_price=("property_price_norm", "mean"),
        user_avg_accommodates=("property_accommodates_norm", "mean"),
        user_avg_bathrooms=("property_bathrooms_norm", "mean"),
        user_avg_bedrooms=("property_bedrooms_norm", "mean"),
        user_avg_beds=("property_beds_norm", "mean"),
        user_avg_minimum_nights=("property_minimum_nights_norm", "mean"),
        user_avg_amenities=("property_amenities_weight_norm", "mean"),
        user_avg_rating=("property_review_scores_rating_norm", "mean"),
        user_total_events=("event_id", "count"),
        user_strong_events=("strong_interaction", "sum"),
        user_avg_final_event_weight=("final_event_weight", "mean"),
        user_max_final_event_weight=("final_event_weight", "max"),
        user_days_since_last_event=("event_age_days", "min"),
    ).reset_index()

    user_features["user_strong_interaction_rate"] = (
        user_features["user_strong_events"] / user_features["user_total_events"]
    )

    return user_features


def create_visualisations(task, logger, listings: pd.DataFrame, events: pd.DataFrame, user_features: pd.DataFrame, model_df: pd.DataFrame):
    plot_bar_with_labels(
        events["event_type"].value_counts(),
        "Synthetic Browsing Event Type Distribution",
        "Event Type",
        "Number of Events",
        PLOT_DIR / "event_type_distribution.png",
        task,
        logger,
    )

    plot_bar_with_labels(
        events["user_group"].value_counts(),
        "Events by User Group",
        "User Group",
        "Number of Events",
        PLOT_DIR / "events_by_user_group.png",
        task,
        logger,
        rotation=30,
    )

    plot_bar_with_labels(
        events["user_type"].value_counts(),
        "Events by Synthetic User Type",
        "User Type",
        "Number of Events",
        PLOT_DIR / "events_by_user_type.png",
        task,
        logger,
    )

    age_bins = [0, 1, 3, 7, 14, 30, 60, 120, 365, np.inf]
    age_labels = [
        "0-1 days",
        "1-3 days",
        "3-7 days",
        "7-14 days",
        "14-30 days",
        "30-60 days",
        "60-120 days",
        "120-365 days",
        "365+ days",
    ]
    events_for_age = events.copy()
    events_for_age["event_age_bucket"] = pd.cut(
        pd.to_numeric(events_for_age["event_age_days"], errors="coerce"),
        bins=age_bins,
        labels=age_labels,
        include_lowest=True,
    )
    bucket_by_group = pd.crosstab(events_for_age["event_age_bucket"], events_for_age["user_group"])

    ax = bucket_by_group.plot(kind="bar", figsize=(10, 5))
    plt.title("Event Age Buckets by User Group")
    plt.xlabel("Event Age Bucket")
    plt.ylabel("Number of Events")
    plt.xticks(rotation=30, ha="right")
    for container in ax.containers:
        ax.bar_label(container, fontsize=8)
    report_current_figure(task, logger, "Event Age Buckets by User Group", "bar_chart", PLOT_DIR / "event_age_buckets_by_user_group.png")

    plot_bar_with_labels(
        listings["property_group"].value_counts(),
        "Property Group Distribution",
        "Property Group",
        "Number of Listings",
        PLOT_DIR / "property_group_distribution.png",
        task,
        logger,
        rotation=30,
    )

    plot_hist(
        listings["price"],
        "Raw Price Distribution",
        "Price",
        "Number of Listings",
        PLOT_DIR / "raw_price_distribution.png",
        task,
        logger,
        bins=50,
    )

    price_cap = listings["price"].quantile(0.99)
    plot_hist(
        listings.loc[listings["price"] <= price_cap, "price"],
        "Price Distribution Excluding Top 1% Outliers",
        "Price",
        "Number of Listings",
        PLOT_DIR / "price_distribution_excluding_top_1_percent.png",
        task,
        logger,
        bins=50,
    )

    plot_hist(
        listings["amenities_weight"],
        "Amenities Weight Distribution",
        "Amenities Weight",
        "Number of Listings",
        PLOT_DIR / "amenities_weight_distribution.png",
        task,
        logger,
        bins=50,
    )

    plot_hist(
        events["preference_score"],
        "Continuous Preference Score Distribution",
        "Preference Score",
        "Number of Events",
        PLOT_DIR / "continuous_preference_score_distribution.png",
        task,
        logger,
        bins=40,
    )

    plot_hist(
        user_features["user_total_events"],
        "Number of Browsing Events per User",
        "Total Events",
        "Number of Users",
        PLOT_DIR / "user_total_events_distribution.png",
        task,
        logger,
        bins=30,
    )

    plot_hist(
        user_features["user_strong_interaction_rate"],
        "User Strong Interaction Rate",
        "Strong Interaction Rate",
        "Number of Users",
        PLOT_DIR / "user_strong_interaction_rate_distribution.png",
        task,
        logger,
        bins=30,
    )

    plt.figure(figsize=(8, 4))
    plt.scatter(
        user_features["user_total_events"],
        user_features["user_strong_interaction_rate"],
        alpha=0.5,
    )
    plt.title("User Activity vs Strong Interaction Rate")
    plt.xlabel("Total Events")
    plt.ylabel("Strong Interaction Rate")
    report_current_figure(task, logger, "User Activity vs Strong Interaction Rate", "scatter", PLOT_DIR / "user_activity_vs_strong_interaction_rate.png")

    plot_hist(
        model_df[TARGET_COL],
        "Regression Target Distribution",
        "Preference Score",
        "Number of Samples",
        PLOT_DIR / "regression_target_distribution.png",
        task,
        logger,
        bins=40,
    )


def main():
    task = Task.init(
        project_name=PROJECT_NAME,
        task_name=TASK_NAME,
    )
    logger = task.get_logger()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    listings_path = download_artifact(
        RAW_DATA_PROJECT_NAME,
        RAW_DATA_TASK_NAME,
        LISTINGS_ARTIFACT_NAME,
    )
    events_path = download_artifact(
        RAW_DATA_PROJECT_NAME,
        RAW_DATA_TASK_NAME,
        EVENTS_ARTIFACT_NAME,
    )

    listings_raw = pd.read_csv(listings_path)
    events_raw = pd.read_csv(events_path)

    print(f"Raw listings shape: {listings_raw.shape}")
    print(f"Synthetic events shape: {events_raw.shape}")

    listings, listings_model = prepare_listing_features(listings_raw)
    event_property = prepare_events(events_raw, listings_model)
    user_features = build_user_features(event_property)

    training_df = event_property.merge(
        user_features,
        on="user_id",
        how="left",
    )

    model_df = training_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]].copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna()

    feature_schema = {
        "target_col": TARGET_COL,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "final_score_example": "overall_score = 0.4 * review_quality_score + 0.6 * user_preference_score",
    }

    listings_model.to_csv(LISTING_FEATURES_PATH, index=False)
    user_features.to_csv(USER_FEATURES_PATH, index=False)
    training_df.to_csv(TRAINING_TABLE_PATH, index=False)
    model_df.to_csv(MODEL_DATASET_PATH, index=False)

    with open(FEATURE_SCHEMA_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2)

    logger.report_table(
        title="Dataset Summary",
        series="Shapes",
        iteration=0,
        table_plot=pd.DataFrame([
            {"dataset": "raw_listings", "rows": listings_raw.shape[0], "columns": listings_raw.shape[1]},
            {"dataset": "raw_events", "rows": events_raw.shape[0], "columns": events_raw.shape[1]},
            {"dataset": "listing_features", "rows": listings_model.shape[0], "columns": listings_model.shape[1]},
            {"dataset": "event_property_joined", "rows": event_property.shape[0], "columns": event_property.shape[1]},
            {"dataset": "user_features", "rows": user_features.shape[0], "columns": user_features.shape[1]},
            {"dataset": "model_dataset", "rows": model_df.shape[0], "columns": model_df.shape[1]},
        ]),
    )

    logger.report_table(
        title="Preference Score Summary",
        series="describe",
        iteration=0,
        table_plot=model_df[TARGET_COL].describe().reset_index().rename(columns={"index": "stat", TARGET_COL: "value"}),
    )

    logger.report_scalar("rows", "model_dataset", model_df.shape[0], iteration=0)
    logger.report_scalar("users", "unique_users", training_df["user_id"].nunique(), iteration=0)
    logger.report_scalar("properties", "unique_properties", training_df["property_id"].nunique(), iteration=0)

    create_visualisations(task, logger, listings, event_property, user_features, model_df)

    task.upload_artifact(name="preference_training_table", artifact_object=str(TRAINING_TABLE_PATH))
    task.upload_artifact(name="preference_model_dataset", artifact_object=str(MODEL_DATASET_PATH))
    task.upload_artifact(name="user_features", artifact_object=str(USER_FEATURES_PATH))
    task.upload_artifact(name="listing_model_features", artifact_object=str(LISTING_FEATURES_PATH))
    task.upload_artifact(name="feature_schema", artifact_object=str(FEATURE_SCHEMA_PATH))

    print("Step 1 complete")
    print(f"Training table shape: {training_df.shape}")
    print(f"Model dataset shape: {model_df.shape}")
    print(f"User features shape: {user_features.shape}")


if __name__ == "__main__":
    main()
