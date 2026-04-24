import os
from clearml import Task

PROJECT_NAME = "AI Studio User Preference"
TASK_NAME = "User Preference Raw Dataset v1"

LISTINGS_FILE = "dataset/listings.csv"
EVENTS_FILE = "dataset/synthetic_browsing_events.csv"


def main():
    missing_files = [path for path in [LISTINGS_FILE, EVENTS_FILE] if not os.path.exists(path)]
    if missing_files:
        raise FileNotFoundError(
            "Missing required input file(s): " + ", ".join(missing_files)
        )

    task = Task.init(
        project_name=PROJECT_NAME,
        task_name=TASK_NAME,
    )

    task.upload_artifact(
        name="listings_csv",
        artifact_object=LISTINGS_FILE,
    )

    task.upload_artifact(
        name="synthetic_browsing_events_csv",
        artifact_object=EVENTS_FILE,
    )

    print("Uploaded listings.csv and synthetic_browsing_events.csv to ClearML successfully")


if __name__ == "__main__":
    main()
