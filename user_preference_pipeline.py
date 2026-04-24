from clearml import Task
from clearml.automation.controller import PipelineController

PROJECT_NAME = "AI Studio User Preference"
PIPELINE_TASK_NAME = "User Preference Regression Pipeline v1"


def run_pipeline():
    pipe = PipelineController(
        project=PROJECT_NAME,
        name=PIPELINE_TASK_NAME,
        version="1.0",
        add_pipeline_tags=True,
    )

    pipe.set_default_execution_queue("tasks")

    pipe.add_step(
        name="step1_build_training_dataset",
        base_task_project=PROJECT_NAME,
        base_task_name="User Preference Step 1 Build Training Dataset v1",
        execution_queue="tasks",
    )

    pipe.add_step(
        name="step2_train_regression_models",
        base_task_project=PROJECT_NAME,
        base_task_name="User Preference Step 2 Train Regression Models v1",
        parents=["step1_build_training_dataset"],
        execution_queue="tasks",
    )

    pipe.start(queue="pipeline_controller")
    print("User preference regression pipeline started successfully")


if __name__ == "__main__":
    Task.init(
        project_name=PROJECT_NAME,
        task_name="User Preference Pipeline Launcher v1",
    )
    run_pipeline()
