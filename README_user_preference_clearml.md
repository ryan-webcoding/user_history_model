# User Preference Regression Model ClearML Scripts

ClearML project name used by all scripts:

```text
AI Studio User Preference
```

This folder converts the user preference regression notebook into ClearML-friendly Python scripts.

## Files

1. `user_preference_upload_raw_data.py`
   - Uploads `data/listings.csv` and `data/synthetic_browsing_events.csv` to ClearML.
   - Creates the raw dataset task: `User Preference Raw Dataset v1`.

2. `user_preference_s1_build_training_dataset.py`
   - Downloads the two raw CSV artifacts from ClearML.
   - Builds listing features, joins events with property features, aggregates user history features, and creates the final regression dataset.
   - Uses `hidden_match_score` as the continuous target `preference_score`.
   - Uploads dataset artifacts and plots visualisations to ClearML.

3. `user_preference_s2_train_regression_models.py`
   - Downloads the model dataset artifact from Step 1.
   - Trains multiple regression models.
   - Evaluates models using MSE, RMSE, MAE, and R².
   - Plots model-comparison charts, actual vs predicted, residual plots, and feature importance when available.
   - Saves the best model as a ClearML artifact.

4. `user_preference_pipeline.py`
   - Runs Step 1 and Step 2 in a ClearML pipeline.
   - Uses the queue names `pipeline_controller` and `tasks`, matching the existing Model 1 structure.

5. `requirements_user_preference.txt`
   - Minimal dependencies.

## Expected local data layout

```text
project_folder/
  data/
    listings.csv
    synthetic_browsing_events.csv
  user_preference_upload_raw_data.py
  user_preference_s1_build_training_dataset.py
  user_preference_s2_train_regression_models.py
  user_preference_pipeline.py
```

## First-time manual run

Run these once so the base ClearML tasks/artifacts exist:

```bash
python user_preference_upload_raw_data.py
python user_preference_s1_build_training_dataset.py
python user_preference_s2_train_regression_models.py
```

## Pipeline run

After the base tasks exist, start ClearML agents:

```bash
clearml-agent daemon --queue pipeline_controller
clearml-agent daemon --queue tasks
```

Then run:

```bash
python user_preference_pipeline.py
```

## Model output

The final model artifact is:

```text
best_user_preference_model_refit_full_dataset
```

For inference, load the model and use:

```python
user_preference_score = model.predict(candidate_rows).clip(0, 1)
overall_score = 0.4 * review_quality_score + 0.6 * user_preference_score
```

Note: in the final backend, `review_quality_score` should ideally come from Model 1, where missing `review_scores_rating` values are filled by the review-score prediction model.
