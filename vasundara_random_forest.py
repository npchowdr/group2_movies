import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

df = pd.read_csv("data/movie_roi_tmdb.csv")


# ------------------------------------------------------------
# Keep movies with valid ROI
# ------------------------------------------------------------

df = df[
    df["no_reported_box_office"] == False
].copy()

df = df.replace([np.inf, -np.inf], np.nan)
# ------------------------------------------------------------
# Prepare TMDB features
# ------------------------------------------------------------

# Clean movie certification values
df["us_certification"] = (
    df["us_certification"]
    .astype("string")
    .str.strip()
    .fillna("Unknown")
)

# Convert certification categories into 0/1 columns
certification_columns = pd.get_dummies(
    df["us_certification"],
    prefix="cert",
    dtype=int,
)

df = pd.concat(
    [df, certification_columns],
    axis=1,
)

# Extra movie characteristics from TMDB
tmdb_flag_columns = [
    "is_sequel",
    "based_on_book",
    "based_on_true_story",
    "based_on_comic",
    "based_on_video_game",
    "is_remake",
]

for column in tmdb_flag_columns:
    df[column] = df[column].fillna(False).astype(int)


# ------------------------------------------------------------
# Features
# ------------------------------------------------------------

genre_columns = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "Thriller",
    "War",
    "Western",
]

certification_features = list(
    certification_columns.columns
)

features = [
    "production_budget",
    "month",
    "runtime",
] + genre_columns + tmdb_flag_columns + certification_features

# ------------------------------------------------------------
# Bust and Breakout Labels
# ------------------------------------------------------------

df["gross_multiple"] = (
    df["worldwide_gross"] /
    df["production_budget"]
)

df["bust"] = (
    df["gross_multiple"] < 1
).astype(int)

df["breakout"] = (
    df["gross_multiple"] >= 6
).astype(int)


print("\nBust Distribution")
print("-----------------")
print(df["bust"].value_counts())

print("\nBust Percentage")
print(
    (df["bust"].mean() * 100).round(2),
    "%"
)


print("\nBreakout Distribution")
print("---------------------")
print(df["breakout"].value_counts())

print("\nBreakout Percentage")
print(
    (df["breakout"].mean() * 100).round(2),
    "%"
)


# Keep only rows needed for modeling
model_df = df[
    ["movie", "year", "roi", "bust", "breakout"] + features
].dropna().copy()

# ------------------------------------------------------------
# Train / Test split by year
# ------------------------------------------------------------

train_df = model_df[
    model_df["year"].between(2010, 2016)
].copy()

test_df = model_df[
    model_df["year"].isin([2017, 2018])
].copy()


X_train = train_df[features]
y_train = train_df["roi"]

X_test = test_df[features]
y_test = test_df["roi"]


print("Training movies:", len(train_df))
print("Testing movies:", len(test_df))


# ------------------------------------------------------------
# Random Forest model
# ------------------------------------------------------------

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=3,
)

model.fit(X_train, y_train)


# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------

y_pred = model.predict(X_test)


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

mae = mean_absolute_error(
    y_test,
    y_pred,
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred,
    )
)

r2 = r2_score(
    y_test,
    y_pred,
)


print("\nRandom Forest Results")
print("---------------------")
print(f"MAE:  {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²:   {r2:.3f}")


# ------------------------------------------------------------
# Feature Importance
# ------------------------------------------------------------

importance_df = pd.DataFrame(
    {
        "Feature": features,
        "Importance": model.feature_importances_,
    }
)

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False,
)

print("\nTop Features")
print("---------------------")
print(
    importance_df.head(10).to_string(index=False)
)
# ------------------------------------------------------------
# Actual vs Predicted ROI Results
# ------------------------------------------------------------

results_df = test_df[
    ["movie", "year"]
].copy()

results_df["Actual ROI"] = y_test.values
results_df["Predicted ROI"] = y_pred

results_df["Absolute Error"] = abs(
    results_df["Actual ROI"] -
    results_df["Predicted ROI"]
)

print("\nActual vs Predicted ROI")
print("-----------------------")

print(
    results_df.head(15).to_string(
        index=False
    )
)


# ------------------------------------------------------------
# Largest Prediction Errors
# ------------------------------------------------------------

largest_errors = results_df.sort_values(
    "Absolute Error",
    ascending=False,
)

print("\nMovies with Largest Prediction Errors")
print("-------------------------------------")

print(
    largest_errors.head(10).to_string(
        index=False
    )
)


# ------------------------------------------------------------
# Actual vs Predicted ROI Plot
# ------------------------------------------------------------

fig = px.scatter(
    results_df,
    x="Actual ROI",
    y="Predicted ROI",
    hover_name="movie",
    hover_data=["year", "Absolute Error"],
    title="Random Forest: Actual ROI vs Predicted ROI",
)

# Reference line for perfect predictions
minimum = min(
    results_df["Actual ROI"].min(),
    results_df["Predicted ROI"].min(),
)

maximum = max(
    results_df["Actual ROI"].max(),
    results_df["Predicted ROI"].max(),
)

fig.add_shape(
    type="line",
    x0=minimum,
    y0=minimum,
    x1=maximum,
    y1=maximum,
    line=dict(
        dash="dash"
    ),
)

fig.update_layout(
    xaxis_title="Actual ROI",
    yaxis_title="Predicted ROI",
)

fig.write_html(
    "actual_vs_predicted_roi.html",
    auto_open=False
)
# ------------------------------------------------------------
# Random Forest Bust Classifier
# ------------------------------------------------------------

# Target for bust prediction
y_train_bust = train_df["bust"]
y_test_bust = test_df["bust"]


# Build the classifier
bust_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=3,
    class_weight="balanced",
)


# Train the classifier
bust_model.fit(
    X_train,
    y_train_bust,
)


# Predict bust / not bust
bust_pred = bust_model.predict(
    X_test
)


# Predict probability of bust
bust_prob = bust_model.predict_proba(
    X_test
)[:, 1]
# ------------------------------------------------------------
# Bust Threshold Comparison
# ------------------------------------------------------------

threshold_results = []

for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:

    threshold_pred = (
        bust_prob >= threshold
    ).astype(int)

    threshold_precision = precision_score(
        y_test_bust,
        threshold_pred,
        zero_division=0,
    )

    threshold_recall = recall_score(
        y_test_bust,
        threshold_pred,
        zero_division=0,
    )

    threshold_f1 = f1_score(
        y_test_bust,
        threshold_pred,
        zero_division=0,
    )

    threshold_results.append({
        "Threshold": threshold,
        "Precision": round(threshold_precision, 3),
        "Recall": round(threshold_recall, 3),
        "F1 Score": round(threshold_f1, 3),
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nBust Threshold Comparison")
print("-------------------------")
print(threshold_df.to_string(index=False))

# Find the threshold with the highest F1 score
best_row = threshold_df.loc[
    threshold_df["F1 Score"].idxmax()
]

print("\nBest Bust Threshold")
print("-------------------")
print(f"Threshold: {best_row['Threshold']:.2f}")
print(f"Precision: {best_row['Precision']:.3f}")
print(f"Recall:    {best_row['Recall']:.3f}")
print(f"F1 Score:  {best_row['F1 Score']:.3f}")

# ------------------------------------------------------------
# Bust Classifier Evaluation
# ------------------------------------------------------------

bust_accuracy = accuracy_score(
    y_test_bust,
    bust_pred,
)

bust_precision = precision_score(
    y_test_bust,
    bust_pred,
    zero_division=0,
)

bust_recall = recall_score(
    y_test_bust,
    bust_pred,
    zero_division=0,
)

bust_f1 = f1_score(
    y_test_bust,
    bust_pred,
    zero_division=0,
)

bust_cm = confusion_matrix(
    y_test_bust,
    bust_pred,
)


print("\nBust Classifier Results")
print("-----------------------")

print(
    f"Accuracy:  {bust_accuracy:.3f}"
)

print(
    f"Precision: {bust_precision:.3f}"
)

print(
    f"Recall:    {bust_recall:.3f}"
)

print(
    f"F1 Score:  {bust_f1:.3f}"
)


print("\nBust Confusion Matrix")
print("---------------------")

print(bust_cm)


# ------------------------------------------------------------
# Bust Probability Results
# ------------------------------------------------------------

bust_results = test_df[
    ["movie", "year", "bust"]
].copy()

bust_results["Predicted Bust"] = (
    bust_pred
)

bust_results["Bust Probability"] = (
    bust_prob
)

bust_results = bust_results.sort_values(
    "Bust Probability",
    ascending=False,
)


print("\nMovies with Highest Predicted Bust Risk")
print("---------------------------------------")

print(
    bust_results.head(15).to_string(
        index=False
    )
)
# ------------------------------------------------------------
# Random Forest Breakout Classifier
# ------------------------------------------------------------

# Target for breakout prediction
y_train_breakout = train_df["breakout"]
y_test_breakout = test_df["breakout"]


# Build the breakout classifier
breakout_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=3,
    class_weight="balanced",
)


# Train the classifier
breakout_model.fit(
    X_train,
    y_train_breakout,
)


# Predict breakout / not breakout
breakout_pred = breakout_model.predict(
    X_test
)


# Predict probability of breakout
breakout_prob = breakout_model.predict_proba(
    X_test
)[:, 1]


# ------------------------------------------------------------
# Breakout Classifier Evaluation
# ------------------------------------------------------------

breakout_accuracy = accuracy_score(
    y_test_breakout,
    breakout_pred,
)

breakout_precision = precision_score(
    y_test_breakout,
    breakout_pred,
    zero_division=0,
)

breakout_recall = recall_score(
    y_test_breakout,
    breakout_pred,
    zero_division=0,
)

breakout_f1 = f1_score(
    y_test_breakout,
    breakout_pred,
    zero_division=0,
)

breakout_cm = confusion_matrix(
    y_test_breakout,
    breakout_pred,
)


print("\nBreakout Classifier Results")
print("---------------------------")

print(
    f"Accuracy:  {breakout_accuracy:.3f}"
)

print(
    f"Precision: {breakout_precision:.3f}"
)

print(
    f"Recall:    {breakout_recall:.3f}"
)

print(
    f"F1 Score:  {breakout_f1:.3f}"
)


print("\nBreakout Confusion Matrix")
print("-------------------------")

print(breakout_cm)


# ------------------------------------------------------------
# Breakout Probability Results
# ------------------------------------------------------------

breakout_results = test_df[
    ["movie", "year", "breakout"]
].copy()

breakout_results["Predicted Breakout"] = (
    breakout_pred
)

breakout_results["Breakout Probability"] = (
    breakout_prob
)

breakout_results = breakout_results.sort_values(
    "Breakout Probability",
    ascending=False,
)


print("\nMovies with Highest Predicted Breakout Potential")
print("-----------------------------------------------")

print(
    breakout_results.head(15).to_string(
        index=False
    )
)
comparison = pd.DataFrame({
    "Metric": [
        "ROI MAE",
        "ROI RMSE",
        "ROI R²",
        "Bust Accuracy",
        "Bust Precision",
        "Bust Recall",
        "Bust F1",
        "Breakout Accuracy",
        "Breakout Precision",
        "Breakout Recall",
        "Breakout F1"
    ],

    "Previous Model": [
        3.023,
        5.321,
        0.089,
        0.655,
        0.299,
        0.411,
        0.346,
        0.734,
        0.397,
        0.418,
        0.407
    ],

    "TMDB Model": [
        2.888,
        4.964,
        0.207,
        0.671,
        0.304,
        0.375,
        0.336,
        0.770,
        0.468,
        0.400,
        0.431
    ]
})

print("\nRandom Forest Model Comparison")
print("------------------------------")
print(comparison.to_string(index=False))