# ---------------------------------------------------------
# Project Name : Loan Default Prediction System
# Description  : Predicts whether a loan applicant is likely
#                to default using Random Forest and
#                Gradient Boosting classification models.
#
# Author       : Shubham Sachin Dhawale
# Dataset      : Loan Default Dataset (Kaggle)
# Target       : Status (0 = No Default, 1 = Default)
# ---------------------------------------------------------

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
from sklearn.utils.class_weight import compute_sample_weight


# ---------------------------------------------------------
# Function Name : load_dataset
# Description   : Loads the loan dataset from upload or data folder.
# Input         : CSV file path or uploaded file.
# Output        : Pandas DataFrame
# ---------------------------------------------------------

def load_dataset(file):

    if file is not None:
        file.seek(0)
        df = pd.read_csv(file)

    else:
        dataset_path = os.path.join("data", "Loan_Default.csv")

        if not os.path.exists(dataset_path):
            return None

        df = pd.read_csv(dataset_path)

    return df


# ---------------------------------------------------------
# Function Name : clean_dataset
# Description   : Cleans the dataset and prepares the target.
# Input         : Raw DataFrame
# Output        : Cleaned DataFrame
# ---------------------------------------------------------

def clean_dataset(df):

    df = df.copy()

    # Clean column names
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(" ", "_")
    )

    # Remove duplicate records
    df = df.drop_duplicates()

    # Replace common missing-value indicators
    df = df.replace(
        ["NA", "N/A", "na", "null", "None", "?", ""],
        np.nan
    )

    # Convert target column to numeric
    df["Status"] = pd.to_numeric(
        df["Status"], errors="coerce"
    )

    # Remove records with missing target
    df = df.dropna(subset=["Status"])

    # Keep only valid target classes
    df = df[df["Status"].isin([0, 1])]

    df["Status"] = df["Status"].astype(int)

    return df


# ---------------------------------------------------------
# Function Name : prepare_data
# Description   : Separates input features and target column.
# Input         : Cleaned DataFrame
# Output        : X (Features), y (Target)
# ---------------------------------------------------------

def prepare_data(df):

    X = df.drop(columns=["Status"], errors="ignore")

    y = df["Status"]

    # Remove identifier columns
    id_columns = [
        col for col in X.columns
        if col.lower() in ["id", "loanid", "member_id"]
        or col.lower().startswith("unnamed")
    ]

    X = X.drop(columns=id_columns, errors="ignore")

    # Remove columns having only one unique value
    constant_columns = [
        col for col in X.columns
        if X[col].nunique(dropna=False) <= 1
    ]

    X = X.drop(columns=constant_columns, errors="ignore")

    return X, y


# ---------------------------------------------------------
# Function Name : create_preprocessor
# Description   : Handles missing values and categorical data.
# Input         : Feature DataFrame
# Output        : ColumnTransformer object
# ---------------------------------------------------------

def create_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns)
        ],
        remainder="drop"
    )

    return preprocessor


# ---------------------------------------------------------
# Function Name : train_models
# Description   : Trains Random Forest and Gradient Boosting.
# Input         : X (Features), y (Target)
# Output        : Trained models and test data
# ---------------------------------------------------------

def train_models(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    preprocessor = create_preprocessor(X)

    # Handle class imbalance using sample weights
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    # Random Forest Model
    random_forest = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ))
        ]
    )

    random_forest.fit(X_train, y_train)

    # Gradient Boosting Model
    gradient_boosting = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X)),
            ("classifier", GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42
            ))
        ]
    )

    gradient_boosting.fit(
        X_train,
        y_train,
        classifier__sample_weight=sample_weights
    )

    return (
        random_forest,
        gradient_boosting,
        X_train,
        X_test,
        y_train,
        y_test
    )


# ---------------------------------------------------------
# Function Name : evaluate_model
# Description   : Calculates classification performance metrics.
# Input         : Trained model, X_test, y_test
# Output        : Dictionary containing evaluation metrics
# ---------------------------------------------------------

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probabilities)

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    }


# ---------------------------------------------------------
# Function Name : show_confusion_matrix
# Description   : Displays the confusion matrix.
# Input         : Trained model, X_test, y_test
# Output        : Confusion matrix visualization
# ---------------------------------------------------------

def show_confusion_matrix(model, X_test, y_test):

    predictions = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots()

    ax.imshow(cm)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Actual Values")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["No Default", "Default"])
    ax.set_yticklabels(["No Default", "Default"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center"
            )

    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------
# Function Name : show_feature_importance
# Description   : Displays the important prediction features.
# Input         : Trained model
# Output        : Feature importance chart
# ---------------------------------------------------------

def show_feature_importance(model):

    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]

    importance = classifier.feature_importances_

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax.set_title("Top 15 Important Features")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()

    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------
# Function Name : predict_loan_status
# Description   : Predicts default risk for a new applicant.
# Input         : Trained model and applicant details
# Output        : Predicted class and default probability
# ---------------------------------------------------------

def predict_loan_status(model, applicant_data):

    prediction = model.predict(applicant_data)[0]

    probability = model.predict_proba(
        applicant_data
    )[0][list(model.classes_).index(1)]

    return prediction, probability


# ---------------------------------------------------------
# STREAMLIT APPLICATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Loan Default Prediction System",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Default Prediction System")

st.write(
    "Predict loan repayment risk using "
    "Random Forest and Gradient Boosting models."
)

st.sidebar.header("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload another loan CSV (optional)",
    type=["csv"]
)

# Load dataset
df = load_dataset(uploaded_file)

if df is None:

    st.warning(
        "Dataset not found. Download Loan_Default.csv "
        "and place it inside the data folder, or upload a CSV in the sidebar."
    )

    st.stop()

# Normalize column names before validating target column
df.columns = df.columns.astype(str).str.strip().str.replace(" ", "_")

if "Status" not in df.columns:

    st.error("The dataset must contain a Status target column.")

    st.stop()

df = clean_dataset(df)

X, y = prepare_data(df)

if X.empty or y.nunique() < 2:

    st.error("The dataset does not contain enough valid data.")

    st.stop()


# Reset trained models when the active dataset changes
dataset_signature = (
    uploaded_file.name if uploaded_file is not None else "Loan_Default.csv",
    len(df),
    tuple(X.columns)
)

if st.session_state.get("dataset_signature") != dataset_signature:
    st.session_state.pop("models", None)
    st.session_state["dataset_signature"] = dataset_signature


# Dataset overview
tab1, tab2, tab3 = st.tabs([
    "Dataset Overview",
    "Model Evaluation",
    "Loan Prediction"
])


# ---------------------------------------------------------
# TAB 1 : DATASET OVERVIEW
# ---------------------------------------------------------

with tab1:

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")

    col2.metric("Total Features", X.shape[1])

    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.write("### Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

    st.write("### Loan Default Distribution")

    distribution = y.value_counts().sort_index()

    fig, ax = plt.subplots()

    ax.bar(
        ["No Default", "Default"],
        [
            distribution.get(0, 0),
            distribution.get(1, 0)
        ]
    )

    ax.set_ylabel("Number of Records")
    ax.set_title("Loan Default Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.write("### Dataset Statistics")

    st.dataframe(df.describe(include="all").T)


# ---------------------------------------------------------
# MODEL TRAINING
# ---------------------------------------------------------

if st.button("Train Machine Learning Models"):

    with st.spinner("Training models. Please wait..."):

        results = train_models(X, y)

        st.session_state["models"] = results

    st.success("Both models trained successfully!")


# ---------------------------------------------------------
# TAB 2 : MODEL EVALUATION
# ---------------------------------------------------------

with tab2:

    st.subheader("Model Performance Evaluation")

    if "models" not in st.session_state:

        st.info("Click 'Train Machine Learning Models' to begin.")

    else:

        (
            rf_model,
            gb_model,
            X_train,
            X_test,
            y_train,
            y_test
        ) = st.session_state["models"]

        rf_metrics = evaluate_model(
            rf_model, X_test, y_test
        )

        gb_metrics = evaluate_model(
            gb_model, X_test, y_test
        )

        comparison = pd.DataFrame({
            "Metric": rf_metrics.keys(),
            "Random Forest": rf_metrics.values(),
            "Gradient Boosting": gb_metrics.values()
        })

        st.write("### Model Comparison")

        st.dataframe(
            comparison.set_index("Metric").style.format("{:.4f}"),
            use_container_width=True
        )

        st.write("### Confusion Matrix")

        selected_model = st.selectbox(
            "Select Model",
            ["Random Forest", "Gradient Boosting"]
        )

        if selected_model == "Random Forest":

            show_confusion_matrix(
                rf_model, X_test, y_test
            )

            st.write("### Feature Importance")

            show_feature_importance(rf_model)

        else:

            show_confusion_matrix(
                gb_model, X_test, y_test
            )

            st.write("### Feature Importance")

            show_feature_importance(gb_model)


# ---------------------------------------------------------
# TAB 3 : LOAN PREDICTION
# ---------------------------------------------------------

with tab3:

    st.subheader("Predict Loan Default Risk")

    if "models" not in st.session_state:

        st.info("Train the models before making predictions.")

    else:

        rf_model = st.session_state["models"][0]
        gb_model = st.session_state["models"][1]
        X_train = st.session_state["models"][2]

        selected_model_name = st.selectbox(
            "Choose Prediction Model",
            ["Random Forest", "Gradient Boosting"]
        )

        if selected_model_name == "Random Forest":
            model = rf_model
        else:
            model = gb_model

        st.write(
            "Enter applicant details. Fields start with "
            "a typical value from the training dataset."
        )

        applicant = {}

        with st.form("loan_prediction_form"):

            for column in X_train.columns:

                series = X_train[column]

                if pd.api.types.is_numeric_dtype(series):

                    default_value = series.median()

                    if pd.isna(default_value):
                        default_value = 0

                    applicant[column] = st.number_input(
                        column.replace("_", " "),
                        value=float(default_value)
                    )

                else:

                    options = (
                        series.dropna()
                        .astype(str)
                        .value_counts()
                        .index.tolist()
                    )

                    if not options:
                        options = ["Unknown"]

                    applicant[column] = st.selectbox(
                        column.replace("_", " "),
                        options
                    )

            submit_prediction = st.form_submit_button(
                "Predict Loan Status"
            )

        if submit_prediction:

            applicant_df = pd.DataFrame(
                [applicant],
                columns=X_train.columns
            )

            prediction, probability = predict_loan_status(
                model,
                applicant_df
            )

            st.write("### Prediction Result")

            st.metric(
                "Estimated Default Probability",
                f"{probability * 100:.2f}%"
            )

            if prediction == 1:

                st.error(
                    "The model predicts a possible loan default."
                )

            else:

                st.success(
                    "The model predicts no loan default."
                )

            st.caption(
                "This is a machine-learning prediction, not an "
                "actual lending decision or guarantee of repayment."
            )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Loan Default Prediction System | "
    "Random Forest | Gradient Boosting | Streamlit"
)
