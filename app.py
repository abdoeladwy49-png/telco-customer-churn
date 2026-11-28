import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_validate, train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="Telco Churn Analytics", page_icon="📡", layout="wide")
st.markdown("""
<style>
[data-testid="stMetric"] { background: #f7f9fc; border: 1px solid #e8edf5; padding: 16px; border-radius: 10px; }
.block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_default():
    return pd.read_csv("Telco-Customer-Churn.csv")


def clean_data(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if df["SeniorCitizen"].dtype != "object":
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def make_preprocessor():
    numerical = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaperlessBilling", "PaymentMethod"
    ]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numerical),
        ("cat", categorical_pipe, categorical)
    ])


@st.cache_resource
def train_models(_df):
    X = _df.drop(columns=["Churn"])
    y = _df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = make_preprocessor()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "precision": "precision",
               "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}

    candidates = {
        "Dummy baseline": DummyClassifier(strategy="most_frequent"),
        "Default logistic": LogisticRegression(random_state=42, max_iter=1000),
        "Balanced logistic": LogisticRegression(
            class_weight="balanced", random_state=42, max_iter=1000
        )
    }

    cv_rows = []
    training_rows = []
    test_rows = []
    fitted = {}

    for name, classifier in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline

        cv_result = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring
        )
        cv_rows.append({
            "Model": name,
            **{f"{metric}": cv_result[f"test_{metric}"].mean()
               for metric in scoring},
            **{f"{metric} Std": cv_result[f"test_{metric}"].std()
               for metric in scoring}
        })

        train_pred = pipeline.predict(X_train)
        train_proba = pipeline.predict_proba(X_train)[:, 1]
        training_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_train, train_pred),
            "Precision": precision_score(y_train, train_pred, zero_division=0),
            "Recall": recall_score(y_train, train_pred, zero_division=0),
            "F1": f1_score(y_train, train_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_train, train_proba)
        })

        test_pred = pipeline.predict(X_test)
        test_proba = pipeline.predict_proba(X_test)[:, 1]
        test_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, test_pred),
            "Precision": precision_score(y_test, test_pred, zero_division=0),
            "Recall": recall_score(y_test, test_pred, zero_division=0),
            "F1": f1_score(y_test, test_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, test_proba)
        })

    tuned = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(
            class_weight="balanced", random_state=42, max_iter=1000
        ))
    ])
    grid = GridSearchCV(
        tuned,
        {"classifier__C": [0.01, 0.1, 1.0, 10.0],
         "classifier__penalty": ["l2"]},
        cv=cv, scoring="f1", n_jobs=-1
    )
    grid.fit(X_train, y_train)
    fitted["Tuned balanced"] = grid.best_estimator_

    train_pred = grid.predict(X_train)
    train_proba = grid.predict_proba(X_train)[:, 1]
    training_rows.append({
        "Model": "Tuned balanced",
        "Accuracy": accuracy_score(y_train, train_pred),
        "Precision": precision_score(y_train, train_pred, zero_division=0),
        "Recall": recall_score(y_train, train_pred, zero_division=0),
        "F1": f1_score(y_train, train_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_train, train_proba)
    })

    test_pred = grid.predict(X_test)
    test_proba = grid.predict_proba(X_test)[:, 1]
    test_rows.append({
        "Model": "Tuned balanced",
        "Accuracy": accuracy_score(y_test, test_pred),
        "Precision": precision_score(y_test, test_pred, zero_division=0),
        "Recall": recall_score(y_test, test_pred, zero_division=0),
        "F1": f1_score(y_test, test_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, test_proba)
    })

    return (X_train, X_test, y_train, y_test, cv_rows, training_rows,
            test_rows, fitted, grid)


st.title("📡 Telco Customer Churn Analytics")
st.caption("EDA, model comparison, cross-validation, and business insights")

uploaded = st.sidebar.file_uploader("Upload a Telco CSV", type=["csv"])
if uploaded is not None:
    df_raw = pd.read_csv(uploaded)
else:
    df_raw = load_default()

required = {"Churn", "TotalCharges"}
if not required.issubset(df_raw.columns):
    st.error("The CSV must contain `Churn` and `TotalCharges` columns.")
    st.stop()

df = clean_data(df_raw)

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "EDA", "Outliers", "Model Results", "Predict Customer"]
)

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churned", f"{int(df['Churn'].sum()):,}")
    c3.metric("Churn rate", f"{df['Churn'].mean():.1%}")
    c4.metric("Missing TotalCharges", int(df["TotalCharges"].isna().sum()))
    st.subheader("Dataset preview")
    st.dataframe(df_raw.head(20), use_container_width=True)

elif page == "EDA":
    st.subheader("Churn rate by category")
    cat = st.selectbox(
        "Categorical feature",
        ["Contract", "InternetService", "PaymentMethod", "gender"]
    )
    rate = df_raw.assign(
        ChurnFlag=df_raw["Churn"].map({"Yes": 1, "No": 0})
    ).groupby(cat, as_index=False)["ChurnFlag"].mean()
    fig = px.bar(rate, x=cat, y="ChurnFlag", color=cat,
                 labels={"ChurnFlag": "Churn rate"})
    fig.update_layout(yaxis_tickformat=".0%", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature distributions")
    feature = st.selectbox("Numerical feature", ["tenure", "MonthlyCharges", "TotalCharges"])
    fig = px.histogram(
        df_raw, x=feature, color="Churn", barmode="overlay",
        opacity=0.65, marginal="box"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Numerical correlation")
    corr = df_raw.select_dtypes(include=[np.number]).corr()
    st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto",
                               color_continuous_scale="RdBu_r"),
                    use_container_width=True)

elif page == "Outliers":
    st.subheader("IQR outlier detection")
    results = []
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        values = df[col].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        results.append({"Feature": col, "Lower": round(lower, 2),
                        "Upper": round(upper, 2), "Outliers": count})
    st.dataframe(pd.DataFrame(results), use_container_width=True)

    col = st.selectbox("Boxplot feature",
                       ["tenure", "MonthlyCharges", "TotalCharges"])
    st.plotly_chart(px.box(df, y=col, color="Churn", points="outliers"),
                    use_container_width=True)

elif page == "Model Results":
    with st.spinner("Training models and running cross-validation..."):
        (X_train, X_test, y_train, y_test, cv_rows, training_rows,
         test_rows, fitted, grid) = train_models(df)

    st.subheader("Cross-validation (training set only)")
    cv_display = pd.DataFrame(cv_rows).round(4)
    st.dataframe(cv_display, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Training diagnostic")
        st.dataframe(pd.DataFrame(training_rows).round(4),
                     use_container_width=True)
    with c2:
        st.subheader("Testing performance")
        st.dataframe(pd.DataFrame(test_rows).round(4),
                     use_container_width=True)

    st.subheader("Tuning result")
    st.write(f"Best parameters: **{grid.best_params_}**")
    st.write(f"Best cross-validation F1: **{grid.best_score_:.4f}**")

    model_name = st.selectbox(
        "Confusion matrix",
        list(fitted.keys()),
        index=len(fitted) - 1
    )
    model = fitted[model_name]
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "Actual"},
                    x=["Stay", "Churn"], y=["Stay", "Churn"])
    st.plotly_chart(fig, use_container_width=True)

    report = classification_report(
        y_test, pred, target_names=["Stay", "Churn"], output_dict=True
    )
    st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

elif page == "Predict Customer":
    st.subheader("Customer churn prediction")
    with st.spinner("Loading trained model..."):
        (_, _, _, _, _, _, _, fitted, _) = train_models(df)
    model = fitted["Tuned balanced"]

    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        senior = st.selectbox("Senior citizen", ["Yes", "No"])
    with c2:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly = st.slider("Monthly charges", 18.0, 120.0, 70.0)
        total = st.slider("Total charges", 0.0, 9000.0,
                          float(monthly * tenure))
    with c3:
        contract = st.selectbox("Contract",
                                ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service",
                                ["DSL", "Fiber optic", "No"])
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"]
        )

    if st.button("Predict churn", type="primary"):
        customer = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": internet,
            "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": contract, "PaperlessBilling": "Yes",
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total
        }])
        probability = model.predict_proba(customer)[0, 1]
        if probability >= 0.5:
            st.error(f"Likely to churn - probability: {probability:.1%}")
        else:
            st.success(f"Likely to stay - churn probability: {probability:.1%}")
        st.progress(float(probability))
