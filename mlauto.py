# automl_pickle_safe.py

import streamlit as st
st.set_page_config(page_title="AutoML — Pickle Safe", layout="wide")

import pandas as pd
import numpy as np
import re, ast, json, traceback, tempfile, os
from datetime import datetime
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, roc_auc_score, mean_squared_error
from scipy.stats import uniform
import joblib
import warnings
warnings.filterwarnings("ignore")

# -------------------------
# Top-level helper functions
# -------------------------
_LISTLIKE_RE = re.compile(r'^\s*\[.*\]\s*$')

def clean_text(s: object) -> str:
    if pd.isna(s):
        return ""
    s = str(s)
    s = re.sub(r"[^A-Za-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.lower().strip()

def parse_listlike(s: object):
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple)):
            return [str(x).strip() for x in val if x]
    except Exception:
        pass
    if isinstance(s, str) and "," in s:
        return [x.strip() for x in s.split(",") if x.strip()]
    return [str(s).strip()] if str(s).strip() else []

def flatten_to_1d(X):
    return np.asarray(X).ravel()

def detect_task(y):
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20:
        return "regression"
    return "classification"

def make_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

# -------------------------
# Preprocessing utilities
# -------------------------
    
#Inbuilt function for preprocessing 
    
def preprocess_df(df: pd.DataFrame, listlike_threshold: float = 0.2, text_truncate: int = 800) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            sample = df[col].dropna().astype(str).head(50)
            if sample.empty:
                df[col + "_text"] = ""
                continue

            listlike_frac = sample.apply(lambda x: bool(_LISTLIKE_RE.match(str(x)))).mean()
            if listlike_frac > listlike_threshold:
                df[col + "_text"] = df[col].astype(str).apply(lambda v: " ".join([clean_text(x) for x in parse_listlike(v)]))
            else:
                df[col + "_text"] = df[col].astype(str).apply(clean_text)

    text_cols = [c for c in df.columns if c.endswith("_text")]
    if text_cols:
        df["all_text"] = df[text_cols].fillna("").agg(" ".join, axis=1)
        df["all_text"] = df["all_text"].str.slice(0, text_truncate)

    return df

def build_preprocessor(df: pd.DataFrame, max_ohe_cardinality: int = 20, max_text_features: int = 300, min_text_docs: int = 5):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    text_present = "all_text" in df.columns
    non_empty_text_count = 0
    if text_present:
        non_empty_text_count = df["all_text"].astype(str).str.strip().replace("", np.nan).dropna().shape[0]

    cat_cols = [c for c in df.columns if c not in numeric_cols and c != "all_text" and not c.endswith("_text")]

    low_card = [c for c in cat_cols if df[c].nunique(dropna=True) <= max_ohe_cardinality]
    high_card = [c for c in cat_cols if c not in low_card]

    transformers = []

    if numeric_cols:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        transformers.append(("num", numeric_pipe, numeric_cols))

    if low_card:
        low_cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                 ("ohe", make_onehot())])
        transformers.append(("low_cat", low_cat_pipe, low_card))

    if high_card:
        high_cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                  ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
        transformers.append(("high_cat", high_cat_pipe, high_card))

    text_included = False
    if text_present and non_empty_text_count >= min_text_docs:
        tfidf_pipe = Pipeline([
            ("selector", FunctionTransformer(flatten_to_1d, validate=False)),
            ("tfidf", TfidfVectorizer(max_features=max_text_features, token_pattern=r"(?u)\b\w+\b"))
        ])
        transformers.append(("text", tfidf_pipe, ["all_text"]))
        text_included = True

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, text_included

# -------------------------
# Safe logistic
# -------------------------
def safe_logistic_fit(preprocessor, X_train, y_train, scoring, cv, n_iter=10):
    base_model = LogisticRegression(max_iter=5000, random_state=42)
    pipe = Pipeline([("pre", preprocessor), ("model", base_model)])

    param_space = {
        "model__solver": ["saga"],
        "model__penalty": ["l1", "l2"],
        "model__C": uniform(0.01, 5)
    }

    try:
        rs = RandomizedSearchCV(pipe, param_space, n_iter=min(20, max(5, int(n_iter))),
                                cv=int(cv), scoring=scoring, n_jobs=1,
                                random_state=42, error_score="raise")
        rs.fit(X_train, y_train)
        return rs.best_estimator_, rs.best_score_
    except Exception as e:
        if "empty vocabulary" in str(e).lower():
            new_transformers = [t for t in preprocessor.transformers if t[0] != "text"]
            new_pre = ColumnTransformer(transformers=new_transformers)
            fallback_pipe = Pipeline([("pre", new_pre),
                                      ("model", LogisticRegression(max_iter=3000, random_state=42))])
            fallback_pipe.fit(X_train, y_train)
            return fallback_pipe, None

        pipe.fit(X_train, y_train)
        return pipe, None

# -------------------------
# Streamlit UI
# -------------------------
st.title("Drop & Train")

uploaded = st.file_uploader("Upload CSV file", type=["csv"])
if not uploaded:
    st.stop()

df = pd.read_csv(uploaded)
st.write("Preview:")
st.dataframe(df.head())

target = st.selectbox("Select target column", df.columns)
if not target:
    st.stop()

n_iter = st.sidebar.slider("Random search iterations", 5, 100, 20)
cv = st.sidebar.slider("CV folds", 2, 6, 3)
test_size = st.sidebar.slider("Holdout test size", 0.05, 0.4, 0.2)
max_text_features = st.sidebar.number_input("Max TF-IDF features", 50, 2000, 300)
min_text_docs = st.sidebar.number_input("Min non-empty text docs", 1, 1000, 5)

df = df.dropna(subset=[target])
df_proc = preprocess_df(df)

if target in df_proc.columns:
    df_proc.drop(columns=[target], inplace=True, errors="ignore")

X = df_proc
y = df[target].reset_index(drop=True)
task = detect_task(y)
st.write("Detected task:", task)

strat = y if task == "classification" else None

X_train_full, X_holdout, y_train_full, y_holdout = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=strat
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42,
    stratify=y_train_full if task=="classification" else None
)

preprocessor, text_included = build_preprocessor(
    X_train, max_text_features=max_text_features, min_text_docs=min_text_docs
)

st.write("Preprocessor built. Text included:", text_included)

# ============================
# TRAIN BUTTON + PROGRESS BAR
# ============================
train_button = st.button("🚀 Train Models")

if not train_button:
    st.stop()

progress = st.progress(0)
status = st.empty()

models = {}
metrics = {}

# -------------------------
# 1. Logistic Regression
# -------------------------
progress.progress(10)
status.write("Training Logistic Regression...")

if task == "classification":
    scoring = "roc_auc" if y.nunique() == 2 else "f1_weighted"
    try:
        log_pipe, log_cv = safe_logistic_fit(
            preprocessor, X_train, y_train,
            scoring=scoring, cv=cv, n_iter=n_iter
        )
        models["logistic"] = log_pipe
        st.success("Logistic Regression trained successfully.")
    except Exception as e:
        st.warning(f"Skipping Logistic Regression due to error: {e}")


# -------------------------
# Extra Regression Models
# -------------------------
if task == "regression":

    progress.progress(20)
    status.write("Training Linear Regression...")

    try:
        lin_reg_pipe = Pipeline([
            ("pre", preprocessor),
            ("model", LinearRegression())
        ])
        lin_reg_pipe.fit(X_train, y_train)
        models["linear_regression"] = lin_reg_pipe
        st.success("Linear Regression trained successfully.")
    except Exception as e:
        st.warning(f"Skipping Linear Regression due to error: {e}")

    progress.progress(30)
    status.write("Training Ridge Regression...")

    try:
        from sklearn.linear_model import Ridge
        ridge_pipe = Pipeline([
            ("pre", preprocessor),
            ("model", Ridge(alpha=1.0))
        ])
        ridge_pipe.fit(X_train, y_train)
        models["ridge_regression"] = ridge_pipe
        st.success("Ridge Regression trained successfully.")
    except Exception as e:
        st.warning(f"Skipping Ridge Regression due to error: {e}")


# -------------------------
# 2. Random Forest
# -------------------------
progress.progress(40)
status.write("Training Random Forest...")

try:
    if task == "classification":
        rf_model = RandomForestClassifier(n_estimators=150, random_state=42)
    else:
        rf_model = RandomForestRegressor(n_estimators=150, random_state=42)

    rf_pipe = Pipeline([("pre", preprocessor), ("model", rf_model)])
    rf_pipe.fit(X_train, y_train)
    models["rf"] = rf_pipe
    st.success("Random Forest trained successfully.")
except Exception as e:
    st.warning(f"Skipping RandomForest due to error: {e}")

# -------------------------
# 3. HistGradientBoosting
# -------------------------
progress.progress(70)
status.write("Training HistGradientBoosting...")

try:
    if task == "classification":
        hgb_model = HistGradientBoostingClassifier(random_state=42)
    else:
        hgb_model = HistGradientBoostingRegressor(random_state=42)

    hgb_pipe = Pipeline([("pre", preprocessor), ("model", hgb_model)])
    hgb_pipe.fit(X_train, y_train)
    models["hgb"] = hgb_pipe
    st.success("HistGradientBoosting trained successfully.")
except Exception as e:
    st.warning(f"Skipping HGB due to error: {e}")

# -------------------------
# Check if ANY model trained
# -------------------------
if not models:
    st.error("❌ No models were trained successfully. Please check your dataset.")
    st.stop()

# -------------------------
# 4. Evaluation
# -------------------------
progress.progress(90)
status.write("Evaluating models...")

metrics = {}

for name, pipe in models.items():
    try:
        preds = pipe.predict(X_holdout)

        if task == "classification":
            if y.nunique() == 2 and hasattr(pipe, "predict_proba"):
                score = roc_auc_score(y_holdout, pipe.predict_proba(X_holdout)[:, 1])
            else:
                score = f1_score(y_holdout, preds, average="weighted")
        else:
            score = np.sqrt(mean_squared_error(y_holdout, preds))

        metrics[name] = score
        st.info(f"{name} score: {score:.4f}")
    except Exception as e:
        st.warning(f"Skipping evaluation for {name}: {e}")

# -------------------------
# 5. Best Model Selection
# -------------------------
if not metrics:
    st.error("❌ No model could be evaluated successfully.")
    st.stop()

if task == "classification":
    best_name = max(metrics, key=metrics.get)
else:
    best_name = min(metrics, key=metrics.get)

st.success(f"🏆 Best model: {best_name}")

progress.progress(100)
status.write("Training completed!")

# -------------------------
# 6. Download all models
# -------------------------
st.write("### 📥 Download all trained models")

for name, model in models.items():
    try:
        path = os.path.join(tempfile.gettempdir(), f"{name}_model.joblib")
        joblib.dump(model, path)

        with open(path, "rb") as f:
            st.download_button(
                label=f"Download {name} model",
                data=f.read(),
                file_name=f"{name}_model.joblib"
            )
    except Exception as e:
        st.warning(f"Could not save {name}: {e}")

# -------------------------
# 7. Download best model
# -------------------------
st.write("### 🥇 Download Best Model")

try:
    best_path = os.path.join(tempfile.gettempdir(), f"best_model_{best_name}.joblib")
    joblib.dump(models[best_name], best_path)

    with open(best_path, "rb") as f:
        st.download_button(
            "Download BEST model",
            data=f.read(),
            file_name="best_model.joblib"
        )
except Exception as e:
    st.error(f"Failed to save best model: {e}")

