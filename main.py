
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import io
import hashlib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROFESSIONAL DARK THEME
# =========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #080B12 !important;
    color: #E8EDF7 !important;
    color-scheme: dark;
}

[data-testid="stAppViewContainer"] {
    background-color: #080B12 !important;
}

[data-testid="stHeader"] {
    background-color: #080B12 !important;
}

/* Main text */
.stApp p,
.stApp li,
.stApp label,
.stApp span,
.stApp div[data-testid="stMarkdownContainer"] {
    color: #E8EDF7;
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: #F5F7FF !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #101522 !important;
    border-right: 1px solid #293447;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #E8EDF7 !important;
}

/* Input boxes */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stDateInput input {
    background-color: #111722 !important;
    color: #FFFFFF !important;
    border: 1px solid #394354 !important;
    border-radius: 9px !important;
}

/* Select boxes */
[data-baseweb="select"] > div {
    background-color: #111722 !important;
    border: 1px solid #394354 !important;
    color: #FFFFFF !important;
}

[data-baseweb="select"] span {
    color: #FFFFFF !important;
}

/* Dropdown options */
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
    background-color: #151D2B !important;
}

[role="option"] {
    background-color: #151D2B !important;
    color: #FFFFFF !important;
}

[role="option"]:hover {
    background-color: #263B5C !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #4F83F1 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 9px 20px !important;
    font-weight: 600 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #3269D6 !important;
    color: #FFFFFF !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: #111722 !important;
    border: 1px solid #293447 !important;
    border-radius: 12px !important;
    padding: 5px !important;
    gap: 8px !important;
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    color: #AAB5C7 !important;
    border-radius: 7px !important;
}

.stTabs [aria-selected="true"] {
    background-color: #263B63 !important;
    color: #FFFFFF !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #111722 !important;
    border: 1px solid #293447 !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

[data-testid="stMetricLabel"] {
    color: #AAB5C7 !important;
}

[data-testid="stMetricValue"] {
    color: #F5F7FF !important;
}

/* Dataframes */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #111722 !important;
    border: 1px solid #293447 !important;
    border-radius: 10px !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #111722 !important;
    border: 1px solid #293447 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary {
    color: #FFFFFF !important;
}

/* Alerts */
[data-testid="stAlert"] {
    background-color: #151F30 !important;
    border: 1px solid #34445D !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #E8EDF7 !important;
}

/* Captions */
[data-testid="stCaptionContainer"] {
    color: #AAB5C7 !important;
}

/* Checkbox and radio */
.stCheckbox label,
.stRadio label {
    color: #E8EDF7 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #111722 !important;
    border: 1px dashed #465875 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

/* Divider */
hr {
    border-color: #293447 !important;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #4F83F1 !important;
}

/* Links */
a {
    color: #78A5FF !important;
}

/* Layout */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "df": None,
    "original_df": None,
    "dataset_name": None,
    "dataset_signature": None,
    "target": None,
    "task": "Classification",
    "scaling": "StandardScaler",
    "model_name": "Random Forest",
    "test_size": 0.2,
    "random_state": 42,
    "trained_model": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "results": None,
    "optimization_model": None,
    "business_insights": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def load_demo_dataset():

    iris = load_iris(as_frame=True)

    df = iris.frame.drop(columns=["target"])

    df["Species"] = pd.Series(iris.target).map(
        dict(enumerate(iris.target_names))
    )

    return df


def get_dataset_signature(data):

    return hashlib.md5(data).hexdigest()


def get_models(task):

    if task == "Classification":

        return {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC()
        }

    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42),
        "KNN": KNeighborsRegressor(),
        "SVR": SVR()
    }


def get_cv_value(y):

    counts = pd.Series(y).value_counts()

    if len(counts) > 0:
        return min(5, int(counts.min()))

    return 2


def build_preprocessor(X, scaling):

    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numerical_columns:

        if scaling == "StandardScaler":
            scaler = StandardScaler()

        elif scaling == "MinMaxScaler":
            scaler = MinMaxScaler()

        elif scaling == "RobustScaler":
            scaler = RobustScaler()

        else:
            scaler = "passthrough"

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler)
        ])

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def build_pipeline(X, model, scaling):

    preprocessor = build_preprocessor(X, scaling)

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])


def get_param_grid(model_name):

    grids = {
        "Random Forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20]
        },

        "Decision Tree": {
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10]
        },

        "KNN": {
            "model__n_neighbors": [3, 5, 7],
            "model__weights": ["uniform", "distance"]
        },

        "Logistic Regression": {
            "model__C": [0.1, 1, 10]
        },

        "SVM": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"]
        },

        "Linear Regression": {},

        "SVR": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"]
        }
    }

    return grids.get(model_name, {})


def create_report():

    if st.session_state.results is None:
        return None

    results = st.session_state.results

    report = f"""
ML AUTOPILOT - MODEL REPORT

Dataset: {st.session_state.dataset_name}

Target Column: {st.session_state.target}

Problem Type: {st.session_state.task}

Selected Model: {st.session_state.model_name}

Test Size: {st.session_state.test_size}

Random State: {st.session_state.random_state}

MODEL RESULTS
"""

    for key, value in results.items():
        report += f"\n{key}: {value}"

    return report


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div style="
    background: linear-gradient(120deg, #111C32, #182B4A);
    padding: 28px;
    border-radius: 16px;
    border: 1px solid #304568;
    margin-bottom: 25px;
">
    <h1 style="color:#FFFFFF; margin:0; font-size:34px;">
        🤖 ML AutoPilot
    </h1>
    <p style="color:#B8C7DF; font-size:16px; margin-top:10px;">
        Automated Machine Learning Platform
    </p>
    <p style="color:#91A5C5; font-size:13px; margin-bottom:0;">
        Explore data • Prepare features • Train models • Evaluate performance
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown("## 🤖 ML AutoPilot")
st.sidebar.caption("Machine Learning Workspace")

st.sidebar.divider()

st.sidebar.markdown("### 1. Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if st.sidebar.button("Load Iris Demo Dataset", use_container_width=True):

    demo_df = load_demo_dataset()

    st.session_state.df = demo_df.copy()
    st.session_state.original_df = demo_df.copy()
    st.session_state.dataset_name = "Iris Demo Dataset"
    st.session_state.dataset_signature = "iris_demo"
    st.session_state.target = "Species"
    st.session_state.trained_model = None
    st.session_state.results = None

    st.rerun()


if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    signature = get_dataset_signature(file_bytes)

    if signature != st.session_state.dataset_signature:

        try:

            new_df = pd.read_csv(io.BytesIO(file_bytes))

            st.session_state.df = new_df.copy()
            st.session_state.original_df = new_df.copy()
            st.session_state.dataset_name = uploaded_file.name
            st.session_state.dataset_signature = signature
            st.session_state.target = None
            st.session_state.trained_model = None
            st.session_state.results = None

            st.sidebar.success("Dataset loaded successfully!")

        except Exception as e:

            st.sidebar.error(f"Unable to read dataset: {e}")


if st.session_state.df is not None:

    st.sidebar.success(
        f"Loaded: {st.session_state.dataset_name}"
    )

    st.sidebar.caption(
        f"{st.session_state.df.shape[0]} rows × "
        f"{st.session_state.df.shape[1]} columns"
    )

else:

    st.sidebar.info(
        "Upload a CSV file or load the Iris demo dataset to begin."
    )


st.sidebar.divider()

st.sidebar.markdown("### 2. Project Workflow")

st.sidebar.markdown("""
- Dataset Overview
- Exploratory Data Analysis
- Data Cleaning
- Preprocessing
- Model Training
- Model Comparison
- Optimization
- Evaluation
- Business Insights
- Export
""")

st.sidebar.divider()

st.sidebar.caption("ML AutoPilot | Automated ML Platform")


# =========================================================
# CHECK DATASET
# =========================================================

if st.session_state.df is None:

    st.markdown("""
    <div style="
        background:#111722;
        padding:35px;
        border:1px solid #293447;
        border-radius:15px;
        text-align:center;
    ">
        <h2 style="color:#FFFFFF;">Welcome to ML AutoPilot</h2>
        <p style="color:#AAB5C7;">
            Start by uploading a CSV dataset or loading the Iris demo dataset
            from the sidebar.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.stop()


df = st.session_state.df


# =========================================================
# DATASET OVERVIEW
# =========================================================

st.markdown("## 📊 Dataset Overview")

st.caption("Understand the structure and quality of your dataset.")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Total Rows", f"{df.shape[0]:,}")

with c2:
    st.metric("Total Columns", f"{df.shape[1]:,}")

with c3:
    st.metric("Missing Values", f"{df.isnull().sum().sum():,}")

with c4:
    st.metric("Duplicate Rows", f"{df.duplicated().sum():,}")


overview_tabs = st.tabs([
    "Dataset Preview",
    "Dataset Information",
    "Statistical Summary",
    "Missing Values"
])

with overview_tabs[0]:

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

with overview_tabs[1]:

    st.markdown("### Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Values": df.notnull().sum().values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(info_df, use_container_width=True)

with overview_tabs[2]:

    st.markdown("### Statistical Summary")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

with overview_tabs[3]:

    st.markdown("### Missing Values Analysis")

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    st.dataframe(missing_df, use_container_width=True)

    fig = px.bar(
        missing_df,
        x="Column",
        y="Missing Values",
        title="Missing Values by Column"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111722",
        plot_bgcolor="#111722",
        font_color="#E8EDF7"
    )

    st.plotly_chart(fig, use_container_width=True)


st.divider()


# =========================================================
# EXPLORATORY DATA ANALYSIS
# =========================================================

st.markdown("## 🔍 Exploratory Data Analysis")

st.caption("Explore distributions, relationships, and correlations.")

eda_tabs = st.tabs([
    "Distribution Analysis",
    "Outlier Analysis",
    "Relationship Analysis",
    "Correlation Analysis"
])

numerical_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df.select_dtypes(
    exclude=np.number
).columns.tolist()


with eda_tabs[0]:

    if numerical_columns:

        selected_column = st.selectbox(
            "Select a numerical column",
            numerical_columns,
            key="eda_hist_column"
        )

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}",
            marginal="box"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111722",
            plot_bgcolor="#111722",
            font_color="#E8EDF7"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.info("No numerical columns available.")


with eda_tabs[1]:

    if numerical_columns:

        selected_column = st.selectbox(
            "Select a column for outlier analysis",
            numerical_columns,
            key="eda_box_column"
        )

        fig = px.box(
            df,
            y=selected_column,
            title=f"Outlier Analysis: {selected_column}"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111722",
            plot_bgcolor="#111722",
            font_color="#E8EDF7"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.info("No numerical columns available.")


with eda_tabs[2]:

    if len(numerical_columns) >= 2:

        col1, col2 = st.columns(2)

        with col1:

            x_column = st.selectbox(
                "X-axis",
                numerical_columns,
                key="eda_x"
            )

        with col2:

            y_options = [
                col for col in numerical_columns
                if col != x_column
            ]

            y_column = st.selectbox(
                "Y-axis",
                y_options,
                key="eda_y"
            )

        fig = px.scatter(
            df,
            x=x_column,
            y=y_column,
            color=categorical_columns[0]
            if categorical_columns else None,
            title=f"{x_column} vs {y_column}"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111722",
            plot_bgcolor="#111722",
            font_color="#E8EDF7"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.info("At least two numerical columns are required.")


with eda_tabs[3]:

    if len(numerical_columns) >= 2:

        corr = df[numerical_columns].corr()

        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            title="Correlation Heatmap"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111722",
            font_color="#E8EDF7"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.info("At least two numerical columns are required.")


st.divider()


# =========================================================
# DATA CLEANING
# =========================================================

st.markdown("## 🧹 Data Cleaning")

st.caption("Clean missing values and remove duplicate records.")

clean_col1, clean_col2 = st.columns(2)

with clean_col1:

    st.markdown("### Missing Value Handling")

    missing_strategy = st.selectbox(
        "Choose missing value strategy",
        [
            "Keep Missing Values",
            "Drop Rows",
            "Fill Numerical with Median",
            "Fill Numerical with Mean",
            "Fill with Most Frequent"
        ]
    )

with clean_col2:

    st.markdown("### Duplicate Handling")

    remove_duplicates = st.checkbox(
        "Remove duplicate rows",
        value=True
    )


if st.button("Apply Data Cleaning"):

    cleaned_df = df.copy()

    if missing_strategy == "Drop Rows":

        cleaned_df = cleaned_df.dropna()

    elif missing_strategy == "Fill Numerical with Median":

        for col in cleaned_df.select_dtypes(
            include=np.number
        ).columns:

            cleaned_df[col] = cleaned_df[col].fillna(
                cleaned_df[col].median()
            )

    elif missing_strategy == "Fill Numerical with Mean":

        for col in cleaned_df.select_dtypes(
            include=np.number
        ).columns:

            cleaned_df[col] = cleaned_df[col].fillna(
                cleaned_df[col].mean()
            )

    elif missing_strategy == "Fill with Most Frequent":

        for col in cleaned_df.columns:

            if cleaned_df[col].isnull().any():

                mode_values = cleaned_df[col].mode()

                if not mode_values.empty:

                    cleaned_df[col] = cleaned_df[col].fillna(
                        mode_values.iloc[0]
                    )

    if remove_duplicates:

        cleaned_df = cleaned_df.drop_duplicates()

    st.session_state.df = cleaned_df
    st.session_state.trained_model = None
    st.session_state.results = None

    st.success("Data cleaning completed successfully!")

    st.metric("Remaining Rows", len(cleaned_df))

    st.dataframe(
        cleaned_df.head(),
        use_container_width=True
    )


st.divider()


# =========================================================
# PREPROCESSING
# =========================================================

st.markdown("## ⚙️ Data Preprocessing")

st.caption(
    "Choose preprocessing settings. These transformations are "
    "fitted on training data during model training."
)

scaling_options = [
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "No Scaling"
]

scaling = st.selectbox(
    "Numerical Feature Scaling",
    scaling_options,
    index=scaling_options.index(
        st.session_state.scaling
    )
    if st.session_state.scaling in scaling_options
    else 0
)

st.session_state.scaling = scaling

st.markdown("### Detected Feature Types")

num_cols = st.session_state.df.select_dtypes(
    include=np.number
).columns.tolist()

cat_cols = st.session_state.df.select_dtypes(
    exclude=np.number
).columns.tolist()

col1, col2 = st.columns(2)

with col1:

    st.markdown("**Numerical Columns**")

    st.write(num_cols if num_cols else "No numerical columns found.")

with col2:

    st.markdown("**Categorical Columns**")

    st.write(cat_cols if cat_cols else "No categorical columns found.")

if cat_cols:

    st.info(
        "Categorical columns will be automatically encoded using "
        "OneHotEncoder inside the training pipeline."
    )

st.divider()


# =========================================================
# TARGET AND PROBLEM TYPE
# =========================================================

st.markdown("## 🎯 Select Target and Problem Type")

target_options = st.session_state.df.columns.tolist()

default_target_index = 0

if st.session_state.target in target_options:

    default_target_index = target_options.index(
        st.session_state.target
    )

target = st.selectbox(
    "Select Target Column",
    target_options,
    index=default_target_index
)

st.session_state.target = target

task = st.radio(
    "Select Machine Learning Problem",
    ["Classification", "Regression"],
    horizontal=True,
    help=(
        "Classification predicts categories or classes. "
        "Regression predicts continuous numerical values."
    )
)

st.session_state.task = task


if task == "Classification" and pd.api.types.is_numeric_dtype(
    st.session_state.df[target]
):

    st.info(
        "You selected a numerical target. Classification is possible "
        "when the values represent categories or class labels. "
        "For continuous numerical values, choose Regression."
    )

if task == "Regression" and not pd.api.types.is_numeric_dtype(
    st.session_state.df[target]
):

    st.warning(
        "Regression requires a numerical target column. "
        "Please select a numerical target."
    )


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

st.markdown("## ✂️ Train-Test Split")

col1, col2 = st.columns(2)

with col1:

    test_size = st.slider(
        "Test Data Percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    st.session_state.test_size = test_size / 100

with col2:

    random_state = st.number_input(
        "Random State",
        min_value=0,
        max_value=1000,
        value=42
    )

    st.session_state.random_state = int(random_state)


# =========================================================
# MODEL SELECTION
# =========================================================

st.markdown("## 🤖 Model Selection")

available_models = get_models(task)

model_name = st.selectbox(
    "Choose Machine Learning Algorithm",
    list(available_models.keys())
)

st.session_state.model_name = model_name


# =========================================================
# MODEL COMPARISON
# =========================================================

st.markdown("## 📈 Model Comparison")

st.caption(
    "Compare different algorithms using cross-validation."
)

if st.button("Compare All Models"):

    try:

        data = st.session_state.df.copy()

        X = data.drop(columns=[target])
        y = data[target]

        valid = y.notna()

        X = X.loc[valid]
        y = y.loc[valid]

        if X.empty:

            st.error("No usable feature data found.")

        elif task == "Regression" and not pd.api.types.is_numeric_dtype(y):

            st.error("Regression requires a numerical target.")

        elif task == "Classification" and y.nunique() < 2:

            st.error("Classification requires at least two target classes.")

        else:

            models = get_models(task)

            comparison_results = []

            for name, model in models.items():

                try:

                    pipeline = build_pipeline(
                        X,
                        model,
                        scaling
                    )

                    if task == "Classification":

                        cv = get_cv_value(y)

                        if cv < 2:
                            continue

                        scores = cross_val_score(
                            pipeline,
                            X,
                            y,
                            cv=cv,
                            scoring="accuracy"
                        )

                        score_name = "CV Accuracy"

                    else:

                        cv = min(5, len(y))

                        if cv < 2:
                            continue

                        scores = cross_val_score(
                            pipeline,
                            X,
                            y,
                            cv=cv,
                            scoring="r2"
                        )

                        score_name = "CV R2"

                    comparison_results.append({
                        "Model": name,
                        score_name: round(scores.mean(), 4)
                    })

                except Exception as e:

                    st.warning(
                        f"Could not evaluate {name}: {e}"
                    )

            if comparison_results:

                comparison_df = pd.DataFrame(
                    comparison_results
                )

                st.session_state.comparison_df = comparison_df

                st.dataframe(
                    comparison_df,
                    use_container_width=True
                )

                fig = px.bar(
                    comparison_df,
                    x="Model",
                    y=score_name,
                    title="Model Performance Comparison",
                    text=score_name
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#111722",
                    plot_bgcolor="#111722",
                    font_color="#E8EDF7"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.warning("No models could be evaluated.")

    except Exception as e:

        st.error(f"Comparison error: {e}")


# =========================================================
# MODEL TRAINING
# =========================================================

st.divider()

st.markdown("## 🚀 Model Training")

st.caption(
    "Train your selected algorithm using the configured preprocessing pipeline."
)

if st.button("Train Model", type="primary"):

    try:

        data = st.session_state.df.copy()

        X = data.drop(columns=[target])
        y = data[target]

        valid = y.notna()

        X = X.loc[valid]
        y = y.loc[valid]

        if X.empty:

            st.error("No feature columns are available.")

        elif X.shape[1] == 0:

            st.error("At least one feature column is required.")

        elif task == "Regression" and not pd.api.types.is_numeric_dtype(y):

            st.error("Regression requires a numerical target.")

        elif task == "Classification" and y.nunique() < 2:

            st.error("Classification requires at least two target classes.")

        else:

            stratify_value = None

            if task == "Classification":

                class_counts = y.value_counts()

                if class_counts.min() >= 2:

                    stratify_value = y

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size / 100,
                random_state=int(random_state),
                stratify=stratify_value
            )

            model = available_models[model_name]

            pipeline = build_pipeline(
                X_train,
                model,
                scaling
            )

            progress = st.progress(0)

            progress.progress(30)

            pipeline.fit(X_train, y_train)

            progress.progress(100)

            predictions = pipeline.predict(X_test)

            results = {}

            if task == "Classification":

                results["Accuracy"] = round(
                    accuracy_score(y_test, predictions), 4
                )

                results["Precision"] = round(
                    precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                )

                results["Recall"] = round(
                    recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                )

                results["F1 Score"] = round(
                    f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                )

            else:

                results["MAE"] = round(
                    mean_absolute_error(y_test, predictions), 4
                )

                results["RMSE"] = round(
                    np.sqrt(mean_squared_error(y_test, predictions)), 4
                )

                results["R2 Score"] = round(
                    r2_score(y_test, predictions), 4
                )

            st.session_state.trained_model = pipeline
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            st.session_state.results = results
            st.session_state.model_name = model_name
            st.session_state.target = target
            st.session_state.task = task

            st.success("Model trained successfully!")

            st.balloons()

            st.markdown("### Training Summary")

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Training Rows", len(X_train))

            with c2:
                st.metric("Testing Rows", len(X_test))

            with c3:
                st.metric("Selected Model", model_name)

            st.markdown("### Model Performance")

            metric_columns = st.columns(len(results))

            for i, (name, value) in enumerate(results.items()):

                with metric_columns[i]:

                    st.metric(name, value)

    except Exception as e:

        st.error(f"Training failed: {e}")


# =========================================================
# MODEL RESULTS
# =========================================================

if st.session_state.trained_model is not None:

    st.divider()

    st.markdown("## 📋 Model Evaluation")

    model = st.session_state.trained_model

    X_test = st.session_state.X_test
    y_test = st.session_state.y_test

    predictions = model.predict(X_test)

    evaluation_tabs = st.tabs([
        "Performance Metrics",
        "Diagnostics",
        "Feature Importance",
        "Try It",
        "Export"
    ])

    # -----------------------------------------------------
    # PERFORMANCE METRICS
    # -----------------------------------------------------

    with evaluation_tabs[0]:

        st.markdown("### Model Performance")

        st.dataframe(
            pd.DataFrame(
                list(st.session_state.results.items()),
                columns=["Metric", "Value"]
            ),
            use_container_width=True
        )

        if task == "Classification":

            st.markdown("### Classification Report")

            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).T,
                use_container_width=True
            )

        else:

            residuals = y_test - predictions

            fig = px.scatter(
                x=predictions,
                y=residuals,
                labels={
                    "x": "Predicted Values",
                    "y": "Residuals"
                },
                title="Residual Analysis"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111722",
                plot_bgcolor="#111722",
                font_color="#E8EDF7"
            )

            st.plotly_chart(fig, use_container_width=True)


    # -----------------------------------------------------
    # DIAGNOSTICS
    # -----------------------------------------------------

    with evaluation_tabs[1]:

        st.markdown("### Model Diagnostics")

        if task == "Classification":

            cm = confusion_matrix(
                y_test,
                predictions
            )

            fig = px.imshow(
                cm,
                text_auto=True,
                title="Confusion Matrix",
                color_continuous_scale="Blues"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111722",
                font_color="#E8EDF7"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            comparison = pd.DataFrame({
                "Actual": y_test.values,
                "Predicted": predictions
            })

            fig = px.scatter(
                comparison,
                x="Actual",
                y="Predicted",
                title="Actual vs Predicted"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111722",
                plot_bgcolor="#111722",
                font_color="#E8EDF7"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        prediction_df = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": predictions
        })

        st.markdown("### Prediction Comparison")

        st.dataframe(
            prediction_df.head(20),
            use_container_width=True
        )


    # -----------------------------------------------------
    # FEATURE IMPORTANCE
    # -----------------------------------------------------

    with evaluation_tabs[2]:

        st.markdown("### Feature Importance")

        st.caption(
            "Permutation importance estimates how much model performance "
            "changes when each input feature is shuffled."
        )

        try:

            importance = permutation_importance(
                model,
                X_test,
                y_test,
                n_repeats=5,
                random_state=42,
                scoring=(
                    "accuracy"
                    if task == "Classification"
                    else "r2"
                )
            )

            importance_df = pd.DataFrame({
                "Feature": X_test.columns,
                "Importance": importance.importances_mean
            }).sort_values(
                by="Importance",
                ascending=False
            )

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111722",
                plot_bgcolor="#111722",
                font_color="#E8EDF7"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                importance_df,
                use_container_width=True
            )

        except Exception as e:

            st.warning(f"Feature importance unavailable: {e}")


    # -----------------------------------------------------
    # TRY IT
    # -----------------------------------------------------

    with evaluation_tabs[3]:

        st.markdown("### Try Your Model")

        st.caption(
            "Enter values for one new row. The model applies the same "
            "preprocessing learned during training."
        )

        feature_columns = X_test.columns.tolist()

        input_values = {}

        input_columns = st.columns(3)

        for i, column in enumerate(feature_columns):

            with input_columns[i % 3]:

                series = X_test[column]

                if pd.api.types.is_numeric_dtype(series):

                    default_value = float(
                        series.median()
                    )

                    input_values[column] = st.number_input(
                        column,
                        value=default_value,
                        key=f"predict_{column}"
                    )

                else:

                    options = series.dropna().unique().tolist()

                    if options:

                        input_values[column] = st.selectbox(
                            column,
                            options,
                            key=f"predict_{column}"
                        )

                    else:

                        input_values[column] = st.text_input(
                            column,
                            key=f"predict_{column}"
                        )

        if st.button("Predict", type="primary"):

            input_df = pd.DataFrame(
                [input_values],
                columns=feature_columns
            )

            try:

                prediction = model.predict(input_df)[0]

                st.success(
                    f"Prediction: {prediction}"
                )

                if task == "Classification" and hasattr(
                    model, "predict_proba"
                ):

                    probabilities = model.predict_proba(
                        input_df
                    )[0]

                    classes = model.classes_

                    probability_df = pd.DataFrame({
                        "Class": classes,
                        "Probability": probabilities
                    })

                    st.markdown("### Prediction Probabilities")

                    st.dataframe(
                        probability_df,
                        use_container_width=True
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


    # -----------------------------------------------------
    # EXPORT
    # -----------------------------------------------------

    with evaluation_tabs[4]:

        st.markdown("### Export Trained Model")

        model_bytes = io.BytesIO()

        joblib.dump(
            model,
            model_bytes
        )

        model_bytes.seek(0)

        st.download_button(
            label="Download Trained Model",
            data=model_bytes,
            file_name="ml_autopilot_model.pkl",
            mime="application/octet-stream",
            use_container_width=True
        )

        st.markdown("### Export Predictions")

        prediction_export = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": predictions
        })

        csv_data = prediction_export.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Predictions CSV",
            data=csv_data,
            file_name="model_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("### Export Model Report")

        report_text = create_report()

        st.download_button(
            label="Download Model Report",
            data=report_text,
            file_name="ml_autopilot_report.txt",
            mime="text/plain",
            use_container_width=True
        )


# =========================================================
# HYPERPARAMETER OPTIMIZATION
# =========================================================

st.divider()

st.markdown("## 🛠️ Hyperparameter Optimization")

st.caption(
    "Use GridSearchCV to search for better model parameters."
)

if st.session_state.trained_model is not None:

    if st.button("Run Hyperparameter Optimization"):

        try:

            model = get_models(
                st.session_state.task
            )[st.session_state.model_name]

            param_grid = get_param_grid(
                st.session_state.model_name
            )

            if not param_grid:

                st.info(
                    "No optimization grid is configured for this model."
                )

            else:

                X_train = st.session_state.X_train
                y_train = st.session_state.y_train

                pipeline = build_pipeline(
                    X_train,
                    model,
                    st.session_state.scaling
                )

                if st.session_state.task == "Classification":

                    cv = get_cv_value(y_train)

                    if cv < 2:
                        raise ValueError(
                            "Not enough samples per class for cross-validation."
                        )

                    scoring = "accuracy"

                else:

                    cv = min(5, len(y_train))

                    if cv < 2:
                        raise ValueError(
                            "Not enough training rows for cross-validation."
                        )

                    scoring = "r2"

                search = GridSearchCV(
                    pipeline,
                    param_grid,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1
                )

                with st.spinner("Searching for the best parameters..."):

                    search.fit(X_train, y_train)

                st.session_state.optimization_model = search.best_estimator_

                st.success("Optimization completed!")

                st.markdown("### Best Parameters")

                st.json(search.best_params_)

                st.metric(
                    "Best Cross-Validation Score",
                    round(search.best_score_, 4)
                )

                st.info(
                    "The optimized model is saved separately. "
                    "Your original trained model remains unchanged."
                )

                optimized_bytes = io.BytesIO()

                joblib.dump(
                    search.best_estimator_,
                    optimized_bytes
                )

                optimized_bytes.seek(0)

                st.download_button(
                    "Download Optimized Model",
                    data=optimized_bytes,
                    file_name="optimized_ml_model.pkl",
                    mime="application/octet-stream"
                )

        except Exception as e:

            st.error(f"Optimization failed: {e}")

else:

    st.info(
        "Train a model first to use hyperparameter optimization."
    )


# =========================================================
# BUSINESS INSIGHTS
# =========================================================

st.divider()

st.markdown("## 💡 Business Insights")

st.caption(
    "Understand model performance and identify useful patterns "
    "from your dataset."
)

if st.session_state.trained_model is not None:

    insight_df = st.session_state.df.copy()

    st.markdown("### Dataset Insights")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Total Records",
            f"{len(insight_df):,}"
        )

    with c2:

        st.metric(
            "Total Features",
            f"{insight_df.shape[1] - 1:,}"
        )

    with c3:

        st.metric(
            "Model",
            st.session_state.model_name
        )

    st.markdown("### Target Distribution")

    target_column = st.session_state.target

    if target_column in insight_df.columns:

        if (
            st.session_state.task == "Classification"
            or not pd.api.types.is_numeric_dtype(
                insight_df[target_column]
            )
        ):

            target_counts = (
                insight_df[target_column]
                .value_counts(dropna=False)
                .reset_index()
            )

            target_counts.columns = [
                "Category",
                "Count"
            ]

            fig = px.bar(
                target_counts,
                x="Category",
                y="Count",
                title="Target Category Distribution"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111722",
                plot_bgcolor="#111722",
                font_color="#E8EDF7"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            fig = px.histogram(
                insight_df,
                x=target_column,
                title="Target Value Distribution"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111722",
                plot_bgcolor="#111722",
                font_color="#E8EDF7"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("### Business Recommendations")

    if st.session_state.task == "Classification":

        accuracy = st.session_state.results["Accuracy"]

        if accuracy >= 0.90:

            st.success(
                "The model has strong test accuracy. "
                "Validate it on new real-world data before deployment."
            )

        elif accuracy >= 0.75:

            st.info(
                "The model shows reasonable predictive performance. "
                "Further feature engineering and tuning may improve results."
            )

        else:

            st.warning(
                "The model performance needs improvement. "
                "Review data quality, class balance, and feature selection."
            )

    else:

        r2 = st.session_state.results["R2 Score"]

        if r2 >= 0.80:

            st.success(
                "The model explains a strong proportion of target variation. "
                "Validate performance on unseen real-world data."
            )

        elif r2 >= 0.50:

            st.info(
                "The model has moderate predictive performance. "
                "Try feature engineering and parameter optimization."
            )

        else:

            st.warning(
                "The model has limited explanatory performance. "
                "Review feature quality, outliers, and target relationships."
            )

    st.markdown("### Feature Importance Insights")

    try:

        importance = permutation_importance(
            st.session_state.trained_model,
            st.session_state.X_test,
            st.session_state.y_test,
            n_repeats=5,
            random_state=42,
            scoring=(
                "accuracy"
                if st.session_state.task == "Classification"
                else "r2"
            )
        )

        importance_df = pd.DataFrame({
            "Feature": st.session_state.X_test.columns,
            "Importance": importance.importances_mean
        }).sort_values(
            by="Importance",
            ascending=False
        )

        if not importance_df.empty:

            top_feature = importance_df.iloc[0]["Feature"]

            st.info(
                f"Most influential feature according to permutation "
                f"importance: **{top_feature}**."
            )

            st.caption(
                "Importance is an estimate of how much model performance "
                "changes when a feature is shuffled. It does not prove "
                "causation."
            )

    except Exception as e:

        st.warning(
            f"Feature insights could not be generated: {e}"
        )

else:

    st.info(
        "Train a model to generate business insights and recommendations."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="
    background:#101522;
    border:1px solid #293447;
    border-radius:12px;
    padding:20px;
    text-align:center;
">
    <h4 style="color:#FFFFFF; margin-bottom:5px;">
        🤖 ML AutoPilot
    </h4>
    <p style="color:#AAB5C7; margin:0;">
        Automated Machine Learning Platform
    </p>
    <p style="color:#71829D; font-size:12px; margin-top:8px;">
        Data Preparation | Model Training | Evaluation | Optimization
    </p>
</div>
""", unsafe_allow_html=True)
