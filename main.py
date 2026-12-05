
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import io
import hashlib

from sklearn.datasets import load_iris

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide"
)


# =====================================================
# 2. CUSTOM CSS - PROFESSIONAL DARK THEME
# =====================================================

st.markdown("""
<style>

/* =========================================
   MAIN APPLICATION BACKGROUND
========================================= */

.stApp {
    background: #080B12 !important;
    color: #E8EDF7 !important;
    color-scheme: dark;
}

/* Main content area */

[data-testid="stAppViewContainer"] {
    background: #080B12 !important;
}

[data-testid="stMain"] {
    background: #080B12 !important;
}

[data-testid="stMainBlockContainer"] {
    background: transparent !important;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* =========================================
   ALL MAIN TEXT
========================================= */

.stApp,
.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp div,
.stApp small {
    color: #E8EDF7;
}

/* Headings */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #F1F5FF !important;
    font-weight: 650 !important;
}

/* Markdown text */

.stMarkdown p,
.stMarkdown li,
.stMarkdown strong,
.stMarkdown em {
    color: #DCE5F3 !important;
}

/* Main title */

.main-title {
    color: #F1F5FF !important;
    font-size: 38px !important;
    font-weight: 750 !important;
    letter-spacing: -0.5px;
    margin-bottom: 5px;
}

/* Captions */

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #AAB7CC !important;
}

/* =========================================
   SIDEBAR
========================================= */

[data-testid="stSidebar"] {
    background: #101522 !important;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] > div {
    background: #101522 !important;
}

/* Sidebar text */

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] li {
    color: #E8EDF7 !important;
}

/* Sidebar radio buttons */

[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #DCE5F3 !important;
    background: transparent;
}

/* Sidebar selected radio */

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #202C42 !important;
    border-radius: 8px;
}

/* Sidebar information messages */

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #17243A !important;
    border: 1px solid #304563 !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #E8EDF7 !important;
}

/* =========================================
   BUTTONS
========================================= */

.stButton > button,
.stDownloadButton > button {
    background: #4F83F1 !important;
    color: #FFFFFF !important;
    border: 1px solid #4F83F1 !important;
    border-radius: 9px !important;
    padding: 9px 20px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #3569D4 !important;
    border-color: #3569D4 !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}

.stButton > button:focus,
.stDownloadButton > button:focus {
    color: #FFFFFF !important;
    border-color: #7AA5FF !important;
}

/* =========================================
   TEXT INPUTS
========================================= */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #111722 !important;
    color: #F1F5FF !important;
    border: 1px solid #39465B !important;
    border-radius: 8px !important;
}

/* Input placeholder */

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #8996AA !important;
}

/* Number input buttons */

.stNumberInput button {
    background: #202A3B !important;
    color: #FFFFFF !important;
}

/* =========================================
   SELECT BOXES AND DROPDOWNS
========================================= */

[data-baseweb="select"] > div {
    background: #111722 !important;
    border-color: #39465B !important;
    color: #FFFFFF !important;
}

[data-baseweb="select"] input {
    color: #FFFFFF !important;
}

[data-baseweb="select"] span {
    color: #FFFFFF !important;
}

/* Dropdown menu */

[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="list"] {
    background: #151E2D !important;
}

[data-baseweb="menu"] li {
    background: #151E2D !important;
    color: #FFFFFF !important;
}

[data-baseweb="menu"] li:hover {
    background: #263B5B !important;
}

/* =========================================
   SLIDERS
========================================= */

.stSlider label {
    color: #E8EDF7 !important;
}

.stSlider [data-baseweb="slider"] {
    color: #4F83F1 !important;
}

/* =========================================
   CHECKBOXES AND RADIO BUTTONS
========================================= */

.stCheckbox label,
.stRadio label {
    color: #E8EDF7 !important;
}

.stCheckbox p,
.stRadio p {
    color: #E8EDF7 !important;
}

/* =========================================
   TABS
========================================= */

.stTabs [data-baseweb="tab-list"] {
    background: #111722 !important;
    border: 1px solid #29364A !important;
    border-radius: 10px !important;
    gap: 5px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #B8C5D9 !important;
    border-radius: 7px !important;
}

.stTabs [data-baseweb="tab"] p {
    color: #B8C5D9 !important;
}

.stTabs [aria-selected="true"] {
    background: #263B63 !important;
    color: #FFFFFF !important;
    border-bottom: 2px solid #5B91FF !important;
}

.stTabs [aria-selected="true"] p {
    color: #FFFFFF !important;
}

/* =========================================
   METRIC CARDS
========================================= */

[data-testid="stMetric"] {
    background: #111722 !important;
    border: 1px solid #29364A !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

[data-testid="stMetricLabel"] {
    color: #AEBBD0 !important;
}

[data-testid="stMetricLabel"] p {
    color: #AEBBD0 !important;
}

[data-testid="stMetricValue"] {
    color: #F1F5FF !important;
}

[data-testid="stMetricDelta"] {
    color: #75D6A0 !important;
}

/* =========================================
   DATAFRAMES AND TABLES
========================================= */

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #111722 !important;
    border: 1px solid #29364A !important;
    border-radius: 10px !important;
    overflow: hidden;
}

/* Table wrapper */

[data-testid="stDataFrame"] iframe {
    background: #111722 !important;
}

/* =========================================
   FILE UPLOADER
========================================= */

[data-testid="stFileUploader"] {
    background: #111722 !important;
    border: 1px dashed #52688B !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

[data-testid="stFileUploader"] section {
    background: #111722 !important;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] p {
    color: #E8EDF7 !important;
}

[data-testid="stFileUploader"] button {
    background: #263B63 !important;
    color: #FFFFFF !important;
    border: 1px solid #52688B !important;
}

/* =========================================
   ALERTS
========================================= */

[data-testid="stAlert"] {
    background: #17243A !important;
    border: 1px solid #304563 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #E8EDF7 !important;
}

/* =========================================
   EXPANDERS
========================================= */

[data-testid="stExpander"] {
    background: #111722 !important;
    border: 1px solid #29364A !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary {
    color: #E8EDF7 !important;
}

/* =========================================
   PROGRESS BAR
========================================= */

.stProgress > div > div > div {
    background: #4F83F1 !important;
}

/* =========================================
   DIVIDERS
========================================= */

hr {
    border-color: #29364A !important;
}

/* =========================================
   JSON AND CODE BLOCKS
========================================= */

.stJson,
.stCode {
    background: #111722 !important;
    color: #E8EDF7 !important;
}

/* =========================================
   DOWNLOAD AREA
========================================= */

[data-testid="stDownloadButton"] button {
    background: #263B63 !important;
    color: #FFFFFF !important;
    border: 1px solid #4F83F1 !important;
}

/* =========================================
   PLOTLY CHART CONTAINER
========================================= */

[data-testid="stPlotlyChart"] {
    background: #111722 !important;
    border: 1px solid #29364A;
    border-radius: 10px;
    padding: 8px;
}

/* =========================================
   SCROLLBAR
========================================= */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #080B12;
}

::-webkit-scrollbar-thumb {
    background: #39465B;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #52688B;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

defaults = {
    "df": None,
    "model": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "predictions": None,
    "task": None,
    "target": None,
    "model_name": None,
    "metrics": None,
    "best_params": None,
    "scaling": "StandardScaler",
    "encoding": "OneHotEncoder",
    "comparison_results": None,
    "dataset_source": None,
    "dataset_signature": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def reset_model_results():

    st.session_state.model = None
    st.session_state.predictions = None
    st.session_state.metrics = None
    st.session_state.best_params = None
    st.session_state.comparison_results = None
    st.session_state.model_name = None


def reset_dataset_workflow():

    st.session_state.X_train = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_test = None
    st.session_state.target = None
    st.session_state.task = None

    reset_model_results()


def load_dataset(df, source):

    st.session_state.df = df.copy()
    st.session_state.dataset_source = source

    reset_dataset_workflow()


def get_models(task):

    if task == "Classification":

        return {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Support Vector Machine": SVC()
        }

    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42),
        "K-Nearest Neighbors": KNeighborsRegressor(),
        "Support Vector Machine": SVR()
    }


def build_model_pipeline(model, X_train):

    numeric_features = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    scaling = st.session_state.get(
        "scaling",
        "StandardScaler"
    )

    encoding = st.session_state.get(
        "encoding",
        "OneHotEncoder"
    )

    # Numerical preprocessing

    if numeric_features:

        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if scaling == "StandardScaler":

            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        elif scaling == "MinMaxScaler":

            numeric_steps.append(
                ("scaler", MinMaxScaler())
            )

        elif scaling == "RobustScaler":

            numeric_steps.append(
                ("scaler", RobustScaler())
            )

        numeric_pipeline = Pipeline(numeric_steps)

        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    # Categorical preprocessing

    if categorical_features:

        if encoding != "OneHotEncoder":

            raise ValueError(
                "Categorical columns require OneHotEncoder. "
                "Please choose OneHotEncoder."
            )

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    if not transformers:

        raise ValueError(
            "No usable feature columns found."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def get_cv_value(task, y_train):

    if task == "Classification":

        min_class_count = int(
            y_train.value_counts().min()
        )

        return min(5, min_class_count)

    return min(5, len(y_train))


def get_identifier_columns(df, target):

    return [
        col for col in df.columns
        if col != target and (
            col.strip().lower() in [
                "id",
                "index",
                "row_id"
            ]
            or col.strip().lower().endswith("_id")
        )
    ]


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🤖 ML AutoPilot")

st.sidebar.markdown("---")

st.sidebar.subheader("ML Workflow")

steps = [
    "Upload Dataset",
    "EDA",
    "Data Cleaning",
    "Preprocessing",
    "Train-Test Split",
    "Model Selection",
    "Optimization",
    "Results",
    "Business Insights"
]

selected_step = st.sidebar.radio(
    "Navigate through the workflow",
    steps
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Machine Learning Automation Platform"
)

if st.session_state.df is not None:

    st.sidebar.success("Dataset Loaded")

    st.sidebar.caption(
        f"Source: {st.session_state.dataset_source}"
    )

else:

    st.sidebar.warning("Upload Dataset First")


# =====================================================
# 6. MAIN HEADER
# =====================================================

st.markdown(
    '<p class="main-title">🤖 ML AutoPilot</p>',
    unsafe_allow_html=True
)

st.subheader(
    "Automated Machine Learning Workflow"
)

st.write(
    "Upload, explore, clean, preprocess, train and optimize "
    "machine learning models through one platform."
)

st.divider()

st.header(selected_step)


# =====================================================
# 7. UPLOAD DATASET AND DEMO DATASET
# =====================================================

if selected_step == "Upload Dataset":

    st.subheader("Upload Your Dataset")

    st.write(
        "Choose your own CSV dataset or try our demo dataset."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    col1, col2 = st.columns(2)

    with col1:

        if uploaded_file is not None:

            file_bytes = uploaded_file.getvalue()

            signature = hashlib.md5(
                file_bytes
            ).hexdigest()

            if signature != st.session_state.dataset_signature:

                try:

                    df = pd.read_csv(
                        io.BytesIO(file_bytes)
                    )

                    if df.empty:

                        st.error(
                            "The uploaded dataset is empty."
                        )

                    else:

                        load_dataset(
                            df,
                            "Uploaded CSV"
                        )

                        st.session_state.dataset_signature = signature

                        st.success(
                            "Dataset uploaded successfully!"
                        )

                except Exception as e:

                    st.error(
                        f"Unable to read dataset: {e}"
                    )

    with col2:

        if st.button(
            "🌸 Load Demo Dataset",
            use_container_width=True
        ):

            iris = load_iris(as_frame=True)

            demo_df = iris.frame.drop(
                columns=["target"]
            ).copy()

            demo_df["Species"] = pd.Categorical.from_codes(
                iris.target,
                iris.target_names
            )

            load_dataset(
                demo_df,
                "Iris Demo Dataset"
            )

            st.session_state.dataset_signature = None

            st.success(
                "Demo dataset loaded successfully!"
            )

    if st.session_state.df is not None:

        df = st.session_state.df

        st.divider()

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Rows",
            df.shape[0]
        )

        col2.metric(
            "Total Columns",
            df.shape[1]
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.caption(
            f"Current dataset: {st.session_state.dataset_source}"
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.subheader("Dataset Information")

        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Count": df.notnull().sum().values
        })

        st.dataframe(
            info_df,
            use_container_width=True
        )

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(include="all").transpose(),
            use_container_width=True
        )

        st.subheader("Missing Values Analysis")

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            missing_df,
            use_container_width=True
        )


# =====================================================
# 8. EXPLORATORY DATA ANALYSIS
# =====================================================

elif selected_step == "EDA":

    if st.session_state.df is None:

        st.warning(
            "Please upload or load a demo dataset first."
        )

    else:

        df = st.session_state.df

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        tab1, tab2, tab3, tab4 = st.tabs([
            "Histogram",
            "Box Plot",
            "Scatter Plot",
            "Correlation Heatmap"
        ])

        with tab1:

            st.subheader("Distribution Analysis")

            if numeric_columns:

                column = st.selectbox(
                    "Select Numerical Column",
                    numeric_columns,
                    key="hist"
                )

                fig = px.histogram(
                    df,
                    x=column,
                    marginal="box",
                    title=f"Distribution of {column}",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.warning(
                    "No numerical columns available."
                )

        with tab2:

            st.subheader("Outlier Analysis")

            if numeric_columns:

                column = st.selectbox(
                    "Select Column",
                    numeric_columns,
                    key="box"
                )

                fig = px.box(
                    df,
                    y=column,
                    title=f"Box Plot of {column}",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.warning(
                    "No numerical columns available."
                )

        with tab3:

            st.subheader("Relationship Analysis")

            if len(numeric_columns) >= 2:

                col1, col2 = st.columns(2)

                x = col1.selectbox(
                    "X-axis",
                    numeric_columns,
                    key="scatter_x"
                )

                y = col2.selectbox(
                    "Y-axis",
                    numeric_columns,
                    index=1,
                    key="scatter_y"
                )

                fig = px.scatter(
                    df,
                    x=x,
                    y=y,
                    title=f"{x} vs {y}",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.warning(
                    "At least two numerical columns are required."
                )

        with tab4:

            st.subheader("Correlation Heatmap")

            if len(numeric_columns) >= 2:

                corr = df[numeric_columns].corr()

                fig = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Feature Correlation"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.warning(
                    "At least two numerical columns are required."
                )


# =====================================================
# 9. DATA CLEANING
# =====================================================

elif selected_step == "Data Cleaning":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        df = st.session_state.df.copy()

        st.subheader("Missing Values Analysis")

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(
            missing_df,
            use_container_width=True
        )

        st.metric(
            "Total Missing Values",
            int(df.isnull().sum().sum())
        )

        st.divider()

        st.subheader("Handle Missing Values")

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        numeric_method = st.selectbox(
            "Numerical Missing Value Method",
            ["Mean", "Median", "Mode", "Drop Rows"]
        )

        categorical_method = st.selectbox(
            "Categorical Missing Value Method",
            ["Mode", "Drop Rows"]
        )

        if st.button("Handle Missing Values"):

            try:

                if numeric_method == "Drop Rows":

                    if numeric_cols:

                        df = df.dropna(
                            subset=numeric_cols
                        )

                else:

                    for col in numeric_cols:

                        if numeric_method == "Mean":

                            fill_value = df[col].mean()

                        elif numeric_method == "Median":

                            fill_value = df[col].median()

                        else:

                            mode = df[col].mode()

                            fill_value = (
                                mode.iloc[0]
                                if not mode.empty
                                else np.nan
                            )

                        df[col] = df[col].fillna(
                            fill_value
                        )

                if categorical_method == "Drop Rows":

                    if categorical_cols:

                        df = df.dropna(
                            subset=categorical_cols
                        )

                else:

                    for col in categorical_cols:

                        mode = df[col].mode()

                        if not mode.empty:

                            df[col] = df[col].fillna(
                                mode.iloc[0]
                            )

                st.session_state.df = df.copy()

                reset_dataset_workflow()

                st.success(
                    "Missing values handled successfully!"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"Data cleaning failed: {e}"
                )

        st.divider()

        st.subheader("Duplicate Records")

        duplicates = df.duplicated().sum()

        st.metric(
            "Duplicate Rows",
            int(duplicates)
        )

        if st.button("Remove Duplicates"):

            df = df.drop_duplicates()

            st.session_state.df = df.copy()

            reset_dataset_workflow()

            st.success(
                "Duplicates removed successfully!"
            )

            st.rerun()

        st.divider()

        st.subheader("Cleaned Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Remaining Rows",
            df.shape[0]
        )

        col2.metric(
            "Remaining Columns",
            df.shape[1]
        )

        st.download_button(
            "Download Cleaned Dataset",
            df.to_csv(index=False).encode("utf-8"),
            "cleaned_dataset.csv",
            "text/csv"
        )


# =====================================================
# 10. PREPROCESSING
# =====================================================

elif selected_step == "Preprocessing":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        df = st.session_state.df

        st.subheader("Data Preprocessing")

        st.write(
            "Choose the preprocessing options for your dataset."
        )

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        st.write(
            "Numerical Columns:",
            numeric_cols
        )

        st.write(
            "Categorical Columns:",
            categorical_cols
        )

        scaling_options = [
            "StandardScaler",
            "MinMaxScaler",
            "RobustScaler",
            "No Scaling"
        ]

        scaling = st.selectbox(
            "Select Feature Scaling Method",
            scaling_options,
            index=scaling_options.index(
                st.session_state.scaling
            )
        )

        encoding_options = [
            "OneHotEncoder",
            "No Encoding"
        ]

        encoding = st.selectbox(
            "Categorical Encoding",
            encoding_options,
            index=encoding_options.index(
                st.session_state.encoding
            )
        )

        st.info(
            "These settings will be applied automatically during "
            "model training using a preprocessing pipeline. "
            "This prevents data leakage."
        )

        if st.button("Save Preprocessing Settings"):

            st.session_state.scaling = scaling

            st.session_state.encoding = encoding

            st.success(
                "Preprocessing settings saved!"
            )


# =====================================================
# 11. TRAIN-TEST SPLIT
# =====================================================

elif selected_step == "Train-Test Split":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset first."
        )

    else:

        df = st.session_state.df

        st.subheader("Train-Test Split")

        target = st.selectbox(
            "Select Target Column",
            df.columns.tolist()
        )

        test_size = st.slider(
            "Test Data Percentage",
            min_value=10,
            max_value=40,
            value=20
        )

        random_state = st.number_input(
            "Random State",
            min_value=0,
            value=42
        )

        task = st.selectbox(
            "Select Machine Learning Task",
            ["Classification", "Regression"]
        )

        st.write(
            "Training Data:",
            100 - test_size,
            "%"
        )

        st.write(
            "Testing Data:",
            test_size,
            "%"
        )

        if st.button("Prepare Train-Test Split"):

            if df[target].isnull().any():

                st.error(
                    "Target column contains missing values. Clean it first."
                )

            elif df[target].nunique() < 2:

                st.error(
                    "Target column must have at least two unique values."
                )

            elif (
                task == "Regression"
                and not pd.api.types.is_numeric_dtype(df[target])
            ):

                st.error(
                    "Regression requires a numerical target column."
                )

            else:

                id_columns = get_identifier_columns(
                    df,
                    target
                )

                X = df.drop(
                    columns=[target] + id_columns
                )

                y = df[target]

                if id_columns:

                    st.info(
                        f"Excluded identifier columns: {id_columns}"
                    )

                if X.shape[1] == 0:

                    st.error(
                        "Dataset must contain at least one feature."
                    )

                else:

                    stratify = None

                    if task == "Classification":

                        if y.value_counts().min() >= 2:

                            stratify = y

                    try:

                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=test_size / 100,
                            random_state=int(random_state),
                            stratify=stratify
                        )

                        st.session_state.X_train = X_train
                        st.session_state.X_test = X_test

                        st.session_state.y_train = y_train
                        st.session_state.y_test = y_test

                        st.session_state.target = target
                        st.session_state.task = task

                        reset_model_results()

                        st.success(
                            "Train-Test Split completed!"
                        )

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Training Rows",
                            X_train.shape[0]
                        )

                        col2.metric(
                            "Testing Rows",
                            X_test.shape[0]
                        )

                        st.write(
                            "Features used for training:",
                            X.columns.tolist()
                        )

                    except Exception as e:

                        st.error(
                            f"Split failed: {e}"
                        )


# =====================================================
# 12. MODEL SELECTION AND TRAINING
# =====================================================

elif selected_step == "Model Selection":

    if st.session_state.X_train is None:

        st.warning(
            "Complete Train-Test Split first."
        )

    else:

        task = st.session_state.task

        X_train = st.session_state.X_train

        y_train = st.session_state.y_train

        models = get_models(task)

        st.subheader("Model Comparison")

        st.write(
            "Compare different machine learning algorithms "
            "using cross-validation on the training dataset."
        )

        if st.button("Compare All Models"):

            cv = get_cv_value(
                task,
                y_train
            )

            if cv < 2:

                st.error(
                    "Not enough samples for cross-validation."
                )

            else:

                scoring = (
                    "accuracy"
                    if task == "Classification"
                    else "r2"
                )

                comparison_data = []

                progress = st.progress(0)

                try:

                    with st.spinner("Comparing models..."):

                        for index, (name, model) in enumerate(
                            models.items()
                        ):

                            pipeline = build_model_pipeline(
                                model,
                                X_train
                            )

                            scores = cross_val_score(
                                pipeline,
                                X_train,
                                y_train,
                                cv=cv,
                                scoring=scoring,
                                n_jobs=-1
                            )

                            comparison_data.append({

                                "Model": name,

                                "Average CV Score": round(
                                    scores.mean(),
                                    4
                                ),

                                "Standard Deviation": round(
                                    scores.std(),
                                    4
                                )
                            })

                            progress.progress(
                                (index + 1) / len(models)
                            )

                    comparison_df = pd.DataFrame(
                        comparison_data
                    )

                    comparison_df = comparison_df.sort_values(
                        by="Average CV Score",
                        ascending=False
                    ).reset_index(drop=True)

                    st.session_state.comparison_results = comparison_df

                    st.success(
                        "Model comparison completed!"
                    )

                except Exception as e:

                    st.error(
                        f"Model comparison failed: {e}"
                    )

        if st.session_state.comparison_results is not None:

            comparison_df = st.session_state.comparison_results

            st.subheader("Model Comparison Results")

            st.dataframe(
                comparison_df,
                use_container_width=True
            )

            best_model_name = comparison_df.iloc[0]["Model"]

            best_score = comparison_df.iloc[0]["Average CV Score"]

            st.success(
                f"Best performing model: {best_model_name}"
            )

            st.metric(
                "Best Average CV Score",
                f"{best_score:.4f}"
            )

            fig = px.bar(
                comparison_df,
                x="Model",
                y="Average CV Score",
                text="Average CV Score",
                title="Model Performance Comparison",
                template="plotly_white"
            )

            if task == "Classification":

                fig.update_yaxes(
                    range=[0, 1.05]
                )

            fig.update_traces(
                texttemplate="%{text:.4f}",
                textposition="outside",
                cliponaxis=False
            )

            fig.update_layout(
                xaxis_title="Machine Learning Model",
                yaxis_title="Average Cross-Validation Score",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Train Your Selected Model")

        selected_model = st.selectbox(
            "Choose Machine Learning Algorithm",
            list(models.keys())
        )

        if st.button("Train Model"):

            try:

                X_test = st.session_state.X_test

                y_test = st.session_state.y_test

                pipeline = build_model_pipeline(
                    models[selected_model],
                    X_train
                )

                with st.spinner("Training model..."):

                    pipeline.fit(
                        X_train,
                        y_train
                    )

                    predictions = pipeline.predict(
                        X_test
                    )

                st.session_state.model = pipeline

                st.session_state.predictions = predictions

                st.session_state.model_name = selected_model

                st.session_state.metrics = None

                st.session_state.best_params = None

                st.success(
                    "Model trained successfully!"
                )

                if task == "Classification":

                    accuracy = accuracy_score(
                        y_test,
                        predictions
                    )

                    st.metric(
                        "Model Accuracy",
                        f"{accuracy * 100:.2f}%"
                    )

                else:

                    mae = mean_absolute_error(
                        y_test,
                        predictions
                    )

                    st.metric(
                        "Mean Absolute Error",
                        round(mae, 4)
                    )

            except Exception as e:

                st.error(
                    f"Model training failed: {e}"
                )


# =====================================================
# 13. HYPERPARAMETER OPTIMIZATION
# =====================================================

elif selected_step == "Optimization":

    if st.session_state.model is None:

        st.warning(
            "Train a model first in Model Selection."
        )

    else:

        st.subheader("Hyperparameter Optimization")

        st.write(
            "GridSearchCV searches for the best model parameters."
        )

        model_name = st.session_state.model_name

        task = st.session_state.task

        param_grid = {}

        if model_name == "Logistic Regression":

            param_grid = {
                "model__C": [0.1, 1, 10]
            }

        elif model_name == "Linear Regression":

            param_grid = {}

        elif model_name == "Decision Tree":

            param_grid = {
                "model__max_depth": [
                    None,
                    3,
                    5,
                    10
                ]
            }

        elif model_name == "Random Forest":

            param_grid = {
                "model__n_estimators": [
                    50,
                    100
                ],
                "model__max_depth": [
                    None,
                    5,
                    10
                ]
            }

        elif model_name == "K-Nearest Neighbors":

            max_neighbors = min(
                7,
                len(st.session_state.X_train)
            )

            param_grid = {
                "model__n_neighbors": list(
                    range(
                        1,
                        max_neighbors + 1,
                        2
                    )
                )
            }

        elif model_name == "Support Vector Machine":

            param_grid = {
                "model__C": [
                    0.1,
                    1,
                    10
                ],
                "model__kernel": [
                    "linear",
                    "rbf"
                ]
            }

        if task == "Classification":

            min_class_count = int(
                st.session_state.y_train.value_counts().min()
            )

            cv = min(
                5,
                min_class_count
            )

            scoring = "accuracy"

        else:

            cv = min(
                5,
                len(st.session_state.y_train)
            )

            scoring = "r2"

        if st.button("Start GridSearchCV Optimization"):

            if not param_grid:

                st.error(
                    "No parameters available to optimize for this model."
                )

            elif cv < 2:

                st.error(
                    "Not enough training samples for cross-validation."
                )

            else:

                try:

                    with st.spinner(
                        "Optimizing model parameters..."
                    ):

                        grid = GridSearchCV(
                            st.session_state.model,
                            param_grid,
                            cv=cv,
                            scoring=scoring,
                            n_jobs=-1
                        )

                        grid.fit(
                            st.session_state.X_train,
                            st.session_state.y_train
                        )

                    st.session_state.model = grid.best_estimator_

                    st.session_state.predictions = (
                        grid.best_estimator_.predict(
                            st.session_state.X_test
                        )
                    )

                    st.session_state.best_params = grid.best_params_

                    st.session_state.metrics = None

                    st.success(
                        "Optimization completed!"
                    )

                    st.subheader("Best Parameters")

                    st.json(
                        grid.best_params_
                    )

                    st.metric(
                        "Best Cross Validation Score",
                        round(grid.best_score_, 4)
                    )

                except Exception as e:

                    st.error(
                        f"Optimization failed: {e}"
                    )


# =====================================================
# 14. RESULTS AND EVALUATION
# =====================================================

elif selected_step == "Results":

    if st.session_state.model is None:

        st.warning(
            "Train a model first to see results."
        )

    else:

        st.subheader("Model Evaluation Results")

        y_test = st.session_state.y_test

        predictions = st.session_state.predictions

        task = st.session_state.task

        st.write(
            "Selected Model:",
            st.session_state.model_name
        )

        # Classification results

        if task == "Classification":

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            col2.metric(
                "Precision",
                round(precision, 4)
            )

            col3.metric(
                "Recall",
                round(recall, 4)
            )

            col4.metric(
                "F1 Score",
                round(f1, 4)
            )

            st.subheader("Confusion Matrix")

            cm = confusion_matrix(
                y_test,
                predictions
            )

            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion Matrix"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Classification Report")

            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).transpose(),
                use_container_width=True
            )

        # Regression results

        else:

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            mse = mean_squared_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(mse)

            r2 = r2_score(
                y_test,
                predictions
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "MAE",
                round(mae, 4)
            )

            col2.metric(
                "MSE",
                round(mse, 4)
            )

            col3.metric(
                "RMSE",
                round(rmse, 4)
            )

            col4.metric(
                "R2 Score",
                round(r2, 4)
            )

            results_df = pd.DataFrame({
                "Actual": y_test.values,
                "Predicted": predictions
            })

            st.subheader("Actual vs Predicted")

            fig = px.scatter(
                results_df,
                x="Actual",
                y="Predicted",
                title="Actual vs Predicted Values",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Prediction results

        results_df = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": predictions
        })

        st.subheader("Prediction Results")

        st.dataframe(
            results_df.head(20),
            use_container_width=True
        )

        st.download_button(
            "Download Prediction Results",
            results_df.to_csv(index=False).encode("utf-8"),
            "prediction_results.csv",
            "text/csv"
        )

        # Download trained model

        model_buffer = io.BytesIO()

        joblib.dump(
            st.session_state.model,
            model_buffer
        )

        model_buffer.seek(0)

        st.download_button(
            "Download Trained Model",
            model_buffer,
            "trained_model.joblib",
            "application/octet-stream"
        )

        if st.session_state.best_params is not None:

            st.subheader("Optimized Parameters")

            st.json(
                st.session_state.best_params
            )


# =====================================================
# 15. BUSINESS INSIGHTS AND RECOMMENDATIONS
# =====================================================

elif selected_step == "Business Insights":

    if st.session_state.df is None:

        st.warning(
            "Please upload a dataset or load the demo dataset first."
        )

    else:

        df = st.session_state.df

        st.subheader("📊 Business Insights & Recommendations")

        st.write(
            "Understand important data patterns, model performance "
            "and potential actions using your dataset."
        )

        st.caption(
            "Insights are generated from the available data. "
            "Recommendations should be interpreted in the context "
            "of the dataset and its real-world purpose."
        )

        # ---------------------------------------------
        # A. DATASET OVERVIEW
        # ---------------------------------------------

        st.divider()

        st.subheader("1. Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            len(df)
        )

        col2.metric(
            "Total Features",
            df.shape[1]
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        col4.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        # ---------------------------------------------
        # B. DATA QUALITY INSIGHTS
        # ---------------------------------------------

        st.divider()

        st.subheader("2. Data Quality Insights")

        missing_values = df.isnull().sum()

        columns_with_missing = missing_values[
            missing_values > 0
        ]

        if len(columns_with_missing) > 0:

            st.warning(
                f"{len(columns_with_missing)} columns contain missing values."
            )

            st.dataframe(
                columns_with_missing.rename(
                    "Missing Values"
                ).to_frame(),
                use_container_width=True
            )

            st.write(
                "**Recommendation:** Review the missing values "
                "and apply suitable imputation or removal methods."
            )

        else:

            st.success(
                "No missing values were found in the current dataset."
            )

        duplicate_count = int(
            df.duplicated().sum()
        )

        if duplicate_count > 0:

            st.warning(
                f"{duplicate_count} duplicate records were found."
            )

            st.write(
                "**Recommendation:** Review duplicate records "
                "before performing analysis or model training."
            )

        else:

            st.success(
                "No duplicate records were found."
            )

        # ---------------------------------------------
        # C. NUMERICAL DATA INSIGHTS
        # ---------------------------------------------

        st.divider()

        st.subheader("3. Numerical Data Insights")

        numeric_df = df.select_dtypes(
            include=np.number
        )

        if not numeric_df.empty:

            numerical_summary = numeric_df.describe().transpose()

            st.dataframe(
                numerical_summary,
                use_container_width=True
            )

            variability = numeric_df.std(
                numeric_only=True
            ).sort_values(
                ascending=False
            )

            if not variability.empty:

                st.write(
                    f"**Highest variability:** "
                    f"{variability.index[0]} "
                    f"(standard deviation: "
                    f"{variability.iloc[0]:.3f})"
                )

                st.write(
                    "**Recommendation:** Investigate highly variable "
                    "features to understand whether their variation "
                    "is meaningful or caused by unusual observations."
                )

        else:

            st.info(
                "No numerical columns are available for numerical analysis."
            )

        # ---------------------------------------------
        # D. TARGET DISTRIBUTION
        # ---------------------------------------------

        st.divider()

        st.subheader("4. Target Distribution Insights")

        if st.session_state.target in df.columns:

            target_column = st.session_state.target

        else:

            target_column = st.selectbox(
                "Choose a target column for distribution analysis",
                df.columns.tolist(),
                key="insight_target"
            )

        target_counts = df[target_column].value_counts(
            dropna=False
        )

        if (
            not pd.api.types.is_numeric_dtype(df[target_column])
            or df[target_column].nunique() <= 15
        ):

            distribution_df = target_counts.reset_index()

            distribution_df.columns = [
                "Category",
                "Count"
            ]

            fig = px.bar(
                distribution_df,
                x="Category",
                y="Count",
                text="Count",
                title=f"Distribution of {target_column}",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            if len(target_counts) > 0:

                largest_category = target_counts.index[0]

                largest_percentage = (
                    target_counts.iloc[0] / len(df)
                ) * 100

                st.write(
                    f"**Most frequent category:** "
                    f"{largest_category}"
                )

                st.write(
                    f"**Percentage of records:** "
                    f"{largest_percentage:.2f}%"
                )

                if largest_percentage >= 70:

                    st.warning(
                        "The target distribution is highly concentrated "
                        "in one category. Check for class imbalance "
                        "before classification."
                    )

                else:

                    st.info(
                        "Review the category distribution to understand "
                        "how observations are spread across groups."
                    )

        else:

            st.write(
                df[target_column].describe()
            )

            st.write(
                "**Recommendation:** Examine the target's distribution "
                "and unusual values before using regression models."
            )

        # ---------------------------------------------
        # E. FEATURE RELATIONSHIPS
        # ---------------------------------------------

        st.divider()

        st.subheader("5. Important Feature Relationships")

        if len(numeric_df.columns) >= 2:

            correlation = numeric_df.corr()

            correlation_pairs = (
                correlation.where(
                    np.triu(
                        np.ones(correlation.shape),
                        k=1
                    ).astype(bool)
                )
                .stack()
                .reset_index()
            )

            correlation_pairs.columns = [
                "Feature 1",
                "Feature 2",
                "Correlation"
            ]

            if not correlation_pairs.empty:

                correlation_pairs["Absolute Correlation"] = (
                    correlation_pairs["Correlation"].abs()
                )

                correlation_pairs = correlation_pairs.sort_values(
                    by="Absolute Correlation",
                    ascending=False
                )

                st.dataframe(
                    correlation_pairs.drop(
                        columns=["Absolute Correlation"]
                    ),
                    use_container_width=True
                )

                strongest = correlation_pairs.iloc[0]

                st.write(
                    f"**Strongest numerical relationship:** "
                    f"{strongest['Feature 1']} and "
                    f"{strongest['Feature 2']} "
                    f"(correlation: {strongest['Correlation']:.3f})"
                )

                st.caption(
                    "Correlation shows association, not causation."
                )

            fig = px.imshow(
                correlation,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Heatmap"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "At least two numerical features are required "
                "to calculate correlations."
            )

        # ---------------------------------------------
        # F. MACHINE LEARNING MODEL INSIGHTS
        # ---------------------------------------------

        st.divider()

        st.subheader("6. Machine Learning Model Insights")

        if (
            st.session_state.model is not None
            and st.session_state.predictions is not None
        ):

            model = st.session_state.model

            y_test = st.session_state.y_test

            predictions = st.session_state.predictions

            task = st.session_state.task

            st.write(
                "**Selected Model:**",
                st.session_state.model_name
            )

            if task == "Classification":

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                precision = precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Accuracy",
                    f"{accuracy * 100:.2f}%"
                )

                col2.metric(
                    "Precision",
                    round(precision, 4)
                )

                col3.metric(
                    "Recall",
                    round(recall, 4)
                )

                col4.metric(
                    "F1 Score",
                    round(f1, 4)
                )

                if accuracy >= 0.90:

                    st.success(
                        "The model achieved strong accuracy "
                        "on the test dataset."
                    )

                elif accuracy >= 0.70:

                    st.info(
                        "The model achieved moderate accuracy. "
                        "Further evaluation may improve performance."
                    )

                else:

                    st.warning(
                        "The model has relatively low test accuracy. "
                        "Review features, data quality and model settings."
                    )

            else:

                mae = mean_absolute_error(
                    y_test,
                    predictions
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        y_test,
                        predictions
                    )
                )

                r2 = r2_score(
                    y_test,
                    predictions
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "MAE",
                    round(mae, 4)
                )

                col2.metric(
                    "RMSE",
                    round(rmse, 4)
                )

                col3.metric(
                    "R2 Score",
                    round(r2, 4)
                )

                if r2 >= 0.80:

                    st.success(
                        "The model explains a high proportion "
                        "of variation in the test target."
                    )

                elif r2 >= 0.50:

                    st.info(
                        "The model has moderate explanatory performance."
                    )

                else:

                    st.warning(
                        "The model's explanatory performance is limited. "
                        "Review the features and model configuration."
                    )

            # -----------------------------------------
            # FEATURE IMPORTANCE
            # -----------------------------------------

            st.subheader("Feature Importance Analysis")

            try:

                importance_result = permutation_importance(
                    model,
                    st.session_state.X_test,
                    st.session_state.y_test,
                    n_repeats=5,
                    random_state=42,
                    scoring=(
                        "accuracy"
                        if task == "Classification"
                        else "r2"
                    ),
                    n_jobs=-1
                )

                importance_df = pd.DataFrame({
                    "Feature": st.session_state.X_test.columns,
                    "Importance": importance_result.importances_mean
                })

                importance_df = importance_df.sort_values(
                    by="Importance",
                    ascending=False
                )

                st.dataframe(
                    importance_df,
                    use_container_width=True
                )

                fig = px.bar(
                    importance_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Feature Importance",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                if not importance_df.empty:

                    top_feature = importance_df.iloc[0]["Feature"]

                    st.write(
                        f"**Most influential feature according to "
                        f"permutation importance:** {top_feature}"
                    )

                    st.caption(
                        "Permutation importance measures how model "
                        "performance changes when a feature is shuffled. "
                        "It is not proof of causation."
                    )

            except Exception as e:

                st.info(
                    f"Feature importance could not be calculated: {e}"
                )

        else:

            st.info(
                "Train a machine learning model to see model performance "
                "and feature importance insights here."
            )

        # ---------------------------------------------
        # G. FINAL RECOMMENDATIONS
        # ---------------------------------------------

        st.divider()

        st.subheader("7. Recommendations")

        recommendations = []

        if df.isnull().sum().sum() > 0:

            recommendations.append(
                "Handle missing values before model training."
            )

        if df.duplicated().sum() > 0:

            recommendations.append(
                "Review and remove duplicate records where appropriate."
            )

        if numeric_df.shape[1] >= 2:

            recommendations.append(
                "Review relationships between numerical features "
                "to identify useful patterns."
            )

        if st.session_state.model is None:

            recommendations.append(
                "Train and evaluate machine learning models "
                "to generate prediction-based insights."
            )

        else:

            recommendations.append(
                "Monitor model performance on new data "
                "before using predictions in real decisions."
            )

            recommendations.append(
                "Review the important features and investigate "
                "whether they make sense in the business context."
            )

        recommendations.append(
            "Collect updated and reliable data regularly "
            "to maintain analysis quality."
        )

        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):

            st.write(
                f"**{index}.** {recommendation}"
            )

        st.divider()

        st.success(
            "Business Insights Report Generated Successfully!"
        )

        # ---------------------------------------------
        # DOWNLOAD INSIGHTS REPORT
        # ---------------------------------------------

        report_text = []

        report_text.append(
            "ML AUTOPILOT - BUSINESS INSIGHTS REPORT"
        )

        report_text.append("=" * 50)

        report_text.append(
            f"Dataset Source: {st.session_state.dataset_source}"
        )

        report_text.append(
            f"Total Records: {len(df)}"
        )

        report_text.append(
            f"Total Columns: {df.shape[1]}"
        )

        report_text.append(
            f"Missing Values: {int(df.isnull().sum().sum())}"
        )

        report_text.append(
            f"Duplicate Rows: {int(df.duplicated().sum())}"
        )

        report_text.append("")

        report_text.append("RECOMMENDATIONS")
        report_text.append("-" * 30)

        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):

            report_text.append(
                f"{index}. {recommendation}"
            )

        if st.session_state.model is not None:

            report_text.append("")

            report_text.append("MODEL INFORMATION")

            report_text.append(
                f"Model: {st.session_state.model_name}"
            )

            report_text.append(
                f"Task: {st.session_state.task}"
            )

            if st.session_state.task == "Classification":

                report_text.append(
                    f"Accuracy: {accuracy:.4f}"
                )

                report_text.append(
                    f"Precision: {precision:.4f}"
                )

                report_text.append(
                    f"Recall: {recall:.4f}"
                )

                report_text.append(
                    f"F1 Score: {f1:.4f}"
                )

            else:

                report_text.append(
                    f"MAE: {mae:.4f}"
                )

                report_text.append(
                    f"RMSE: {rmse:.4f}"
                )

                report_text.append(
                    f"R2 Score: {r2:.4f}"
                )

        report_content = "\n".join(
            report_text
        )

        st.download_button(
            "📥 Download Business Insights Report",
            report_content,
            "business_insights_report.txt",
            "text/plain"
        )


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "ML AutoPilot | Automated Machine Learning Platform"
)
