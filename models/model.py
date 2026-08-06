# ==========================================================
# STUDENT PLACEMENT PREDICTION SYSTEM
# MODEL.PY
# ==========================================================

# ==========================
# IMPORT LIBRARIES
# ==========================
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    MinMaxScaler
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================================
# TRAIN MODEL FUNCTION
# ==========================================================

def train_model():

    # ==========================
    # READ DATASET
    # ==========================

    df = pd.read_csv("data/placement_predict_50k_Dataset.csv")
    print("CollegeTier:", df["CollegeTier"].unique())
    print("CGPA_Tier:", df["CGPA_Tier"].unique())
    print("Hostel:", df["Hostel"].unique())
    print("HistoryOfBacklogs:", df["HistoryOfBacklogs"].unique())
    print("ExtraCurricular:", df["ExtraCurricular"].unique())

    print("CollegeTier:", df["CollegeTier"].unique())
    print("CGPA_Tier:", df["CGPA_Tier"].unique())
    print("Hostel:", df["Hostel"].unique())
    print("HistoryOfBacklogs:", df["HistoryOfBacklogs"].unique())
    print("ExtraCurricular:", df["ExtraCurricular"].unique())
    print("Stream:", df["Stream"].unique())
    print("Specialisation:", df["Specialisation"].unique())

    os.makedirs("static/images", exist_ok=True)
    # Create images folder automatically


    print("="*100)
    print("DATASET LOADED SUCCESSFULLY")
    print("="*100)

    # ==========================
    # FIRST 5 RECORDS
    # ==========================

    print("\nFIRST 5 RECORDS")
    print(df.head())

    print("="*100)

    # ==========================
    # LAST 5 RECORDS
    # ==========================

    print("\nLAST 5 RECORDS")
    print(df.tail())

    print("="*100)

    # ==========================
    # SHAPE
    # ==========================

    print("\nDATASET SHAPE")
    print(df.shape)

    print("="*100)

    # ==========================
    # COLUMN NAMES
    # ==========================

    print("\nCOLUMN NAMES")

    for col in df.columns:
        print(col)

    print("="*100)

    # ==========================
    # DATA TYPES
    # ==========================

    print("\nDATA TYPES")

    print(df.dtypes)

    print("="*100)

    # ==========================
    # DATASET INFO
    # ==========================

    print("\nDATASET INFORMATION")

    df.info()

    print("="*100)

    # ==========================
    # NUMERICAL SUMMARY
    # ==========================

    print(df.describe())

    print("="*100)

    # ==========================
    # CATEGORICAL SUMMARY
    # ==========================

    print(df.describe(include="object"))

    print("="*100)

    # ==========================
    # NULL VALUES
    # ==========================

    print(df.isnull().sum())

    print("="*100)

    # ==========================
    # DUPLICATE VALUES
    # ==========================

    print("Duplicate Rows :", df.duplicated().sum())

    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()

    print("="*100)

    # ==========================
    # UNIQUE VALUES
    # ==========================

    for col in df.columns:
        print(col, ":", df[col].nunique())

    print("="*100)

    # ==========================================================
    # COPY FOR VISUALIZATION
    # ==========================================================

    df_visual = df.copy()

    df_visual["PlacementStatus"] = df_visual["PlacementStatus"].replace({
        0: "Not Placed",
        1: "Placed"
    })

    print(df["PlacementStatus"].value_counts())

    print("="*100)
    # ==========================================================
    # EXPLORATORY DATA ANALYSIS (EDA)
    # ==========================================================

    print("\nPLACEMENT STATUS COUNT")
    print(df["PlacementStatus"].value_counts())

    print("=" * 100)

    # ==========================================================
    # 1. Placement Status Count Plot
    # ==========================================================

    plt.figure(figsize=(6, 5))

    sns.countplot(
        x="PlacementStatus",
        data=df_visual
    )

    plt.title("Placement Status Distribution")
    plt.xlabel("Placement Status")
    plt.ylabel("Number of Students")
    plt.grid(axis="y")

    plt.tight_layout()
    plt.savefig("static/images/cgpa_vs_placement.png")
    plt.close()

    # ==========================================================
    # 2. Gender Distribution
    # ==========================================================

    plt.figure(figsize=(6,5))

    plt.figure(figsize=(6, 5))

    sns.countplot(
        x="Gender",
        data=df
    )

    plt.title("Gender Distribution")
    plt.grid(axis="y")

    plt.tight_layout()
    plt.savefig("static/images/gender_distribution.png")
    plt.close()

    # ==========================================================
    # 3. Stream Distribution
    # ==========================================================

    plt.figure(figsize=(10,5))

    sns.countplot(
        x="Stream",
        data=df
    )

    plt.xticks(rotation=45)

    plt.title("Students by Stream")

    plt.grid(axis="y")

    plt.tight_layout()
    plt.savefig("static/images/stream_distribution.png")
    plt.close()

    # ==========================================================
    # 4. CGPA Histogram
    # ==========================================================

    plt.figure(figsize=(7,5))

    plt.hist(
        df["CGPA"],
        bins=10,
        edgecolor="black"
    )

    plt.title("CGPA Distribution")

    plt.xlabel("CGPA")

    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("static/images/cgpa_histogram.png")
    plt.close()

    # ==========================================================
    # 5. Attendance Histogram
    # ==========================================================

    plt.figure(figsize=(7,5))

    plt.hist(
        df["AttendancePercent"],
        bins=10,
        edgecolor="black"
    )

    plt.title("Attendance Distribution")

    plt.xlabel("Attendance Percentage")

    plt.ylabel("Students")

    plt.tight_layout()
    plt.savefig("static/images/attendance_histogram.png")
    plt.close()

    # ==========================================================
    # 6. Aptitude Histogram
    # ==========================================================

    plt.figure(figsize=(7,5))

    plt.hist(
        df["AptitudeTestScore"],
        bins=10,
        edgecolor="black"
    )

    plt.title("Aptitude Test Score Distribution")

    plt.xlabel("Score")

    plt.ylabel("Students")

    plt.tight_layout()
    plt.savefig("static/images/aptitude_histogram.png")
    plt.close()

    # ==========================================================
    # 7. Coding Histogram
    # ==========================================================

    plt.figure(figsize=(7,5))

    plt.hist(
        df["CodingTestScore"],
        bins=10,
        edgecolor="black"
    )

    plt.title("Coding Test Score Distribution")

    plt.xlabel("Score")

    plt.ylabel("Students")

    plt.tight_layout()
    plt.savefig("static/images/coding_histogram.png")
    plt.close()

    # ==========================================================
    # 8. CGPA vs Placement
    # ==========================================================

    plt.figure(figsize=(7,5))

    sns.boxplot(
        x="PlacementStatus",
        y="CGPA",
        data=df_visual
    )

    plt.title("CGPA vs Placement Status")

    plt.tight_layout()
    plt.savefig("static/images/placement_status.png")
    plt.close()

    # ==========================================================
    # 9. Attendance vs Placement
    # ==========================================================

    plt.figure(figsize=(7,5))

    sns.boxplot(
        x="PlacementStatus",
        y="AttendancePercent",
        data=df_visual
    )

    plt.title("Attendance vs Placement")

    plt.tight_layout()
    plt.savefig("static/images/attendance_vs_placement.png")
    plt.close()

    # ==========================================================
    # 10. Coding Score vs Placement
    # ==========================================================

    plt.figure(figsize=(7,5))

    sns.boxplot(
        x="PlacementStatus",
        y="CodingTestScore",
        data=df_visual
    )

    plt.title("Coding Score vs Placement")

    plt.tight_layout()
    plt.savefig("static/images/coding_vs_placement.png")
    plt.close()

    # ==========================================================
    # 11. Placement Pie Chart
    # ==========================================================

    placement = df_visual["PlacementStatus"].value_counts()

    plt.figure(figsize=(6,6))

    plt.pie(
        placement,
        labels=placement.index,
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Placement Percentage")

    plt.tight_layout()
    plt.savefig("static/images/placement_pie.png")
    plt.close()

    # ==========================================================
    # 12. Correlation Heatmap
    # ==========================================================

    heatmap_columns = [

        "SGPA_Sem1",
        "SGPA_Sem2",
        "SGPA_Sem3",
        "SGPA_Sem4",
        "SGPA_Sem5",
        "SGPA_Sem6",
        "SGPA_Sem7",
        "SGPA_Sem8",

        "CGPA",
        "AttendancePercent",
        "Internships",
        "Projects",
        "Workshops",
        "Certifications",
        "Publications",
        "AptitudeTestScore",
        "SoftSkillsRating",
        "CodingTestScore",
        "MockInterviewScore"

    ]

    plt.figure(figsize=(14,10))

    sns.heatmap(

        df[heatmap_columns].corr(),

        annot=True,

        cmap="coolwarm",

        fmt=".2f"

    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig("static/images/correlation_heatmap.png")
    plt.close()

    # ==========================================================
    # 13. Pair Plot
    # ==========================================================

    sample_df = df.sample(1000, random_state=42)
    g = sns.pairplot(
        sample_df[
            [
                "CGPA",
                "AttendancePercent",
                "AptitudeTestScore",
                "CodingTestScore",
                "PlacementStatus"
            ]
        ],
        hue="PlacementStatus"
    )

    g.savefig("static/images/pairplot.png")
    plt.close(g.fig)

    # ==========================================================
    # 14. Outlier Detection
    # ==========================================================

    plt.figure(figsize=(15,7))

    sns.boxplot(

        data=df[

            [

                "CGPA",

                "AttendancePercent",

                "Internships",

                "Projects",

                "AptitudeTestScore",

                "CodingTestScore",

                "Salary Package"

            ]

        ],

        orient="h"

    )

    plt.title("Outlier Detection")

    plt.tight_layout()
    plt.savefig("static/images/outliers.png")
    plt.close()

    # ==========================================================
    # 15. Placement by Gender
    # ==========================================================

    plt.figure(figsize=(7,5))

    sns.countplot(

        x="Gender",

        hue="PlacementStatus",

        data=df_visual

    )

    plt.title("Placement by Gender")

    plt.grid(axis="y")

    plt.tight_layout()
    plt.savefig("static/images/gender_placement.png")
    plt.close()

    # ==========================================================
    # 16. Placement by Stream
    # ==========================================================

    plt.figure(figsize=(10,5))

    sns.countplot(

        x="Stream",

        hue="PlacementStatus",

        data=df_visual

    )

    plt.xticks(rotation=45)

    plt.title("Placement by Stream")

    plt.grid(axis="y")

    plt.tight_layout()
    plt.savefig("static/images/stream_placement.png")
    plt.close()

    print("=" * 100)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 100)

    # ==========================================================
    # PART 3 : DATA PREPROCESSING
    # ==========================================================

    print("=" * 100)
    print("DATA PREPROCESSING")
    print("=" * 100)

    # ==========================================================
    # DROP UNNECESSARY COLUMNS
    # ==========================================================

    drop_columns = [
        "StudentID",
        "IsAnomaly",
        "Salary Package"
    ]

    df = df.drop(columns=drop_columns)

    print("Dropped Columns")
    print(drop_columns)

    print("=" * 100)

    # ==========================================================
    # CHECK MISSING VALUES
    # ==========================================================

    print("Missing Values")

    print(df.isnull().sum())

    print("=" * 100)

    # ==========================================================
    # FEATURES AND TARGET
    # ==========================================================

    X = df.drop("PlacementStatus", axis=1)

    y = df["PlacementStatus"]

    print("Feature Shape :", X.shape)

    print("Target Shape :", y.shape)

    print("=" * 100)

    # ==========================================================
    # FEATURE TYPES
    # ==========================================================

    numeric_features = [

        "SGPA_Sem1",
        "SGPA_Sem2",
        "SGPA_Sem3",
        "SGPA_Sem4",
        "SGPA_Sem5",
        "SGPA_Sem6",
        "SGPA_Sem7",
        "SGPA_Sem8",

        "CGPA",
        "AttendancePercent",
        "Internships",
        "Projects",
        "Workshops",
        "Certifications",
        "Publications",
        "AptitudeTestScore",
        "SoftSkillsRating",
        "CodingTestScore",
        "MockInterviewScore"

    ]

    nominal_features = [

        "Gender",
        "City",
        "Stream",
        "Specialisation"

    ]

    ordinal_features = [

        "CollegeTier",
        "CGPA_Tier"

    ]

    binary_features = [

        "Hostel",
        "HistoryOfBacklogs",
        "ExtraCurricular"

    ]

    # ==========================================================
    # LABEL ENCODING (TARGET)
    # ==========================================================

    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(y)

    print("Target Classes")

    print(label_encoder.classes_)

    print("=" * 100)

    # ==========================================================
    # TRAIN TEST SPLIT
    # ==========================================================

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    print("Training Shape :", X_train.shape)

    print("Testing Shape :", X_test.shape)

    print("=" * 100)

    # ==========================================================
    # NUMERIC PIPELINE
    # ==========================================================

    numeric_pipeline = Pipeline(

        steps=[

            ("imputer",
             SimpleImputer(strategy="median")),

            ("scaler",
             MinMaxScaler())

        ]

    )

    # ==========================================================
    # NOMINAL PIPELINE
    # ==========================================================

    nominal_pipeline = Pipeline(

        steps=[

            ("imputer",
             SimpleImputer(strategy="most_frequent")),

            ("onehot",
             OneHotEncoder(handle_unknown="ignore"))

        ]

    )

    # ==========================================================
    # ORDINAL PIPELINE
    # ==========================================================
    ordinal_pipeline = Pipeline(

        steps=[

            ("imputer",
             SimpleImputer(strategy="most_frequent")),

            ("ordinal",
             OrdinalEncoder(
                 handle_unknown="use_encoded_value",
                 unknown_value=-1
             ))

        ]

    )

    # ==========================================================
    # BINARY PIPELINE
    # ==========================================================
    binary_pipeline = Pipeline(

        steps=[

            ("imputer",
             SimpleImputer(strategy="most_frequent")),

            ("ordinal",
             OrdinalEncoder(
                 handle_unknown="use_encoded_value",
                 unknown_value=-1
             ))

        ]

    )

    # ==========================================================
    # COLUMN TRANSFORMER
    # ==========================================================

    preprocessor = ColumnTransformer(

        transformers=[

            (

                "numeric",

                numeric_pipeline,

                numeric_features

            ),

            (

                "nominal",

                nominal_pipeline,

                nominal_features

            ),

            (

                "ordinal",

                ordinal_pipeline,

                ordinal_features

            ),

            (

                "binary",

                binary_pipeline,

                binary_features

            )

        ]

    )

    # ==========================================================
    # FIT TRAINING DATA
    # ==========================================================

    X_train = preprocessor.fit_transform(X_train)

    # ==========================================================
    # TRANSFORM TEST DATA
    # ==========================================================

    X_test = preprocessor.transform(X_test)

    print("Training Shape After Encoding")

    print(X_train.shape)

    print()

    print("Testing Shape After Encoding")

    print(X_test.shape)

    print("=" * 100)

    print("PREPROCESSING COMPLETED SUCCESSFULLY")

    print("=" * 100)

    # ==========================================================
    # PART 4 : MODEL TRAINING
    # ==========================================================

    print("=" * 100)
    print("MODEL TRAINING")
    print("=" * 100)

    # Convert sparse matrix to dense array
    try:
        X_train_dense = X_train.toarray()
        X_test_dense = X_test.toarray()
    except:
        X_train_dense = X_train
        X_test_dense = X_test

    # ==========================================================
    # CREATE MODELS
    # ==========================================================

    models = {

        "Logistic Regression":
            LogisticRegression(max_iter=1000),

        "Decision Tree":
            DecisionTreeClassifier(random_state=42),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=200,
                random_state=42
            ),

        "KNN":
            KNeighborsClassifier(n_neighbors=5),

        "Naive Bayes":
            GaussianNB(),

        "Support Vector Machine":
            SVC(
                kernel="linear",
                random_state=42
            )

    }

    accuracy_dict = {}

    trained_models = {}

    # ==========================================================
    # TRAIN ALL MODELS
    # ==========================================================

    for name, model in models.items():

        print("=" * 100)
        print(name)
        print("=" * 100)

        if name == "Naive Bayes":

            model.fit(
                X_train_dense,
                y_train
            )

            prediction = model.predict(
                X_test_dense
            )

        else:

            model.fit(
                X_train,
                y_train
            )

            prediction = model.predict(
                X_test
            )

        trained_models[name] = model

        accuracy = accuracy_score(
            y_test,
            prediction
        )

        accuracy_dict[name] = accuracy

        print("Accuracy :", round(accuracy * 100, 2), "%")

        print()

        print("Classification Report")

        print(

            classification_report(

                y_test,

                prediction

            )

        )

        print("Reached confusion matrix")

        cm = confusion_matrix(

            y_test,

            prediction

        )

        print("Confusion Matrix")

        print(cm)

    print("=" * 100)

    # ==========================================================
    # ACCURACY COMPARISON
    # ==========================================================

    print("MODEL ACCURACY")

    for model_name, score in accuracy_dict.items():

        print(

            model_name,

            ":",

            round(score * 100, 2),

            "%"

        )

    print("=" * 100)

    # ==========================================================
    # BEST MODEL
    # ==========================================================

    best_model_name = max(

        accuracy_dict,

        key=accuracy_dict.get

    )

    best_accuracy = accuracy_dict[best_model_name]

    best_model = trained_models[best_model_name]

    print("BEST MODEL :", best_model_name)

    print("BEST ACCURACY :", round(best_accuracy * 100, 2), "%")

    print("=" * 100)

    # ==========================================================
    # FINAL PREDICTION
    # ==========================================================

    if best_model_name == "Naive Bayes":

        final_prediction = best_model.predict(

            X_test_dense

        )

    else:

        final_prediction = best_model.predict(

            X_test

        )

    # ==========================================================
    # FINAL ACCURACY
    # ==========================================================

    print("FINAL ACCURACY")

    print(

        accuracy_score(

            y_test,

            final_prediction

        )

    )

    print("=" * 100)

    # ==========================================================
    # FINAL REPORT
    # ==========================================================

    print("FINAL CLASSIFICATION REPORT")

    print(

        classification_report(

            y_test,

            final_prediction

        )

    )

    print("=" * 100)

    # ==========================================================
    # FINAL CONFUSION MATRIX
    # ==========================================================

    cm = confusion_matrix(

        y_test,

    final_prediction

    )

    plt.figure(figsize=(6,5))

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues"

    )

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.tight_layout()
    plt.savefig("static/images/confusion_matrix.png")
    plt.close()

    # ==========================================================
    # ACCURACY GRAPH
    # ==========================================================

    plt.figure(figsize=(10,5))

    plt.bar(

        accuracy_dict.keys(),

        accuracy_dict.values()

    )

    plt.xticks(rotation=20)

    plt.ylabel("Accuracy")

    plt.title("Machine Learning Model Comparison")

    plt.tight_layout()
    plt.savefig("static/images/model_accuracy.png")
    plt.close()

    # ==========================================================
    # SAMPLE PREDICTIONS
    # ==========================================================

    decoded_prediction = label_encoder.inverse_transform(

        final_prediction[:10]

    )

    print("Sample Predictions")

    print(decoded_prediction)

    print("=" * 100)

    print("PROJECT COMPLETED SUCCESSFULLY")

    # ==========================================================
    # RETURN TO FLASK
    # ==========================================================
    return (
        best_model,
        preprocessor,
        label_encoder,
        accuracy_dict,
        best_model_name,
        round(best_accuracy * 100, 2)
    )
