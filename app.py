from flask import Flask, render_template, request
from models.model import train_model
import pandas as pd
import os
from werkzeug.utils import secure_filename
import traceback

app = Flask(__name__)

# ==========================================================
# TRAIN MODEL
# ==========================================================

print("Training Started...")
(
    model,
    preprocessor,
    label_encoder,
    accuracy_dict,
    best_model_name,
    best_accuracy
) = train_model()
print("Best Model:", best_model_name)
print("Model:", model)
print("Training Completed")

DATASET = "data/placement_predict_50k_Dataset.csv"

# ==========================================================
# DASHBOARD
# ==========================================================

@app.route("/")
def dashboard():

    df = pd.read_csv(DATASET)

    total_students = len(df)
    placed_students = len(df[df["PlacementStatus"] == 1])
    not_placed = len(df[df["PlacementStatus"] == 0])

    accuracy = best_accuracy

    return render_template(
        "dashboard.html",
        total_students=total_students,
        placed_students=placed_students,
        not_placed=not_placed,
        accuracy=accuracy
    )

# ==========================================================
# ABOUT
# ==========================================================

@app.route("/about")
def about():
    return render_template("about.html")

# ==========================================================
# STUDENTS
# ==========================================================

@app.route("/students")
def students():

    df = pd.read_csv(DATASET)

    student_list = df.to_dict(orient="records")

    return render_template(
        "students.html",
        students=student_list
    )

# ==========================================================
# PREDICTION PAGE
# ==========================================================

@app.route("/prediction")
def prediction():
    return render_template("prediction.html")

# ==========================================================
# ANALYTICS
# ==========================================================

@app.route("/analytics")
def analytics():

    df = pd.read_csv(DATASET)

    total_students = len(df)

    placed_students = len(df[df["PlacementStatus"] == 1])

    not_placed = len(df[df["PlacementStatus"] == 0])

    placement_percentage = round(
        (placed_students / total_students) * 100,
        2
    )

    gender = df["Gender"].value_counts().to_dict()

    stream = df["Stream"].value_counts().to_dict()

    return render_template(

        "analytics.html",

        total_students=total_students,

        placed_students=placed_students,

        not_placed=not_placed,

        placement_percentage=placement_percentage,

        gender=gender,

        stream=stream

    )
# ==========================================================
# EDA
# ==========================================================

@app.route("/eda")
def eda():

    return render_template("eda.html")

# ==========================================================
# MISSING VALUES
# ==========================================================

@app.route("/missing")
def missing():

    df = pd.read_csv(DATASET)

    missing_values = df.isnull().sum()

    duplicate_values = df.duplicated().sum()

    dataset_shape = df.shape

    column_names = list(df.columns)

    data_types = df.dtypes

    return render_template(

        "missing.html",

        missing=missing_values,

        duplicates=duplicate_values,

        shape=dataset_shape,

        columns=column_names,

        dtypes=data_types

    )

# ==========================================================
# MODEL PERFORMANCE
# ==========================================================

@app.route("/performance")
def performance():

    return render_template(
        "performance.html",
        accuracy_dict=accuracy_dict,
        best_model=best_model_name,
        best_accuracy=best_accuracy
    )
# ==========================================================
# UPLOAD DATASET
# ==========================================================

@app.route("/upload", methods=["GET", "POST"])
def upload():

    if request.method == "POST":

        file = request.files.get("dataset")

        if file and file.filename != "":

            filename = secure_filename(file.filename)
            UPLOAD_FOLDER = "data"
            os.makedirs(UPLOAD_FOLDER, exist_ok=True)

            file.save(os.path.join(UPLOAD_FOLDER, filename))

            return render_template(
                "upload.html",
                message="Dataset uploaded successfully!"
            )

        return render_template(
            "upload.html",
            message="Please select a CSV file."
        )

    return render_template("upload.html")

# ==========================================================
# PREDICTION
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    student = {

        "Gender": request.form["Gender"],
        "City": request.form["City"],
        "CollegeTier": request.form["CollegeTier"],
        "Stream": request.form["Stream"],
        "Specialisation": request.form["Specialisation"],
        "Hostel": request.form["Hostel"],
        "HistoryOfBacklogs": request.form["HistoryOfBacklogs"],

        "SGPA_Sem1": float(request.form["SGPA_Sem1"]),
        "SGPA_Sem2": float(request.form["SGPA_Sem2"]),
        "SGPA_Sem3": float(request.form["SGPA_Sem3"]),
        "SGPA_Sem4": float(request.form["SGPA_Sem4"]),
        "SGPA_Sem5": float(request.form["SGPA_Sem5"]),
        "SGPA_Sem6": float(request.form["SGPA_Sem6"]),
        "SGPA_Sem7": float(request.form["SGPA_Sem7"]),
        "SGPA_Sem8": float(request.form["SGPA_Sem8"]),

        "CGPA": float(request.form["CGPA"]),
        "AttendancePercent": float(request.form["AttendancePercent"]),

        "Internships": int(request.form["Internships"]),
        "Projects": int(request.form["Projects"]),
        "Workshops": int(request.form["Workshops"]),
        "Certifications": int(request.form["Certifications"]),
        "Publications": int(request.form["Publications"]),

        "AptitudeTestScore": float(request.form["AptitudeTestScore"]),
        "SoftSkillsRating": float(request.form["SoftSkillsRating"]),
        "CodingTestScore": float(request.form["CodingTestScore"]),
        "MockInterviewScore": float(request.form["MockInterviewScore"]),

        "ExtraCurricular": request.form["ExtraCurricular"],
        "CGPA_Tier": request.form["CGPA_Tier"]
    }

    input_df = pd.DataFrame([student])

    print("====================================")
    print(input_df)
    print("====================================")

    try:
        print(input_df)
        print(input_df.to_dict())

        print("STEP 1")

        processed = preprocessor.transform(input_df)

        print("STEP 2")

        try:
            processed = processed.toarray()
        except:
            pass

        print("STEP 3")

        prediction = model.predict(processed)

        print("STEP 4")
        print(prediction)

        prediction = label_encoder.inverse_transform(prediction)

        print("STEP 5")
        print(prediction)

        prediction = prediction[0]

        return render_template(
            "prediction.html",
            prediction=prediction
        )

    except Exception as e:
        traceback.print_exc()

        return render_template(
            "prediction.html",
            prediction="Error: " + str(e)
        )

# ==========================================================

if __name__ == "__main__":
    app.run(debug=True)