from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

FEATURE_COLS = [
    "age",
    "daily_social_media_time",
    "number_of_notifications",
    "work_hours_per_day",
    "stress_level",
    "sleep_hours",
    "screen_time_before_sleep",
    "breaks_during_work",
    "uses_focus_apps",
    "has_digital_wellbeing_enabled",
    "coffee_consumption_per_day",
    "days_feeling_burnout_per_month",
    "weekly_offline_hours",
    "job_satisfaction_score",
    "distraction_index",
    "stress_index",
    "time_efficiency",
    "gender_Male",
    "gender_Other",
    "job_type_Finance",
    "job_type_Health",
    "job_type_IT",
    "job_type_Student",
    "job_type_Unemployed",
    "social_platform_preference_Instagram",
    "social_platform_preference_Telegram",
    "social_platform_preference_TikTok",
    "social_platform_preference_Twitter",
]


@st.cache_resource
def load_assets():
    model = joblib.load(BASE_DIR / "xgb_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    selector = joblib.load(BASE_DIR / "feature_selector.pkl")
    return model, scaler, selector


def build_input(
    age,
    daily_social_media_time,
    number_of_notifications,
    work_hours_per_day,
    stress_level,
    sleep_hours,
    screen_time_before_sleep,
    breaks_during_work,
    uses_focus_apps,
    has_digital_wellbeing_enabled,
    coffee_consumption_per_day,
    days_feeling_burnout_per_month,
    weekly_offline_hours,
    job_satisfaction_score,
    gender,
    job_type,
    platform,
):
    row = {feature: 0 for feature in FEATURE_COLS}

    row["age"] = age
    row["daily_social_media_time"] = daily_social_media_time
    row["number_of_notifications"] = number_of_notifications
    row["work_hours_per_day"] = work_hours_per_day
    row["stress_level"] = stress_level
    row["sleep_hours"] = sleep_hours
    row["screen_time_before_sleep"] = screen_time_before_sleep
    row["breaks_during_work"] = breaks_during_work
    row["uses_focus_apps"] = int(bool(uses_focus_apps))
    row["has_digital_wellbeing_enabled"] = int(bool(has_digital_wellbeing_enabled))
    row["coffee_consumption_per_day"] = coffee_consumption_per_day
    row["days_feeling_burnout_per_month"] = days_feeling_burnout_per_month
    row["weekly_offline_hours"] = weekly_offline_hours
    row["job_satisfaction_score"] = job_satisfaction_score

    row["distraction_index"] = daily_social_media_time + (number_of_notifications / 10)
    row["stress_index"] = stress_level * 5
    row["time_efficiency"] = work_hours_per_day / max(daily_social_media_time + breaks_during_work, 1)

    if gender == "Male":
        row["gender_Male"] = 1
    elif gender == "Other":
        row["gender_Other"] = 1

    job_col = f"job_type_{job_type}"
    if job_col in row:
        row[job_col] = 1

    platform_col = f"social_platform_preference_{platform}"
    if platform_col in row:
        row[platform_col] = 1

    return pd.DataFrame([row])[FEATURE_COLS]


def predict_productivity(input_df):
    model, scaler, selector = load_assets()
    scaled = scaler.transform(input_df)
    selected = selector.transform(scaled)
    prediction = model.predict(selected)[0]
    probabilities = model.predict_proba(selected)[0]
    confidence = float(max(probabilities) * 100)
    label = "HIGH" if int(prediction) == 1 else "LOW"
    return label, confidence


def main():
    st.set_page_config(page_title="Productivity Predictor", page_icon="📊", layout="centered")

    st.title("Productivity Predictor")
    st.write("Fill in the form below to predict your productivity level.")

    try:
        load_assets()
    except FileNotFoundError as error:
        st.error(f"Missing file: {error}")
        st.stop()

    with st.form("productivity_form"):
        st.subheader("Personal Info")
        age = st.slider("Age", 16, 70, 25)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        job_type = st.selectbox("Job Type", ["Finance", "Health", "IT", "Student", "Unemployed"])

        st.subheader("Social Media")
        daily_social_media_time = st.slider("Daily social media time (hours)", 0.0, 12.0, 3.0, 0.5)
        number_of_notifications = st.number_input("Notifications per day", min_value=0, max_value=300, value=50, step=5)
        platform = st.selectbox("Preferred platform", ["Instagram", "Telegram", "TikTok", "Twitter"])
        screen_time_before_sleep = st.slider("Screen time before sleep (hours)", 0.0, 6.0, 1.0, 0.5)

        st.subheader("Work & Lifestyle")
        work_hours_per_day = st.slider("Work hours per day", 0.0, 16.0, 8.0, 0.5)
        sleep_hours = st.slider("Sleep hours", 3.0, 12.0, 7.0, 0.5)
        breaks_during_work = st.number_input("Breaks during work", min_value=0, max_value=20, value=3, step=1)
        coffee_consumption_per_day = st.number_input("Coffee cups per day", min_value=0, max_value=15, value=2, step=1)
        weekly_offline_hours = st.number_input("Weekly offline hours", min_value=0, max_value=100, value=10, step=1)

        st.subheader("Self Assessment")
        stress_level = st.slider("Stress level", 1, 10, 5)
        days_feeling_burnout_per_month = st.number_input("Burnout days per month", min_value=0, max_value=31, value=4, step=1)
        job_satisfaction_score = st.slider("Job satisfaction score", 1, 10, 6)
        uses_focus_apps = st.selectbox("Uses focus apps", ["No", "Yes"])
        has_digital_wellbeing_enabled = st.selectbox("Digital wellbeing enabled", ["No", "Yes"])

        submitted = st.form_submit_button("Predict Productivity")

    if submitted:
        input_df = build_input(
            age=age,
            daily_social_media_time=daily_social_media_time,
            number_of_notifications=number_of_notifications,
            work_hours_per_day=work_hours_per_day,
            stress_level=stress_level,
            sleep_hours=sleep_hours,
            screen_time_before_sleep=screen_time_before_sleep,
            breaks_during_work=breaks_during_work,
            uses_focus_apps=uses_focus_apps == "Yes",
            has_digital_wellbeing_enabled=has_digital_wellbeing_enabled == "Yes",
            coffee_consumption_per_day=coffee_consumption_per_day,
            days_feeling_burnout_per_month=days_feeling_burnout_per_month,
            weekly_offline_hours=weekly_offline_hours,
            job_satisfaction_score=job_satisfaction_score,
            gender=gender,
            job_type=job_type,
            platform=platform,
        )

        label, confidence = predict_productivity(input_df)

        st.subheader("Result")
        st.write(f"Productivity: **{label}**")
        st.write(f"Confidence: **{confidence:.1f}%**")
        st.write("Your habits are affecting your productivity.")


if __name__ == "__main__":
    main()
