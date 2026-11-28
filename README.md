  # FocusPulse
### Social Media Impact & Productivity Prediction System

FocusPulse is a machine learning-powered web application designed to predict an individual's productivity level based on social media usage, digital habits, work patterns, and lifestyle factors.

The system uses an XGBoost classification model to classify productivity into two categories: **High Productivity** and **Low Productivity**, providing a prediction confidence score through an interactive Streamlit interface.

## Overview

Digital distractions, excessive notifications, sleep patterns, and work habits can influence how people manage their time and maintain focus.

FocusPulse explores these factors through a machine learning approach, allowing users to enter their daily habits and receive a predicted productivity classification.

## Key Features

- **Productivity Prediction:** Classifies productivity into High or Low categories.
- **Social Media Analysis:** Considers daily social media usage, notifications, preferred platforms, and screen time before sleep.
- **Lifestyle Factors:** Evaluates sleep duration, stress levels, coffee consumption, and offline time.
- **Work Habits:** Considers working hours, breaks, and job satisfaction.
- **Feature Engineering:** Calculates additional indicators to represent behavioral patterns.
- **Interactive Dashboard:** Provides a user-friendly interface built with Streamlit.
- **Prediction Confidence:** Displays the model's predicted class probability.

## Machine Learning Approach

The application uses a trained XGBoost classifier with a preprocessing pipeline consisting of:

1. **Feature Engineering:** Generates additional behavioral indicators.
2. **Feature Scaling:** Transforms input features using a pre-trained scaler.
3. **Feature Selection:** Selects relevant features using a pre-trained feature selector.
4. **Classification:** Uses the XGBoost model to predict the productivity category.
5. **Probability Estimation:** Retrieves the predicted class probabilities.

### Engineered Features

| Feature | Description |
|---|---|
| Distraction Index | Combines social media usage time and notification frequency. |
| Stress Index | Derived from the reported stress level. |
| Time Efficiency | Relates working hours to social media usage and work breaks. |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| XGBoost | Classification model |
| Scikit-learn | Data preprocessing and feature selection |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Joblib | Model and preprocessing artifact loading |

## Project Structure

```text
FocusPulse/
│
├── app.py
├── requirements.txt
│
├── data_seat/
│   └── social_media_vs_productivity.csv
│
├── xgb_model.pkl
├── scaler.pkl
└── feature_selector.pkl
```

## Getting Started

### Prerequisites

- Python installed on your system.
- Git.
- pip package manager.

### 1. Clone the Repository

```bash
git clone https://github.com/mohamedkhaled128/project_pattern.git
cd project_pattern
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Model Artifacts

The application requires three pre-trained artifacts:

- `xgb_model.pkl`: Trained XGBoost classification model.
- `scaler.pkl`: Feature scaling object.
- `feature_selector.pkl`: Feature selection object.

These files are loaded automatically when the application starts.

## Prediction Output

After completing the input form, the application displays:

- **Productivity Classification:** HIGH or LOW.
- **Prediction Confidence:** The probability assigned to the predicted class by the model.

*Note: Prediction confidence represents the model's estimated probability, not the model's overall test accuracy.*

## Project Purpose

FocusPulse demonstrates how machine learning can be integrated into an interactive application to explore the relationship between digital behavior, lifestyle habits, and productivity patterns.

It is an exploratory predictive system and does not establish causal relationships between individual habits and productivity.

## Author

**Mohamed Khaled**

Computer Science Student | Machine Learning & Software Development

- GitHub: [@mohamedkhaled128](https://github.com/mohamedkhaled128)
- Project Repository: [FocusPulse](https://github.com/mohamedkhaled128/project_pattern)

---

*Built with Python, Machine Learning, and Streamlit.*
