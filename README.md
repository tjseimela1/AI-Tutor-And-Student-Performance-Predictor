# Student AI Predictor – EduPulse

An AI-powered student performance prediction and tutoring system built using Python, FastAPI, Machine Learning and AI integration.

## 1. Project Overview

Student AI Predictor is designed to help students and educators understand and predict student academic performance.

The system uses a Machine Learning model (Random Forest) to predict student performance into three categories:

- **Low** – Lower predicted performance.
- **Middle** – Average predicted performance.
- **High** – Higher predicted performance.

The project also includes an AI chatbot that assists students by answering academic questions.

## 2. Technologies Used

- Python
- FastAPI
- HTML
- CSS
- JavaScript
- Scikit-learn
- Pandas
- NumPy
- Groq API
- Uvicorn

## 3. Requirements

Before launching the project, make sure you have installed:

1. Python (3.10 or newer recommended).
2. Visual Studio Code.
3. Git.
4. An internet connection.
5. A Groq API key for the AI chatbot.

## 4. Download the Project

Clone the GitHub repository:

```bash
git clone https://github.com/tjseimela1/AI-Tutor-And-Student-Performance-Predictor.git
```

Open the project folder:

```bash
cd AI-Tutor-And-Student-Performance-Predictor
```

## 5. Create a Virtual Environment

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

## 6. Install Dependencies

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

## 7. Configure the Groq API

The AI chatbot requires a Groq API key.

1. Visit https://console.groq.com/keys
2. Create an account or sign in.
3. Generate an API key.
4. Create a file named `.env` in the main project folder.
5. Add the following:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace `your_groq_api_key_here` with your actual API key.

**Important:** Never upload your `.env` file or API key to GitHub.

## 8. Train the Machine Learning Model

Before launching the application, train the prediction model:

```bash
python train_model.py
```

This generates the trained model used by the application.

The project uses the dataset:

```text
data/xAPI-Edu-Data.csv
```

The trained model is saved as:

```text
models/student_performance_model.pkl
```

## 9. Launch the Application

Start the FastAPI application using Uvicorn:

```bash
uvicorn app:app --reload
```

Once the application starts successfully, open your browser and visit:

http://127.0.0.1:8000

The application should now be running locally.

**EduPulse – AI-powered learning and student performance prediction.**
