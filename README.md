# AI-Resume-Parser-and-Resume-Analyzer
AI-powered Resume Parser and Analyzer built using NLP, Machine Learning, and Streamlit. Upload PDF resumes to get resume category prediction, skill extraction, resume scoring, and AI-based recommendations using TF-IDF and SVM models.

This application allows users to upload PDF resumes and get intelligent resume analysis including:

Resume Category Prediction,
Skill Extraction,
Resume Scoring,
AI-Based Recommendations

The project uses TF-IDF vectorization and SVM classification for resume categorization.

# Features

✅ Upload PDF Resume

✅ Extract Resume Text

✅ Resume Category Prediction

✅ Skill Extraction

✅ Resume Score Generation

✅ AI Recommendations

✅ NLP-Based Resume Processing

✅ Machine Learning Classification

✅ Interactive Streamlit Web App

# Tech Stack

Python,
Streamlit,
NLTK,
scikit-learn,
pdfplumber,
TF-IDF Vectorization,
SVM (Support Vector Machine).

# Setup and Usage

Follow these steps to set up and run the project locally:

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download required NLTK data:**
   ```bash
   python download_nltk.py
   ```

4. **Train and save models (optional if pre-trained artifacts are missing):**
   ```bash
   python train_model.py
   python save_model.py
   ```

5. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

# Project Structure

AI-Resume-Parser/
│

├── dataset/

│   └── Resume.csv

│

├── app.py

├── save_model.py

├── model.pkl

├── tfidf.pkl

├── requirements.txt

│

└── venv/

# How It Works

User uploads a PDF resume

PDF text is extracted using pdfplumber

Resume text is cleaned using NLP preprocessing

TF-IDF converts text into vectors

SVM model predicts resume category

Skills are extracted from resume

Resume score is calculated

AI recommendations are displayed

# Future Enhancements

ATS Compatibility Checker,
Job Recommendation System,
Resume Ranking,
Multi-language Resume Support,
AI Chat Assistant,
Resume Improvement Suggestions,
Cloud Deployment

# Dataset
Kaggle Resume Dataset

# Author
Himabindu Karri

# Support
Star the repository and follow  for more..

# License
This project is developed for educational and portfolio purposes.
