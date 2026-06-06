import streamlit as st
import re
import nltk
# pyrefly: ignore [missing-import]
import pdfplumber
import pickle

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# -----------------------------------
# Streamlit Page Config
# -----------------------------------
st.set_page_config(
    page_title="AI Resume Parser",
    page_icon="📄",
    layout="wide"
)

# -----------------------------------
# Inject Custom CSS Theme
# -----------------------------------
st.markdown("""
    <style>
        /* Import Google Font */
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
        
        /* Apply fonts globally */
        html, body, [class*="css"], .stMarkdown {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
        }
        
        /* Custom card wrapper */
        .custom-card {
            background-color: var(--secondary-background-color);
            color: var(--text-color);
            border: 1px solid rgba(128, 128, 128, 0.15);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.03), 0 2px 4px -1px rgba(0, 0, 0, 0.02);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .custom-card:hover {
            box-shadow: 0 12px 20px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -2px rgba(0, 0, 0, 0.04);
            transform: translateY(-2px);
            border-color: rgba(99, 102, 241, 0.4);
        }
        
        /* Modern Skill Chips */
        .skill-tag {
            display: inline-block;
            background-color: rgba(99, 102, 241, 0.08);
            color: var(--text-color);
            padding: 6px 14px;
            border-radius: 50px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid rgba(99, 102, 241, 0.3);
            transition: all 0.2s ease;
            margin: 4px;
        }
        .skill-tag:hover {
            background: linear-gradient(135deg, #6366f1, #a855f7);
            color: white !important;
            transform: scale(1.05);
            box-shadow: 0 4px 10px rgba(99, 102, 241, 0.2);
            border-color: transparent;
        }
        
        /* Style Streamlit widgets */
        .stFileUploader {
            padding: 10px;
            border-radius: 12px;
            background-color: rgba(128, 128, 128, 0.05);
            border: 1px dashed rgba(128, 128, 128, 0.25);
        }
        
        /* Custom category badge */
        .category-badge {
            display: inline-block;
            background: linear-gradient(135deg, #6366f1, #a855f7);
            color: white !important;
            padding: 10px 24px;
            border-radius: 50px;
            font-weight: 700;
            font-size: 1.3rem;
            box-shadow: 0 10px 20px rgba(99, 102, 241, 0.25);
            letter-spacing: 0.5px;
            margin-top: 10px;
        }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------
# Sidebar
# -----------------------------------
st.sidebar.markdown("""
    <div style="text-align: center; margin-bottom: 20px; padding-top: 10px;">
        <div style="font-size: 3.5rem; margin-bottom: 10px;">📄</div>
        <h2 style="margin: 0; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.6rem; background: linear-gradient(135deg, #6366f1, #a855f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Resume Analyzer</h2>
        <span style="font-size: 0.8rem; color: gray; background: rgba(99, 102, 241, 0.1); padding: 4px 10px; border-radius: 12px; font-weight: 700; color: #6366f1; letter-spacing: 0.5px;">NLP Engine v1.0</span>
    </div>
    
    <hr style="margin: 20px 0; border: none; border-top: 1px solid rgba(128, 128, 128, 0.15);">
    
    <div style="background-color: rgba(99, 102, 241, 0.04); padding: 18px; border-radius: 12px; border: 1px solid rgba(99, 102, 241, 0.15); border-left: 4px solid #6366f1;">
        <h4 style="margin: 0 0 12px 0; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.95rem; font-weight: 700; color: #6366f1;">FEATURES INCLUDED:</h4>
        <ul style="list-style: none; padding-left: 0; margin: 0; font-size: 0.85rem; line-height: 2.0; font-weight: 500;">
            <li style="margin-bottom: 6px;">🎯 <strong>Role Classifier</strong></li>
            <li style="margin-bottom: 6px;">🛠 <strong>Skills Extractor</strong></li>
            <li style="margin-bottom: 6px;">📊 <strong>Resume Score Card</strong></li>
            <li style="margin-bottom: 0px;">💡 <strong>AI Recommendations</strong></li>
        </ul>
    </div>
""", unsafe_allow_html=True)

# -----------------------------------
# Download NLTK Resources
# -----------------------------------
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# -----------------------------------
# Load Saved Model & TF-IDF
# -----------------------------------
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# -----------------------------------
# Text Cleaning Function
# -----------------------------------
def clean_resume(text):

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+', '', text)

    # Remove Emails
    text = re.sub(r'\S+@\S+', '', text)

    # Remove Special Characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove Extra Spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenization
    tokens = word_tokenize(text)

    # Stopwords
    stop_words = set(stopwords.words('english'))

    # Remove Stopwords
    filtered_words = [
        word for word in tokens
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(filtered_words)

# -----------------------------------
# Skills Database
# -----------------------------------
skills = [

    # Programming Languages
    "python",
    "java",
    "c",
    "c++",
    "javascript",
    "typescript",

    # Frontend
    "html",
    "css",
    "react",
    "redux",
    "tailwind",
    "bootstrap",

    # Backend
    "nodejs",
    "express",
    "django",
    "flask",
    "fastapi",

    # Database
    "mysql",
    "postgresql",
    "mongodb",
    "firebase",
    "sql",

    # AI / ML
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "nlp",
    "data science",
    "tensorflow",
    "pytorch",

    # Tools
    "git",
    "github",
    "docker",
    "kubernetes",
    "postman",

    # Cloud
    "aws",
    "azure",
    "cloud computing",

    # Concepts
    "web development",
    "system design",
    "problem solving",
    "rest api",
    "data structures",
    "algorithms"
]

# -----------------------------------
# Main Title Banner
# -----------------------------------
st.markdown("""
    <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 30px; padding: 10px 0;">
        <div style="background: linear-gradient(135deg, #6366f1, #a855f7); padding: 12px; border-radius: 14px; display: inline-flex; align-items: center; justify-content: center; box-shadow: 0 4px 15px rgba(99, 102, 241, 0.25);">
            <svg xmlns="http://www.w3.org/2000/svg" width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>
                <polyline points="14 2 14 8 20 8"/>
                <line x1="16" y1="13" x2="8" y2="13"/>
                <line x1="16" y1="17" x2="8" y2="17"/>
                <line x1="10" y1="9" x2="8" y2="9"/>
            </svg>
        </div>
        <div>
            <h1 style="margin: 0; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 2.3rem; font-weight: 800; background: linear-gradient(135deg, #6366f1, #a855f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">AI Resume Parser & Analyzer</h1>
            <p style="margin: 5px 0 0 0; color: gray; font-size: 1rem; font-weight: 500;">Extract skills, evaluate matching scores, and predict categories instantaneously using NLP.</p>
        </div>
    </div>
""", unsafe_allow_html=True)

# -----------------------------------
# File Upload
# -----------------------------------
uploaded_file = st.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

# -----------------------------------
# Resume Processing
# -----------------------------------
if uploaded_file is not None:

    text = ""

    try:

        # Read PDF
        with pdfplumber.open(uploaded_file) as pdf:

            for page in pdf.pages:

                extracted_text = page.extract_text()

                if extracted_text:
                    text += extracted_text

        # -----------------------------------
        # Clean Resume
        # -----------------------------------
        cleaned_resume = clean_resume(text)

        # -----------------------------------
        # TF-IDF Transformation
        # -----------------------------------
        resume_vector = tfidf.transform([cleaned_resume])

        # -----------------------------------
        # Prediction
        # -----------------------------------
        prediction = model.predict(resume_vector)

        # -----------------------------------
        # Skill Extraction
        # -----------------------------------
        found_skills = []

        for skill in skills:

            if skill in cleaned_resume:
                found_skills.append(skill)

        # -----------------------------------
        # Resume Score
        # -----------------------------------
        score = min(len(found_skills) * 5, 100)

        # Determine Score Status & Colors
        if score < 50:
            score_color = "#ef4444"
            score_color_start = "#fca5a5"
            score_color_end = "#ef4444"
            score_status = "Action Required (Low)"
        elif score < 80:
            score_color = "#f59e0b"
            score_color_start = "#fde047"
            score_color_end = "#f59e0b"
            score_status = "Good Potential (Average)"
        else:
            score_color = "#10b981"
            score_color_start = "#6ee7b7"
            score_color_end = "#10b981"
            score_status = "Strong Profile (Excellent)"

        # -----------------------------------
        # Recommendations
        # -----------------------------------
        recommendations = []

        if "aws" not in found_skills:
            recommendations.append("Learn AWS or Cloud Computing")

        if "docker" not in found_skills:
            recommendations.append("Add Docker projects")

        if "machine learning" not in found_skills:
            recommendations.append("Explore Machine Learning basics")

        if "github" not in found_skills:
            recommendations.append("Add GitHub project links")

        if score < 50:
            recommendations.append(
                "Add more technical projects and certifications"
            )

        # -----------------------------------
        # Layout / Display Results
        # -----------------------------------
        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            # Predicted Category Card
            st.markdown(f"""
                <div class="custom-card" style="text-align: center; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 180px;">
                    <div style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; color: gray; margin-bottom: 8px;">
                        🎯 Predicted Category
                    </div>
                    <div class="category-badge">
                        {prediction[0]}
                    </div>
                </div>
            """, unsafe_allow_html=True)

            # Resume Score Card
            st.markdown(f"""
                <div class="custom-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                        <span style="font-size: 0.9rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: gray;">📊 Resume Rating Score</span>
                        <span style="font-size: 1.4rem; font-weight: 800; color: {score_color};">{score}/100</span>
                    </div>
                    <div style="background-color: rgba(128, 128, 128, 0.15); border-radius: 10px; height: 12px; width: 100%; overflow: hidden; margin-bottom: 12px;">
                        <div style="background: linear-gradient(90deg, {score_color_start}, {score_color_end}); height: 100%; width: {score}%; border-radius: 10px;"></div>
                    </div>
                    <div style="font-size: 0.9rem; font-weight: 500;">
                        Status: <strong style="color: {score_color};">{score_status}</strong>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            # Extracted Text Collapsible Section
            with st.expander("📑 View Extracted Resume Text (Preview)", expanded=False):
                st.markdown(f"""
                    <div style="background-color: rgba(128, 128, 128, 0.05); padding: 15px; border-radius: 10px; border: 1px solid rgba(128, 128, 128, 0.15); max-height: 300px; overflow-y: auto; font-family: monospace; white-space: pre-wrap; font-size: 0.85rem; line-height: 1.5;">
{text[:3000]}
                    </div>
                """, unsafe_allow_html=True)

        with col2:
            # Extracted Skills Card
            if found_skills:
                skills_chips = "".join([f'<span class="skill-tag">{skill}</span>' for skill in found_skills])
                st.markdown(f"""
                    <div class="custom-card">
                        <div style="font-size: 0.9rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: gray; margin-bottom: 15px; display: flex; align-items: center; gap: 8px;">
                            <span>🛠 Extracted Skills</span>
                            <span style="background-color: rgba(99, 102, 241, 0.1); color: #6366f1; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 20px;">{len(found_skills)} Identified</span>
                        </div>
                        <div style="display: flex; flex-wrap: wrap; gap: 4px;">
                            {skills_chips}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="custom-card" style="text-align: center; padding: 30px 20px;">
                        <div style="font-size: 2.5rem; margin-bottom: 10px;">🔍</div>
                        <div style="font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: gray; font-size: 0.9rem; margin-bottom: 8px;">🛠 Extracted Skills</div>
                        <div style="font-weight: 600;">No technical skills detected.</div>
                        <div style="font-size: 0.85rem; color: gray; margin-top: 5px;">Try including keywords for programming languages or databases in your resume.</div>
                    </div>
                """, unsafe_allow_html=True)

            # Recommendations Card
            if recommendations:
                rec_items = "".join([
                    f'<li style="display: flex; align-items: flex-start; gap: 10px; margin-bottom: 12px; padding: 10px 14px; background-color: rgba(99, 102, 241, 0.04); border-radius: 8px; border: 1px solid rgba(99, 102, 241, 0.08); border-left: 4px solid #6366f1;"><span style="color: #6366f1; font-size: 1rem; line-height: 1;">⚡</span><span style="font-size: 0.9rem; font-weight: 500;">{rec}</span></li>'
                    for rec in recommendations
                ])
                st.markdown(f"""
                    <div class="custom-card">
                        <div style="font-size: 0.9rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: gray; margin-bottom: 15px;">
                            💡 AI Recommendations
                        </div>
                        <ul style="list-style: none; padding-left: 0; margin: 0;">
                            {rec_items}
                        </ul>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="custom-card" style="background-color: rgba(16, 185, 129, 0.04); border: 1px solid rgba(16, 185, 129, 0.08); border-left: 4px solid #10b981;">
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <span style="font-size: 1.2rem;">🏆</span>
                            <strong style="color: #10b981; text-transform: uppercase; letter-spacing: 0.05em; font-size: 0.9rem;">Perfect Match!</strong>
                        </div>
                        <div style="font-size: 0.9rem; margin-top: 6px; font-weight: 500;">Your resume shows solid alignment with core tech skills! No immediate recommendations.</div>
                    </div>
                """, unsafe_allow_html=True)

    except Exception as e:

        st.error(f"Error processing resume: {e}")