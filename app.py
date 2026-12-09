import streamlit as st        
import joblib
import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np  
from datetime import datetime

print("Streamlit imported successfully")
print("Joblib imported successfully")

#load my trained model and vectorizer
@st.cache_resource
def load_model():
    
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    
    return model, vectorizer
    
model, vectorizer = load_model() 

# ==========================================
# 4. INITIALIZE SESSION STATE
# ==========================================
if "screening_status" not in st.session_state:

    st.session_state.screening_status = "READY"

if "history" not in st.session_state:

    st.session_state.history = []
    
if  "activity_log" not in st.session_state:
    
    st.session_state.activity_log = []


if "last_prediction" not in st.session_state:

    st.session_state.last_prediction = None


if "last_confidence" not in st.session_state:

    st.session_state.last_confidence = 0.0
    

    
if "last_message" not in st.session_state:

    st.session_state.last_message = None
    
if "total_message" not in st.session_state:

    st.session_state.total_message = 0
    
if "spam_count" not in st.session_state:
    
    st.session_state.spam_count = 0
    
if "safe_count" not in st.session_state:
    
    st.session_state.safe_count = 0   


with st.sidebar:
    st.title("💌 AI SPAM DETECTOR")
    st.caption("Intelligent Security Platform")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Go to:",
        [
            "🏠 Dashboard",
            "🔍 Message Analysis",
            "📊 Analytics",
            "📜 History",
            "⚙️ About"
        ],
        index=0
    )


    st.markdown("""
    <div class="system-status">
        🔴SYSTEM ONLINE
        
    </div>
    """, unsafe_allow_html=True)
    

    st.caption("Powered by Machine Learning")



# ==========================================
# 5. STREAMLIT DESIGN CONFIGURATION
# ==========================================

st.markdown(
    """
    <style>

    /* Main Background */
    .stApp {
        background:
            radial-gradient(
                circle at 10% 10%,
                rgba(255, 218, 170, 0.35),
                transparent 35%
            ),
            radial-gradient(
                circle at 90% 20%,
                rgba(191, 145, 105, 0.18),
                transparent 35%
            ),
            linear-gradient(
                135deg,
                #101820,
                #142A2E,
                #101820
            );
            
        }
        
        h1, h2, h3 {
            color: #00D6C9 !important;
            font-weight: 800 !important;
            
            text-shadow:
                0 0 8px rgba(0, 214, 201, 0.25),
                0 0 14px rgba(212, 175, 55, 0.12);
        }

    
    /* ANIMATED AI AMBIENT WORKSPACE LIGHTING */

.stApp::before {
    content: "";
    position: fixed;
    top: 5%;
    left: 25%;
    width: 450px;
    height: 450px;

    background: radial-gradient(
        circle,
        rgba(0, 191, 255, 0.22),
        rgba(0, 214, 201, 0.12),
        transparent 70%
    );

    filter: blur(45px);
    pointer-events: none;
    z-index: 0;

    animation: aiAmbientMove 10s ease-in-out infinite alternate;
}

@keyframes aiAmbientMove {
    0% {
        transform: translate(0, 0);
    }

    50% {
        transform: translate(180px, 100px);
    }

    100% {
        transform: translate(-100px, 180px);
    }
}

/* Secondary Ambient Glow */
.stApp::after {
    content: "";
    position: fixed;
    bottom: 0;
    right: 5%;
    width: 400px;
    height: 400px;

    background: radial-gradient(
        circle,
        rgba(177, 128, 88, 0.15),
        transparent 70%
    );

    filter: blur(55px);
    pointer-events: none;
    z-index: 0;
}

    /* Sidebar */
    [data-testid="stSidebar"] {
        background:
            radial-gradient(
            circle at the top left,
            rgba(255, 245, 225, 0.8),
            transparent 45%
        ),
        linear-gradient(
            160deg,
            #EAD8C2,
            #D9BEA1,
            #C7A486
        );
        
        border-right: 1px solid rgba(255, 255, 255, 0.6);
        box-shadow: 5px 0 25px rgba(104, 72, 45, 0.8);
    }

    /* Main Headings */
    h1, h2, h3 {
        color: #65452F !important;
        font-weight: 800 !important;
    }
    
    /* RED & GOLD HEADING EFFECT */
.red-gold-heading {
    color: #FF3030 !important;
    font-weight: 900 !important;
    
    text-shadow:
        0 0 5px rgba(255, 48, 48, 0.9),
        0 0 12px rgba(0, 191, 255, 0.9),
        0 0 22px rgba(0, 191, 255, 0.6),
        0 0 30px rgba(192, 192, 192, 0.5);
        
    -webkit-text-stroke: 0.4px #C0C0C0;
    }
    
    /* GREEN + RED + BLACK ANALYTICS HEADING */
.analytics-heading {
    color: #00FF66 !important;
    font-weight: 900 !important;

    text-shadow:
        0 0 5px rgba(0, 255, 102, 0.9),
        0 0 12px rgba(255, 48, 48, 0.9),
        0 0 22px rgba(255, 48, 48, 0.5),
        0 0 30px rgba(0, 0, 0, 0.9);

    -webkit-text-stroke: 0.4px #000000;
    }
    
    /* BLACK + BLUE + WHITE ANALYTICS HEADING */
    .history-heading {
        color: #FFFFFF !important;
        font-weight: 900 !important;
    
        text-shadow:
            0 0 5px rgba(0, 191, 255, 0.9),
            0 0 12px rgba(0, 191, 255, 0.8),
            0 0 22px rgba(0, 191, 255, 0.5),
            0 0 30px rgba(0, 0, 0, 0.9);
    
        -webkit-text-stroke: 0.4px #000000;
    }
    
    /* CYAN + GREY + DARK CHARCOAL TECHNICAL INFORMATION HEADING */
        .technical-heading {
            color: #00FFFF !important;
            font-weight: 900 !important;
        
            text-shadow:
                0 0 5px rgba(0, 255, 255, 0.9),
                0 0 12px rgba(128, 128, 128, 0.8),
                0 0 22px rgba(0, 255, 255, 0.5),
                0 0 30px rgba(16, 24, 32, 0.9);
        
            -webkit-text-stroke: 0.4px #808080;
    }
        
    

    /* Paragraphs */
    p {
        color: #B8C2CC !important;
        line-height: 1.7;
    }


    /* DARK TEAL GLASS CONTAINERS */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(
        145deg,
        rgba(20, 42, 46, 0.85),
        rgba(16, 24, 32, 0.92)
    ) !important;

    border: 1px solid rgba(0, 214, 201, 0.35) !important;
    border-radius: 20px !important;

    box-shadow:
        0 8px 25px rgba(0, 0, 0, 0.25),
        0 0 15px rgba(0, 214, 201, 0.10);

    backdrop-filter: blur(16px);
    transition: all 0.3s ease;

    }
    
    /* Message History Table */
    [data-testid="stDataFrame"] {
        border: 1px solid #00BFFF !important;
        border-radius: 12px !important;
        box-shadow: 0 0 12px rgba(0, 191, 255, 0.25);
        overflow: hidden;
        
    }


    /* TEAL & GOLD BUTTONS */
.stButton > button {
    background: linear-gradient(135deg, #00D6C9, #008F87) !important;
    color: #000000 !important;
    border: 1px solid #D4AF37 !important;
    border-radius: 12px !important;
    padding: 10px 22px !important;
    font-weight: 800 !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 0 10px rgba(0, 214, 201, 0.2);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #D4AF37, #B8962E) !important;
    color: #000000 !important;
    transform: translateY(-3px);
    box-shadow: 0 0 18px rgba(212, 175, 55, 0.45);
}

    /* TEAL & GOLD TEXT AREA */
[data-testid="stTextArea"] textarea {
    background: rgba(20, 42, 46, 0.9) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(0, 214, 201, 0.6) !important;
    border-radius: 12px !important;
    padding: 14px !important;
    caret-color: #00D6C9 !important;
}

[data-testid="stTextArea"] textarea:focus {
    border: 1px solid #D4AF37 !important;
    box-shadow: 0 0 12px rgba(212, 175, 55, 0.3) !important;
}

[data-testid="stTextArea"] label {
    color: #D4AF37 !important;
    font-weight: 700 !important;
}

    /* TEAL & GOLD METRIC CARDS */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        rgba(0, 214, 201, 0.12),
        rgba(212, 175, 55, 0.10)
    ) !important;

    padding: 22px;
    border-radius: 18px;
    border: 1px solid rgba(212, 175, 55, 0.65);

    box-shadow:
        0 8px 25px rgba(0, 0, 0, 0.25),
        0 0 14px rgba(0, 214, 201, 0.16),
        0 0 12px rgba(212, 175, 55, 0.12);

    backdrop-filter: blur(14px);
    transition: all 0.3s ease;
}

[data-testid="stMetricLabel"] {
    color: #D4AF37 !important;
    font-weight: 700;
}

[data-testid="stMetricValue"] {
    color: #00D6C9 !important;
    font-weight: 800;
}

    /* Dividers */
    hr {
        border-color: rgba(139, 94, 60, 0.18);
    }
    
    [data-testid="stSidebar"] {
        background: #000000 !important;
    }
    
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    .system-status {
    color: #00ff66;
    font-size: 15px;
    font-weight: bold;
    text-align: center;
    padding: 10px;
    border: 1px solid #00ff66;
    border-radius: 10px;
    background: rgba(0, 255, 102, 0.08);
    text-shadow: 0 0 5px #00ff66,
                0 0 10px #00ff66,
                0 0 20px #00ff66;
    box-shadow: 0 0 8px #00ff66;
    animation: greenGlow 1.5s infinite alternate;
}

/* NEON GREEN SIDEBAR NAVIGATION */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #ffffff !important;
    transition: all 0.3s ease;
}

/* Selected navigation button */
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(0, 255, 102, 0.12) !important;
    border: 1px solid #00ff66 !important;
    border-radius: 10px;
    box-shadow:
        0 0 5px #00ff66,
        0 0 12px rgba(0, 255, 102, 0.7);
    color: #00ff66 !important;
    text-shadow: 0 0 8px #00ff66;
}

/* Hover effect */
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(0, 255, 102, 0.08) !important;
    color: #00ff66 !important;
}

@keyframes greenGlow {
    from {
        box-shadow: 0 0 5px #00ff66;
    }
    to {
        box-shadow: 0 0 20px #00ff66,
                    0 0 35px rgba(0, 255, 102, 0.7);
    }
}

/* NEON GREEN PULSE ANIMATION */
@keyframes navPulse {
    0% {
        box-shadow: 0 0 5px #00ff66,
                    0 0 10px rgba(0, 255, 102, 0.3);
    }

    50% {
        box-shadow: 0 0 12px #00ff66,
                    0 0 25px rgba(0, 255, 102, 0.7);
    }

    100% {
        box-shadow: 0 0 5px #00ff66,
                    0 0 10px rgba(0, 255, 102, 0.3);
    }
}

/* Apply animation to selected navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    animation: navPulse 2s infinite ease-in-out;
}

/* FUTURISTIC SIDEBAR SCANNING LIGHT */
[data-testid="stSidebar"] {
    position: relative;
    overflow: hidden;
}

[data-testid="stSidebar"]::before {
    content: "";
    position: absolute;
    top: -100%;
    left: 0;
    width: 100%;
    height: 60%;
    background: linear-gradient(
        180deg,
        transparent,
        rgba(0, 255, 102, 0.08),
        rgba(0, 255, 102, 0.18),
        transparent
    );
    pointer-events: none;
    z-index: 0;
    animation: sidebarScan 6s linear infinite;
}

@keyframes sidebarScan {
    0% {
        top: -60%;
    }
    100% {
        top: 110%;
    }
}

/* KEEP SIDEBAR CONTENT ABOVE SCANNING LIGHT */
[data-testid="stSidebar"] > div {
    position: relative;
    z-index: 1;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    position: relative;
    z-index: 2;
}

/* NEON GREEN SIDEBAR EDGE GLOW */
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(0, 255, 102, 0.5);

    box-shadow:
        3px 0 8px rgba(0, 255, 102, 0.15),
        5px 0 18px rgba(0, 255, 102, 0.12);
}

/* History Section Ambient Background */
[data-testid="stDataFrame"] {
    background:
        radial-gradient(
            circle at 15% 20%,
            rgba(0, 191, 255, 0.18),
            transparent 40%
        ),
        radial-gradient(
            circle at 85% 80%,
            rgba(0, 255, 102, 0.10),
            transparent 40%
        ),
        #000000 !important;

    border: 1px solid rgba(0, 191, 255, 0.7) !important;
    border-radius: 14px !important;

    box-shadow:
        0 0 12px rgba(0, 191, 255, 0.25),
        0 0 25px rgba(0, 191, 255, 0.12);
}

    /* History Table Text */
    [data-testid="stDataFrame"] div {
        color: #FFFFFF;
    }
    
    /* History Table Heading */
[data-testid="stDataFrame"] th {
    background-color: #06121C !important;
    color: #00BFFF !important;
    font-weight: 800 !important;
    border-bottom: 1px solid #00BFFF !important;
}

    /* History Table Row Borders */
    [data-testid="stDataFrame"] tr {
        border-bottom: 1px solid rgba(0, 191, 255, 0.20) !important;
    }
    
    /* History Table Hover Effect */
[data-testid="stDataFrame"] tr:hover {
    background-color: rgba(0, 191, 255, 0.12) !important;
    transition: background-color 0.3s ease;
}   

    /* History Container Ambient Glow */
.st-key-history_container {
    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(0, 191, 255, 0.16),
            transparent 45%
        ),
        radial-gradient(
            circle at 90% 90%,
            rgba(0, 255, 102, 0.08),
            transparent 45%
        ),
        #000000 !important;

    border: 1px solid rgba(0, 191, 255, 0.65) !important;
    border-radius: 18px !important;

    box-shadow:
        0 0 15px rgba(0, 191, 255, 0.25),
        0 0 30px rgba(0, 191, 255, 0.12) !important;

    padding: 20px !important;
}   

    /* Download History Button */
.st-key-download_history button {
    background: linear-gradient(
        135deg,
        #00D6C9,
        #D4AF37
    ) !important;

    color: #000000 !important;
    font-weight: 900 !important;
    border: 1px solid #D4AF37 !important;
    border-radius: 12px !important;

    box-shadow:
        0 0 12px rgba(0, 214, 201, 0.35),
        0 0 20px rgba(212, 175, 55, 0.2);

    transition: all 0.3s ease;
}

.st-key-download_history button:hover {
    transform: translateY(-3px);
    box-shadow:
        0 0 18px rgba(0, 214, 201, 0.65),
        0 0 28px rgba(212, 175, 55, 0.4);
}
    
    /* Clear History Button */
.st-key-clear_history button {
    background: linear-gradient(
        135deg,
        #8B0000,
        #FF3030
    ) !important;

    color: #FFFFFF !important;
    font-weight: 900 !important;
    border: 1px solid #FF3030 !important;
    border-radius: 12px !important;

    box-shadow:
        0 0 12px rgba(255, 48, 48, 0.35),
        0 0 20px rgba(139, 0, 0, 0.25);

    transition: all 0.3s ease;
}

.st-key-clear_history button:hover {
    transform: translateY(-3px);
    box-shadow:
        0 0 18px rgba(255, 48, 48, 0.7),
        0 0 28px rgba(139, 0, 0, 0.5);
}
    
    /* Empty History Ambient Design */
.st-key-empty_history {
    background:
        radial-gradient(
            circle at 15% 20%,
            rgba(0, 191, 255, 0.18),
            transparent 45%
        ),
        radial-gradient(
            circle at 85% 80%,
            rgba(0, 255, 102, 0.10),
            transparent 45%
        ),
        #000000 !important;

    border: 1px solid rgba(0, 191, 255, 0.7) !important;
    border-radius: 16px !important;

    box-shadow:
        0 0 15px rgba(0, 191, 255, 0.25),
        0 0 25px rgba(0, 191, 255, 0.12) !important;

    padding: 15px !important;
}
    
    /* Empty History Message */
.st-key-empty_history [data-testid="stAlert"] {
    background: rgba(0, 191, 255, 0.08) !important;
    border: 1px solid rgba(0, 191, 255, 0.4) !important;
    border-radius: 12px !important;
}

.st-key-empty_history [data-testid="stAlert"] p {
    color: #FF3030 !important;
    font-weight: 600 !important;
    text-shadow: 0 0 5px rgba(255, 48, 48, 0.25);
}
    
    /* Premium AI Machine Learning Panel */
.st-key-ml_model_expander {
    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(0, 191, 255, 0.16),
            transparent 45%
        ),
        radial-gradient(
            circle at 90% 90%,
            rgba(138, 43, 226, 0.13),
            transparent 45%
        ),
        #05080D !important;

    border: 1px solid rgba(0, 191, 255, 0.65) !important;
    border-radius: 18px !important;

    box-shadow:
        0 0 15px rgba(0, 191, 255, 0.25),
        0 0 30px rgba(138, 43, 226, 0.12);

    padding: 8px !important;
}

    /* AI Panel Hover Animation */
.st-key-ml_model_expander:hover {
    border-color: #00FFFF !important;

    box-shadow:
        0 0 18px rgba(0, 255, 255, 0.45),
        0 0 35px rgba(138, 43, 226, 0.25);

    transition: all 0.4s ease;
}

    /* Premium AI Technologies Panel */
.st-key-technologies_expander {
    background:
        radial-gradient(
            circle at 15% 15%,
            rgba(0, 255, 255, 0.14),
            transparent 45%
        ),
        radial-gradient(
            circle at 85% 85%,
            rgba(138, 43, 226, 0.16),
            transparent 45%
        ),
        #05080D !important;

    border: 1px solid rgba(138, 43, 226, 0.7) !important;
    border-radius: 18px !important;

    box-shadow:
        0 0 15px rgba(138, 43, 226, 0.25),
        0 0 30px rgba(0, 255, 255, 0.12);

    padding: 8px !important;

    transition: all 0.4s ease;
}

.st-key-technologies_expander:hover {
    border-color: #00FFFF !important;

    box-shadow:
        0 0 18px rgba(0, 255, 255, 0.45),
        0 0 35px rgba(138, 43, 226, 0.25);
}
    
    /* Premium AI System Workflow Panel */
.st-key-system_workflow_expander {
    background:
        radial-gradient(
            circle at 10% 15%,
            rgba(0, 255, 255, 0.16),
            transparent 45%
        ),
        radial-gradient(
            circle at 90% 85%,
            rgba(255, 48, 48, 0.12),
            transparent 45%
        ),
        #05080D !important;

    border: 1px solid rgba(0, 255, 255, 0.65) !important;
    border-radius: 18px !important;

    box-shadow:
        0 0 15px rgba(0, 255, 255, 0.25),
        0 0 30px rgba(255, 48, 48, 0.12);

    padding: 8px !important;

    transition: all 0.4s ease;
}

.st-key-system_workflow_expander:hover {
    border-color: #FF3030 !important;

    box-shadow:
        0 0 18px rgba(255, 48, 48, 0.4),
        0 0 35px rgba(0, 255, 255, 0.25);
}

    /* Premium Technical Information Expander Headings */
.st-key-ml_model_expander summary,
.st-key-technologies_expander summary,
.st-key-system_workflow_expander summary {
    color: #FFFFFF !important;
    font-weight: 900 !important;
    letter-spacing: 1px;
    text-shadow:
        0 0 5px rgba(0, 255, 255, 0.6),
        0 0 12px rgba(138, 43, 226, 0.4);
}   

    /* Premium Technical Information Content */

/* Subheadings */
.st-key-ml_model_expander h3,
.st-key-technologies_expander h3,
.st-key-system_workflow_expander h3 {
    color: #00FFFF !important;
    font-weight: 800 !important;
    text-shadow: 0 0 8px rgba(0, 255, 255, 0.35);
}

/* Body Text */
.st-key-ml_model_expander p,
.st-key-technologies_expander p,
.st-key-system_workflow_expander p {
    color: #E0E6ED !important;
    font-size: 15px !important;
    line-height: 1.8 !important;
}

/* Technology List */
.st-key-technologies_expander li {
    color: #FFFFFF !important;
    padding: 4px 0;
}   

    /* HAM - Green Security Card */
.st-key-ham_category {
    background: linear-gradient(
        135deg,
        rgba(0, 255, 102, 0.12),
        rgba(0, 0, 0, 0.95)
    ) !important;
    border: 1px solid #00FF66 !important;
    border-radius: 16px !important;
    box-shadow: 0 0 18px rgba(0, 255, 102, 0.35) !important;
}

/* SPAM - Red Warning Card */
.st-key-spam_category {
    background: linear-gradient(
        135deg,
        rgba(255, 48, 48, 0.12),
        rgba(0, 0, 0, 0.95)
    ) !important;
    border: 1px solid #FF3030 !important;
    border-radius: 16px !important;
    box-shadow: 0 0 18px rgba(255, 48, 48, 0.35) !important;
}

    /* TOTAL MESSAGES CARD */
.st-key-total_messages_card {
    background:
        radial-gradient(
            circle at top left,
            rgba(0, 191, 255, 0.20),
            transparent 65%
        ),
        #05080D !important;

    border: 1px solid #00BFFF !important;
    border-radius: 18px !important;

    box-shadow:
        0 0 15px rgba(0, 191, 255, 0.35),
        0 0 30px rgba(0, 191, 255, 0.15) !important;

    padding: 15px !important;
    transition: all 0.4s ease;
}

.st-key-total_messages_card:hover {
    transform: translateY(-5px);

    box-shadow:
        0 0 20px rgba(0, 191, 255, 0.65),
        0 0 35px rgba(0, 191, 255, 0.3) !important;
}

    /* SPAM DETECTED CARD */
.st-key-spam_detected_card {
    background:
        radial-gradient(
            circle at top left,
            rgba(255, 48, 48, 0.20),
            transparent 65%
        ),
        #05080D !important;

    border: 1px solid #FF3030 !important;
    border-radius: 18px !important;

    box-shadow:
        0 0 15px rgba(255, 48, 48, 0.35),
        0 0 30px rgba(255, 48, 48, 0.15) !important;

    padding: 15px !important;
    transition: all 0.4s ease;
}

.st-key-spam_detected_card:hover {
    transform: translateY(-5px);

    box-shadow:
        0 0 20px rgba(255, 48, 48, 0.65),
        0 0 35px rgba(255, 48, 48, 0.3) !important;
}
    /* SAFE MESSAGES CARD */
.st-key-safe_messages_card {
    background:
        radial-gradient(
            circle at top left,
            rgba(0, 255, 102, 0.20),
            transparent 65%
        ),
        #05080D !important;

    border: 1px solid #00FF66 !important;
    border-radius: 18px !important;

    box-shadow:
        0 0 15px rgba(0, 255, 102, 0.35),
        0 0 30px rgba(0, 255, 102, 0.15) !important;

    padding: 15px !important;
    transition: all 0.4s ease;
}

.st-key-safe_messages_card:hover {
    transform: translateY(-5px);

    box-shadow:
        0 0 20px rgba(0, 255, 102, 0.65),
        0 0 35px rgba(0, 255, 102, 0.3) !important;
}
    /* DASHBOARD METRIC NUMBER STYLING */

/* Total Messages - Blue */
.st-key-total_messages_card [data-testid="stMetricValue"] {
    color: #00BFFF !important;
    font-size: 38px !important;
    font-weight: 900 !important;
    text-shadow: 0 0 12px rgba(0, 191, 255, 0.7);
}

/* Spam Detected - Red */
.st-key-spam_detected_card [data-testid="stMetricValue"] {
    color: #FF3030 !important;
    font-size: 38px !important;
    font-weight: 900 !important;
    text-shadow: 0 0 12px rgba(255, 48, 48, 0.7);
}

/* Safe Messages - Green */
.st-key-safe_messages_card [data-testid="stMetricValue"] {
    color: #00FF66 !important;
    font-size: 38px !important;
    font-weight: 900 !important;
    text-shadow: 0 0 12px rgba(0, 255, 102, 0.7);
}   
    
    /* DASHBOARD METRIC LABELS */

.st-key-total_messages_card [data-testid="stMetricLabel"] {
    color: #00BFFF !important;
    font-size: 16px !important;
    font-weight: 900 !important;
    letter-spacing: 1px;
}

.st-key-spam_detected_card [data-testid="stMetricLabel"] {
    color: #FF5555 !important;
    font-size: 16px !important;
    font-weight: 900 !important;
    letter-spacing: 1px;
}

.st-key-safe_messages_card [data-testid="stMetricLabel"] {
    color: #00FF66 !important;
    font-size: 16px !important;
    font-weight: 900 !important;
    letter-spacing: 1px;
}
    /* PREMIUM METRIC CARD ANIMATION */

.st-key-total_messages_card,
.st-key-spam_detected_card,
.st-key-safe_messages_card {
    backdrop-filter: blur(12px);
    min-height: 145px;
    transition: transform 0.4s ease, box-shadow 0.4s ease;
}
    /* PREMIUM AI DASHBOARD WELCOME PANEL */

.st-key-dashboard_welcome {
    background:
        radial-gradient(
            circle at 5% 10%,
            rgba(0, 191, 255, 0.22),
            transparent 45%
        ),
        radial-gradient(
            circle at 95% 90%,
            rgba(138, 43, 226, 0.18),
            transparent 45%
        ),
        linear-gradient(
            135deg,
            #05080D,
            #101820,
            #06121C
        ) !important;

    border: 1px solid rgba(0, 191, 255, 0.75) !important;
    border-radius: 22px !important;

    box-shadow:
        0 0 18px rgba(0, 191, 255, 0.25),
        0 0 35px rgba(138, 43, 226, 0.15) !important;

    padding: 25px !important;

    transition: all 0.4s ease;
}

.st-key-dashboard_welcome:hover {
    border-color: #00FFFF !important;

    box-shadow:
        0 0 22px rgba(0, 255, 255, 0.45),
        0 0 40px rgba(138, 43, 226, 0.25) !important;

    transform: translateY(-3px);
}

    /* FUTURISTIC WELCOME HEADING */

.st-key-dashboard_welcome .red-gold-heading {
    color: #FFFFFF !important;
    font-size: 30px !important;
    font-weight: 900 !important;
    letter-spacing: 1px;

    text-shadow:
        0 0 8px rgba(0, 255, 255, 0.8),
        0 0 18px rgba(0, 191, 255, 0.5),
        0 0 28px rgba(138, 43, 226, 0.3);
}
    /* WELCOME DESCRIPTION */

.st-key-dashboard_welcome p {
    color: #D0DCE5 !important;
    font-size: 16px !important;
    line-height: 1.9 !important;
    letter-spacing: 0.4px;
    text-shadow: 0 0 5px rgba(0, 191, 255, 0.15);
}
    /* AI SECURITY STATUS */

.st-key-dashboard_welcome [data-testid="stAlert"] {
    background: rgba(0, 255, 102, 0.08) !important;
    border: 1px solid #00FF66 !important;
    border-radius: 12px !important;
    box-shadow: 0 0 15px rgba(0, 255, 102, 0.2);
}

.st-key-dashboard_welcome [data-testid="stAlert"] p {
    color: #00FF66 !important;
    font-weight: 900 !important;
    text-shadow: 0 0 8px rgba(0, 255, 102, 0.6);
}
    /* PREMIUM AI SYSTEM STATUS CONTAINER */

.st-key-ai_system_status {
    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(0, 191, 255, 0.18),
            transparent 45%
        ),
        radial-gradient(
            circle at 90% 90%,
            rgba(138, 43, 226, 0.15),
            transparent 45%
        ),
        #05080D !important;

    border: 1px solid rgba(0, 191, 255, 0.7) !important;
    border-radius: 20px !important;

    padding: 20px !important;

    box-shadow:
        0 0 18px rgba(0, 191, 255, 0.25),
        0 0 30px rgba(138, 43, 226, 0.15) !important;

    transition: all 0.4s ease;
}

.st-key-ai_system_status:hover {
    border-color: #00FFFF !important;

    box-shadow:
        0 0 22px rgba(0, 255, 255, 0.45),
        0 0 40px rgba(138, 43, 226, 0.25) !important;

    transform: translateY(-3px);
}
    /* AI SYSTEM STATUS HEADING */

.st-key-ai_system_status h3 {
    color: #00FFFF !important;
    font-size: 23px !important;
    font-weight: 900 !important;
    letter-spacing: 1.5px;

    text-shadow:
        0 0 8px rgba(0, 255, 255, 0.7),
        0 0 18px rgba(0, 191, 255, 0.4);
}
    /* AI SYSTEM STATUS INDICATORS */

/* GENERAL CARD DESIGN */
.st-key-ai_engine_status [data-testid="stAlert"],
.st-key-ml_status [data-testid="stAlert"],
.st-key-spam_status [data-testid="stAlert"] {
    border-radius: 12px !important;
    padding: 12px !important;
    min-height: 65px;
    transition: all 0.3s ease;
}

/* AI ENGINE - BLUE */
.st-key-ai_engine_status [data-testid="stAlert"] {
    background: rgba(0, 191, 255, 0.12) !important;
    border: 1px solid #00BFFF !important;
    box-shadow: 0 0 12px rgba(0, 191, 255, 0.3);
}

.st-key-ai_engine_status [data-testid="stAlert"] p {
    color: #00BFFF !important;
    font-weight: 900 !important;
}

/* MACHINE LEARNING - BLACK */
.st-key-ml_status [data-testid="stAlert"] {
    background: #E6E6E6 !important;
    border: 1px solid #000000 !important;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.3);
}

.st-key-ml_status [data-testid="stAlert"] p {
    color: #000000 !important;
    font-weight: 900 !important;
}

/* SPAM DETECTION - RED */
.st-key-spam_status [data-testid="stAlert"] {
    background: rgba(255, 48, 48, 0.12) !important;
    border: 1px solid #FF3030 !important;
    box-shadow: 0 0 12px rgba(255, 48, 48, 0.3);
}

.st-key-spam_status [data-testid="stAlert"] p {
    color: #FF3030 !important;
    font-weight: 900 !important;
}

/* HOVER EFFECT */
.st-key-ai_engine_status [data-testid="stAlert"]:hover,
.st-key-ml_status [data-testid="stAlert"]:hover,
.st-key-spam_status [data-testid="stAlert"]:hover {
    transform: translateY(-4px);
    filter: brightness(1.2);
}
    /* LIVE ACTIVITY MONITOR CARDS */

/* GENERAL CARD DESIGN */
.st-key-total_sms_activity,
.st-key-spam_activity,
.st-key-safe_activity,
.st-key-current_system_activity {
    border-radius: 15px;
    padding: 12px;
    min-height: 145px;
    background: rgba(10, 20, 30, 0.85);
    transition: all 0.4s ease;
}

/* TOTAL SMS - BLUE */
.st-key-total_sms_activity {
    border: 1px solid #00BFFF;
    box-shadow: 0 0 12px rgba(0, 191, 255, 0.3);
}

/* SPAM - RED */
.st-key-spam_activity {
    border: 1px solid #FF3030;
    box-shadow: 0 0 12px rgba(255, 48, 48, 0.3);
}

/* SAFE - GREEN */
.st-key-safe_activity {
    border: 1px solid #00FF66;
    box-shadow: 0 0 12px rgba(0, 255, 102, 0.3);
}

/* SYSTEM STATUS - GOLD */
.st-key-current_system_activity {
    border: 1px solid #D4AF37;
    box-shadow: 0 0 12px rgba(212, 175, 55, 0.3);
}

/* HOVER ANIMATION */
.st-key-total_sms_activity:hover,
.st-key-spam_activity:hover,
.st-key-safe_activity:hover,
.st-key-current_system_activity:hover {
    transform: translateY(-5px);
    filter: brightness(1.2);
}
    /* LIVE ACTIVITY MONITOR TEXT */

/* TOTAL SMS - BLUE */
.st-key-total_sms_activity [data-testid="stMetricValue"] {
    color: #00BFFF !important;
    text-shadow: 0 0 12px #00BFFF;
}

.st-key-total_sms_activity [data-testid="stMetricLabel"] {
    color: #00BFFF !important;
}

/* SPAM - RED */
.st-key-spam_activity [data-testid="stMetricValue"] {
    color: #FF3030 !important;
    text-shadow: 0 0 12px #FF3030;
}

.st-key-spam_activity [data-testid="stMetricLabel"] {
    color: #FF3030 !important;
}

/* SAFE - GREEN */
.st-key-safe_activity [data-testid="stMetricValue"] {
    color: #00FF66 !important;
    text-shadow: 0 0 12px #00FF66;
}

.st-key-safe_activity [data-testid="stMetricLabel"] {
    color: #00FF66 !important;
}

/* SYSTEM STATUS - GOLD */
.st-key-current_system_activity [data-testid="stMetricValue"] {
    color: #D4AF37 !important;
    text-shadow: 0 0 12px #D4AF37;
}

.st-key-current_system_activity [data-testid="stMetricLabel"] {
    color: #D4AF37 !important;
}
    /* LIVE ACTIVITY MONITOR HEADING */

.live-activity-heading {
    color: #00BFFF !important;
    font-size: 27px !important;
    font-weight: 900 !important;
    letter-spacing: 2px;
    text-shadow:
        0 0 5px #00BFFF,
        0 0 12px rgba(0, 191, 255, 0.8),
        0 0 25px rgba(0, 191, 255, 0.5);
    padding-bottom: 10px;
    border-bottom: 2px solid #00BFFF;
    margin-bottom: 20px;
}
    /* LIVE SECURITY ACTIVITY LOG HEADING */

.security-log-heading {
    color: #F8FAFC !important;
    font-size: 27px !important;
    font-weight: 900 !important;
    letter-spacing: 2px;

    text-shadow:
        0 0 5px #00BFFF,
        0 0 12px rgba(0, 191, 255, 0.8),
        0 0 25px rgba(0, 191, 255, 0.5);

    padding-bottom: 10px;
    border-bottom: 2px solid #D4AF37;
    margin-bottom: 20px;
}
    /* LIVE SECURITY ACTIVITY LOG CONTAINER */

.st-key-security_activity_log {
    background: linear-gradient(
        135deg,
        rgba(8, 8, 23, 0.98),
        rgba(20, 42, 46, 0.95)
    ) !important;

    border: 1px solid #00BFFF !important;
    border-radius: 18px !important;
    padding: 20px !important;

    box-shadow:
        0 0 12px rgba(0, 191, 255, 0.25),
        0 0 20px rgba(212, 175, 55, 0.15);

    transition: all 0.3s ease;
}

/* CONTAINER HOVER EFFECT */

.st-key-security_activity_log:hover {
    border-color: #D4AF37 !important;

    box-shadow:
        0 0 18px rgba(0, 191, 255, 0.4),
        0 0 25px rgba(212, 175, 55, 0.3);

    transform: translateY(-3px);
}
    /* SECURITY ACTIVITY LOG TABLE */

.st-key-security_activity_log [data-testid="stDataFrame"] {
    border: 1px solid #00BFFF !important;
    border-radius: 12px !important;
    overflow: hidden;
    box-shadow: 0 0 12px rgba(0, 191, 255, 0.2);
}

/* TABLE BACKGROUND */

.st-key-security_activity_log [data-testid="stDataFrame"] iframe {
    background: #101820 !important;
}

/* TABLE HOVER EFFECT */

.st-key-security_activity_log [data-testid="stDataFrame"]:hover {
    box-shadow:
        0 0 15px rgba(0, 191, 255, 0.4),
        0 0 18px rgba(212, 175, 55, 0.2);
}
    /* RECENT SECURITY EVENTS HEADING */

.st-key-security_activity_log h3 {
    color: #D4AF37 !important;
    font-size: 23px !important;
    font-weight: 900 !important;

    text-shadow:
        0 0 5px #D4AF37,
        0 0 12px rgba(212, 175, 55, 0.6);

    letter-spacing: 1px;
}
    /* RECENT ACTIVITY SUMMARY */

.st-key-security_activity_log [data-testid="stMarkdownContainer"]:has(h3) {
    color: #F8FAFC;
}

.st-key-security_activity_log h3 {
    color: #D4AF37 !important;
    font-size: 21px !important;
    font-weight: 900 !important;
    text-shadow: 0 0 10px rgba(212, 175, 55, 0.6);
    letter-spacing: 1px;
}
    /* CLEAR SECURITY ACTIVITY BUTTON */

.st-key-clear_security_activity button {
    background: #101820 !important;
    color: #D4AF37 !important;
    border: 1px solid #FF3030 !important;
    border-radius: 12px !important;
    font-weight: 900 !important;
    box-shadow: 0 0 12px rgba(255, 48, 48, 0.25);
    transition: all 0.3s ease;
}

.st-key-clear_security_activity button:hover {
    background: #2B0808 !important;
    color: #FFFFFF !important;
    border-color: #FF3030 !important;
    box-shadow: 0 0 18px rgba(255, 48, 48, 0.6);
    transform: translateY(-3px);
}
    /* SECURITY THREAT LEVEL CARD */

.st-key-security_threat_level {
    background: linear-gradient(
        135deg,
        rgba(16, 24, 32, 0.98),
        rgba(20, 42, 46, 0.95)
    ) !important;

    border: 1px solid #00BFFF !important;
    border-radius: 18px !important;

    padding: 20px !important;

    box-shadow:
        0 0 12px rgba(0, 191, 255, 0.25),
        0 0 25px rgba(212, 175, 55, 0.12);

    transition: all 0.3s ease;
}

/* HOVER EFFECT */

.st-key-security_threat_level:hover {
    border-color: #D4AF37 !important;

    box-shadow:
        0 0 18px rgba(0, 191, 255, 0.5),
        0 0 30px rgba(212, 175, 55, 0.3);

    transform: translateY(-4px);
}
    /* THREAT LEVEL HEADING */

.st-key-security_threat_level h3 {
    color: #00BFFF !important;
    font-size: 24px !important;
    font-weight: 900 !important;
    letter-spacing: 1px;

    text-shadow:
        0 0 5px #00BFFF,
        0 0 12px rgba(0, 191, 255, 0.6);
}

/* THREAT ASSESSMENT SUBHEADING */

.st-key-security_threat_level h2 {
    color: #F8FAFC !important;
    font-weight: 800 !important;
    
    .st-key-security_threat_level [data-testid="stMetricValue"] {
    color: #00FF66 !important;
    font-size: 38px !important;
    font-weight: 900 !important;
    text-shadow: 0 0 12px #00FF66 !important;
}
    
}
    /* THREAT LEVEL METRIC */

.st-key-security_threat_level [data-testid="stMetric"] {
    background: rgba(0, 0, 0, 0.45) !important;
    border: 1px solid #D4AF37 !important;
    border-radius: 14px !important;
    padding: 18px !important;

    box-shadow: 0 0 12px rgba(212, 175, 55, 0.2);

    transition: all 0.3s ease;
}

.st-key-security_threat_level [data-testid="stMetricLabel"] {
    color: #D4AF37 !important;
    font-weight: 900 !important;
    letter-spacing: 1px;
}

.st-key-security_threat_level [data-testid="stMetricValue"] {
    color: #00FF66 !important;
    font-size: 38px !important;
    font-weight: 900 !important;
    text-shadow: 0 0 12px rgba(0, 255, 102, 0.6);
}
    /* THREAT LEVEL PROGRESS BAR */

.st-key-security_threat_level [data-testid="stProgressBar"] {
    background: rgba(255, 255, 255, 0.1) !important;
    border: 1px solid #00BFFF;
    border-radius: 20px !important;
    padding: 3px;
}

.st-key-security_threat_level [data-testid="stProgressBar"] > div > div {
    background: linear-gradient(
        90deg,
        #00BFFF,
        #00FF66
    ) !important;

    box-shadow: 0 0 12px #00BFFF;
    border-radius: 20px !important;
}
    /* MESSAGE SCREENING PANEL */

.st-key-message_screening_panel {
    background: linear-gradient(
        135deg,
        rgba(0, 0, 0, 0.95),
        rgba(20, 42, 46, 0.98)
    ) !important;

    border: 1px solid #00BFFF !important;
    border-radius: 20px !important;

    padding: 25px !important;

    box-shadow:
        0 0 15px rgba(0, 191, 255, 0.25),
        0 0 25px rgba(212, 175, 55, 0.12);

    transition: all 0.3s ease;
}

/* PANEL HOVER EFFECT */

.st-key-message_screening_panel:hover {
    border-color: #D4AF37 !important;

    box-shadow:
        0 0 20px rgba(0, 191, 255, 0.45),
        0 0 30px rgba(212, 175, 55, 0.25);

    transform: translateY(-3px);
}
    /* MESSAGE SCREENING HEADING */

.st-key-message_screening_panel h3 {
    color: #00BFFF !important;
    font-size: 27px !important;
    font-weight: 900 !important;
    letter-spacing: 1px;

    text-shadow:
        0 0 5px #00BFFF,
        0 0 15px rgba(0, 191, 255, 0.6);
}

/* MESSAGE SCREENING DESCRIPTION */

.st-key-message_screening_panel p {
    color: #B8C2CC !important;
    font-size: 15px !important;
    line-height: 1.8;
}
    /* MESSAGE TEXT AREA */

.st-key-message_screening_panel textarea {
    background: #080F14 !important;
    color: #F8FAFC !important;

    border: 1px solid #00BFFF !important;
    border-radius: 14px !important;

    padding: 15px !important;
    font-size: 15px !important;

    box-shadow: 0 0 10px rgba(0, 191, 255, 0.15);

    transition: all 0.3s ease;
}

/* TEXT AREA FOCUS EFFECT */

.st-key-message_screening_panel textarea:focus {
    border: 1px solid #D4AF37 !important;

    box-shadow:
        0 0 12px rgba(0, 191, 255, 0.5),
        0 0 18px rgba(212, 175, 55, 0.2) !important;
}

/* INPUT LABEL */

.st-key-message_screening_panel label {
    color: #D4AF37 !important;
    font-weight: 800 !important;
}
    /* MESSAGE ANALYSIS BUTTON */

.st-key-message_screening_panel button {
    background: linear-gradient(
        90deg,
        #006B68,
        #00D6C9
    ) !important;

    color: #000000 !important;

    border: 1px solid #00FF66 !important;
    border-radius: 12px !important;

    font-size: 15px !important;
    font-weight: 900 !important;
    letter-spacing: 1px;

    box-shadow: 0 0 12px rgba(0, 255, 102, 0.25);

    transition: all 0.3s ease;
}

.st-key-message_screening_panel button:hover {
    background: linear-gradient(
        90deg,
        #00D6C9,
        #00FF66
    ) !important;

    box-shadow:
        0 0 15px rgba(0, 255, 102, 0.6),
        0 0 25px rgba(0, 214, 201, 0.4);

    transform: translateY(-3px);
}
    /* CHARACTER COUNTER */

.st-key-message_screening_panel [data-testid="stCaptionContainer"] p {
    color: #00D6C9 !important;
    font-size: 13px !important;
    font-weight: 800 !important;
    letter-spacing: 1px;
    text-shadow: 0 0 8px rgba(0, 214, 201, 0.4);
}
    /* SCREENING RESULTS HEADING */

.screening-results-heading {
    color: #F8FAFC !important;
    font-size: 29px !important;
    font-weight: 900 !important;
    letter-spacing: 2px;

    text-shadow:
        0 0 6px #00BFFF,
        0 0 15px rgba(0, 191, 255, 0.6);

    border-bottom: 2px solid #D4AF37;
    padding-bottom: 12px;
    margin-bottom: 20px;
}
    /* CLASSIFICATION RESULT CARD */

.st-key-classification_result_card {
    background: linear-gradient(
        135deg,
        rgba(0, 0, 0, 0.95),
        rgba(20, 42, 46, 0.95)
    ) !important;

    border: 1px solid #00FF66 !important;
    border-radius: 18px !important;

    padding: 20px !important;

    box-shadow:
        0 0 12px rgba(0, 255, 102, 0.2),
        0 0 20px rgba(0, 191, 255, 0.1);

    transition: all 0.3s ease;
}

.st-key-classification_result_card:hover {
    border-color: #D4AF37 !important;

    box-shadow:
        0 0 18px rgba(0, 255, 102, 0.4),
        0 0 25px rgba(212, 175, 55, 0.25);

    transform: translateY(-4px);
}

/* CLASSIFICATION CARD HEADING */

.st-key-classification_result_card h3 {
    color: #00BFFF !important;
    font-weight: 900 !important;
    text-shadow: 0 0 10px rgba(0, 191, 255, 0.5);
}
    /* PREDICTION CONFIDENCE CARD */

.st-key-prediction_confidence_card {
    background: linear-gradient(
        135deg,
        rgba(0, 0, 0, 0.95),
        rgba(16, 24, 32, 0.98)
    ) !important;

    border: 1px solid #D4AF37 !important;
    border-radius: 18px !important;

    padding: 20px !important;

    box-shadow:
        0 0 12px rgba(212, 175, 55, 0.2),
        0 0 20px rgba(0, 191, 255, 0.1);

    transition: all 0.3s ease;
}

.st-key-prediction_confidence_card:hover {
    border-color: #00BFFF !important;

    box-shadow:
        0 0 18px rgba(0, 191, 255, 0.4),
        0 0 25px rgba(212, 175, 55, 0.25);

    transform: translateY(-4px);
}

/* CONFIDENCE CARD HEADING */

.st-key-prediction_confidence_card h3 {
    color: #D4AF37 !important;
    font-weight: 900 !important;
    text-shadow: 0 0 10px rgba(212, 175, 55, 0.5);
}

/* CONFIDENCE METRIC */

.st-key-prediction_confidence_card [data-testid="stMetricValue"] {
    color: #00BFFF !important;
    font-size: 36px !important;
    font-weight: 900 !important;
    text-shadow: 0 0 12px rgba(0, 191, 255, 0.6);
}
    /* CONFIDENCE PROGRESS BAR */

.st-key-prediction_confidence_card [data-testid="stProgressBar"] {
    background: rgba(255, 255, 255, 0.1) !important;
    border: 1px solid #00BFFF !important;
    border-radius: 20px !important;
    padding: 3px !important;
}

.st-key-prediction_confidence_card [data-testid="stProgressBar"] > div > div {
    background: linear-gradient(
        90deg,
        #00BFFF,
        #00FF66
    ) !important;

    box-shadow: 0 0 12px #00BFFF;
    border-radius: 20px !important;
}
    /* ANALYZED MESSAGE PREVIEW */

.st-key-analyzed_message_preview {
    background: linear-gradient(
        135deg,
        rgba(0, 0, 0, 0.95),
        rgba(20, 42, 46, 0.95)
    ) !important;

    border: 1px solid #00BFFF !important;
    border-radius: 18px !important;

    padding: 22px !important;

    box-shadow:
        0 0 12px rgba(0, 191, 255, 0.2),
        0 0 20px rgba(212, 175, 55, 0.1);

    transition: all 0.3s ease;
}

.st-key-analyzed_message_preview:hover {
    border-color: #D4AF37 !important;

    box-shadow:
        0 0 18px rgba(0, 191, 255, 0.4),
        0 0 25px rgba(212, 175, 55, 0.25);

    transform: translateY(-3px);
}

/* PREVIEW HEADING */

.st-key-analyzed_message_preview h3 {
    color: #D4AF37 !important;
    font-weight: 900 !important;
    text-shadow: 0 0 10px rgba(212, 175, 55, 0.5);
}
    /* AI SCREENING STATUS INDICATOR */

.st-key-message_screening_panel [data-testid="stAlert"] {
    background: rgba(0, 255, 102, 0.08) !important;

    border: 1px solid #00FF66 !important;
    border-radius: 12px !important;

    box-shadow:
        0 0 12px rgba(0, 255, 102, 0.25),
        0 0 20px rgba(0, 255, 102, 0.1);

    padding: 15px !important;
}

/* STATUS TEXT */

.st-key-message_screening_panel [data-testid="stAlert"] p {
    color: #00FF66 !important;
    font-weight: 900 !important;
    letter-spacing: 1px;
    text-shadow: 0 0 8px rgba(0, 255, 102, 0.5);
}
    /* SECURITY RECOMMENDATIONS HEADING */

.security-recommendations-heading {
    color: #F8FAFC !important;
    font-size: 27px !important;
    font-weight: 900 !important;
    letter-spacing: 1.5px;

    text-shadow:
        0 0 6px #00BFFF,
        0 0 15px rgba(0, 191, 255, 0.6);

    border-bottom: 2px solid #D4AF37;
    padding-bottom: 12px;
    margin-bottom: 20px;
}
    /* SPAM SECURITY RECOMMENDATION CARD */

.st-key-spam_security_recommendation {
    background: linear-gradient(
        135deg,
        rgba(35, 5, 5, 0.95),
        rgba(20, 15, 20, 0.98)
    ) !important;

    border: 1px solid #FF3030 !important;
    border-radius: 18px !important;

    padding: 20px !important;

    box-shadow:
        0 0 15px rgba(255, 48, 48, 0.25),
        0 0 25px rgba(255, 48, 48, 0.1);

    transition: all 0.3s ease;
}

.st-key-spam_security_recommendation:hover {
    border-color: #FF6666 !important;

    box-shadow:
        0 0 20px rgba(255, 48, 48, 0.5);

    transform: translateY(-3px);
}
    /* SAFE SECURITY RECOMMENDATION CARD */

.st-key-safe_security_recommendation {
    background: linear-gradient(
        135deg,
        rgba(5, 35, 15, 0.95),
        rgba(16, 24, 32, 0.98)
    ) !important;

    border: 1px solid #00FF66 !important;
    border-radius: 18px !important;

    padding: 20px !important;

    box-shadow:
        0 0 15px rgba(0, 255, 102, 0.25),
        0 0 25px rgba(0, 255, 102, 0.1);

    transition: all 0.3s ease;
}

.st-key-safe_security_recommendation:hover {
    border-color: #00D6C9 !important;

    box-shadow:
        0 0 20px rgba(0, 255, 102, 0.5);

    transform: translateY(-3px);
}
    
    
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 7. MESSAGE ANALYSIS PAGE
# ==========================================
def clear_message():
    st.session_state.message_input = ""

if page == "🔍 Message Analysis":

    # MESSAGE INPUT SECTION

    with st.container(border=True, key="message_screening_panel"):

        # AI SCREENING STATUS

        if st.session_state.screening_status == "READY":

            st.success("🟢 SYSTEM STATUS: READY TO SCAN")

        elif st.session_state.screening_status == "ANALYSIS COMPLETED":

            st.info("🔵 SYSTEM STATUS: ANALYSIS COMPLETED")

        elif st.session_state.screening_status == "THREAT DETECTED":

            st.error("🔴 SYSTEM STATUS: THREAT DETECTED")

        st.subheader("📩 Message Screening")

        st.write(
            "Enter or paste a message below. "
            "Our machine learning model will analyze its content "
            "and determine whether it is Spam or legitimate."
        )

        with st.form("message_analysis_form"):

            message = st.text_area(
                "Message Content",
                placeholder=(
                    "Example: Congratulations! You have won "
                    "a free prize. Click here to claim..."
                ),
                height=180,
                key="message_input"
            )

            st.caption(
                f"Characters entered: {len(message)}"
            )

            analyze_button = st.form_submit_button(
                "🔍 ANALYZE MESSAGE",
                use_container_width=True
            )
            
            clear_button = st.form_submit_button(
                "🗑 CLEAR MESSAGE",
                use_container_width=True,
                on_click=clear_message
            )

    # PREDICTION ENGINE

    if analyze_button:

        if message.strip():

            transformed_message = vectorizer.transform([message])

            prediction = model.predict(transformed_message)[0]

            probabilities = model.predict_proba(
                transformed_message
            )[0]

            predicted_index = list(model.classes_).index(
                prediction
            )

            confidence = probabilities[predicted_index] * 100

            prediction_label = str(prediction).strip().lower()
            
            if  prediction_label == "spam":
                
                st.session_state.screening_status = "THREAT DETECTED"
            
            else:
                
                st.session_state.screening_status = "ANALYSIS COMPLETED"

            # Save prediction
            st.session_state.total_message += 1

            if prediction_label == "spam":
                st.session_state.spam_count += 1
            else:
                st.session_state.safe_count += 1

            st.session_state.last_prediction = str(prediction)

            st.session_state.last_confidence = confidence

            st.session_state.last_message = message

            st.session_state.history.append({
                "Message": message,
                "Prediction": str(prediction),
                "Confidence": f"{confidence:.2f}%"
            })
            
            st.session_state.activity_log.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Date": datetime.now().strftime("%d-%m-%Y"),
                "Security Event": (
                    "🚨 Spam message detected"
                    if str(prediction).strip().lower() == "spam"
                    else "🛡️ Safe message identified"
                ),
                "Status": str(prediction).upper()
            })

        else:

            st.warning(
                "Please enter a message before starting the analysis."
            )

    # DISPLAY PREDICTION RESULTS

    if st.session_state.last_prediction is not None:

        prediction_label = str(
            st.session_state.last_prediction
        ).strip().lower()

        confidence = st.session_state.last_confidence

        st.divider()

        st.markdown(
            '<h2 class="screening-results-heading">📊 ANALYSIS RESULTS</h2>',
            unsafe_allow_html=True
        )

        st.caption(
            "Machine learning classification results."
        )

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True, key="classification_result_card"):

                st.subheader("Classification")

                if prediction_label == "spam":

                    st.error("⚠️ SPAM DETECTED")

                    st.write(
                        "This message has been identified as "
                        "potentially unwanted or suspicious."
                    )

                else:

                    st.success("✅ SAFE MESSAGE")

                    st.write(
                        "This message has been classified "
                        "as legitimate."
                    )

        with col2:

            with st.container(border=True, key="prediction_confidence_card"):

                st.subheader("Prediction Confidence")

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(max(float(confidence / 100), 0.0), 1.0)
                )

        # ANALYZED MESSAGE PREVIEW

        with st.container(border=True, key="analyzed_message_preview"):

            st.subheader("📝 Analyzed Message")

            st.write(st.session_state.last_message)

        # SECURITY RECOMMENDATIONS

        st.divider()

        st.markdown(
            '<h3 class="security-recommendations-heading">🛡️ SECURITY RECOMMENDATIONS</h3>',
            unsafe_allow_html=True
        )

        if prediction_label == "spam":
            
            with st.container(
                border=True,
                key="spam_security_recommendation"
            ):

                st.error(
                    "🚨 Suspicious message detected. "
                    "Avoid clicking links or sharing personal information."
                )

                st.warning(
                    "Recommendation: Block the sender, "
                    "report the message, and never share passwords or OTPs."
                )

        else:
            
            with st.container(
                border=True,
                key="safe_security_recommendation"
            ):

                st.success(
                    "✅ This message has been classified as safe."
                )

                st.info(
                    "Recommendation: Remain cautious when receiving "
                    "unexpected links or requests for personal information."
                )

# ==========================================
# 10. ABOUT PAGE
# ==========================================

if page == "⚙️ About":

        st.title("⚙️ ABOUT AI SPAM DETECTOR")

        st.write(
            "An intelligent message classification application "
            "powered by Machine Learning."
        )

        st.divider()

        with st.expander("🧠 MACHINE LEARNING MODEL", expanded=True):

            st.subheader("Classification Algorithm")
            st.write("Naive Bayes Classification")

            st.subheader("Feature Extraction")
            st.write("TF-IDF (Term Frequency-Inverse Document Frequency)")

            st.subheader("Classification Task")
            st.write("Binary Text Classification")

            col1, col2 = st.columns(2)

            with col1:
                with st.container(
                    border=True,
                    key="ham_category"
                ):
                    st.markdown(
                        """
                        <div style="
                            text-align: center;
                            padding: 12px;
                            color: #00FF66;
                            font-weight: 900;
                            text-shadow: 0 0 12px #00FF66;
                        ">
                            ✅ HAM<br>
                            Legitimate Message
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            with col2:
                with st.container(
                    border=True,
                    key="spam_category"
                ):
                    st.markdown(
                        """
                        <div style="
                            text-align: center;
                            padding: 12px;
                            color: #FF3030;
                            font-weight: 900;
                            text-shadow: 0 0 12px #FF3030;
                        ">
                            ⚠️ SPAM<br>
                            Unwanted Message
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

        with st.expander("💻 TECHNOLOGIES USED"):

            technologies = [
                "Python",
                "Scikit-learn",
                "Pandas",
                "NumPy",
                "Matplotlib",
                "Streamlit",
                "Joblib"
            ]

            for technology in technologies:
                st.write(f"• {technology}")

        with st.expander("🔬 HOW THE SYSTEM WORKS"):

            st.write("""
            **Step 1:** A user enters an SMS message.

            **Step 2:** TF-IDF converts the text into numerical features.

            **Step 3:** The trained Naive Bayes model analyzes the features.

            **Step 4:** The model predicts whether the message is Spam or Ham.

            **Step 5:** The application displays the prediction and confidence score.
            """)

        st.divider()

        st.subheader("👨‍💻 DEVELOPER")

        st.write("Developed & Design by ADUBASIM NONSO MIRACLE")

        st.caption("© 2026 AI Spam Detector. All Rights Reserved.")

# ==========================================
# 9. DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    with st.container(border=True, key="dashboard_welcome"):

        st.markdown(
            '<h1 class="red-gold-heading">🛡️ Welcome to Intelligent Message Protection</h1>',
            unsafe_allow_html=True
        )

        st.write(
            "Protect your digital communication using "
            "Machine Learning. Analyze messages, identify "
            "potential spam and distinguish legitimate messages."
        )

        st.success("AI Security System Ready")

    # AI SYSTEM STATUS PANEL

    with st.container(border=True, key="ai_system_status"):

        st.subheader("🖥️ AI SYSTEM STATUS")

        status_col1, status_col2, status_col3 = st.columns(3)

        with status_col1:
            with st.container(key="ai_engine_status"):
                st.success("🟢 AI ENGINE: ACTIVE")

        with status_col2:
            with st.container(key="ml_status"):
                st.info("🔵 MACHINE LEARNING: OPERATIONAL")

        with status_col3:
            with st.container(key="spam_status"):
                st.success("🟢 SPAM DETECTION: READY")

    total_message = len(st.session_state.history)
    spam_count = sum(
        1 for item in st.session_state.history
        if str(item["Prediction"]).strip().lower() == "spam"
    )
    ham_count = total_message - spam_count

    # SECURITY THREAT LEVEL

    if total_message == 0:

        threat_level = "NO DATA"
        threat_color = "#B8C2CC"

    else:

        spam_percentage = (spam_count / total_message) * 100

        if spam_percentage < 20:

            threat_level = "🟢 LOW"
            threat_color = "#00FF66"

        elif spam_percentage < 40:

            threat_level = "🟡 MEDIUM"
            threat_color = "#FFD700"

        else:

            threat_level = "🔴 HIGH"
            threat_color = "#FF3030"

    # SECURITY THREAT LEVEL DISPLAY

    st.markdown("### 🛡️ SECURITY THREAT LEVEL")

    with st.container(
        border=True,
        key="security_threat_level"
    ):
        st.subheader("Current Spam Threat Assessment")

        st.metric(
            label="THREAT LEVEL",
            value=threat_level
        )

        if total_message > 0:

            st.progress(
                min(spam_percentage / 100, 1.0),
                text=f"Spam Activity: {spam_percentage:.2f}%"
            )

        else:

            st.info(
                "Analyse messages to generate a threat assessment."
            )

        # LIVE ACTIVITY MONITOR

        st.markdown(
            '<h2 class="live-activity-heading">📡 LIVE ACTIVITY MONITOR</h2>',
            unsafe_allow_html=True
        )

        activity_col1, activity_col2, activity_col3, activity_col4 = st.columns(4)

        with activity_col1:
            with st.container(border=True, key="total_sms_activity"):
                st.metric(
                    "📩 Total SMS Analysed",
                    total_message
                )

        with activity_col2:
            with st.container(border=True, key="spam_activity"):
                st.metric(
                    "🚨 Spam Detection Activity",
                    spam_count
                )

        with activity_col3:
            with st.container(border=True, key="safe_activity"):
                st.metric(
                    "🛡️ Safe Message Activity",
                    ham_count
                )

        with activity_col4:
            with st.container(border=True, key="current_system_activity"):
                st.metric(
                    "🖥️ Current System Status",
                    "🟢 ONLINE"
                )

        # LIVE SECURITY ACTIVITY LOG

        st.markdown(
            '<h2 class="security-log-heading">🛡️ LIVE SECURITY ACTIVITY LOG</h2>',
            unsafe_allow_html=True
        )

        if st.session_state.activity_log:

            activity_df = pd.DataFrame(
                st.session_state.activity_log
            )

            def style_security_status(value):
                if str(value).upper() == "SPAM":
                    return "color: #FF3030; font-weight: bold;"

                if str(value).upper() in ["HAM", "SAFE"]:
                    return (
                        "background-color: #082B16;"
                        "color: #00FF66;"
                        "font-weight: bold;"
                    )

                return ""

            styled_activity_df = (
                activity_df.tail(10).style
                .set_table_styles([
                    {
                        "selector": "thead th",
                        "props": [
                            ("background-color", "#142A2E"),
                            ("color", "#D4AF37"),
                            ("font-weight", "bold"),
                            ("border-bottom", "2px solid #00BFFF"),
                            ("padding", "12px")
                        ]
                    },
                    {
                        "selector": "tbody td",
                        "props": [
                            ("background-color", "#101820"),
                            ("color", "#F8FAFC"),
                            ("border-bottom", "1px solid #263A45"),
                            ("padding", "12px")
                        ]
                    }
                ])
                .apply(
                    lambda column: [
                        style_security_status(value)
                        for value in column
                    ]
                )
                .hide(axis="index")
            )

            with st.container(
                border=True,
                key="security_activity_log"
            ):
                st.subheader("🔍 Recent Security Events")

                st.metric(
                    label="📊 TOTAL SECURITY EVENTS",
                    value=len(st.session_state.activity_log),
                    help="Total number of recorded security events."
                )

                # RECENT ACTIVITY SUMMARY

                latest_event = st.session_state.activity_log[-1]

                st.markdown("### 🔔 LATEST SECURITY EVENT")

                st.write(
                    f"**Event:** {latest_event['Security Event']}"
                )

                st.write(
                    f"**Status:** {latest_event['Status']}"
                )

                st.write(
                    f"**Date:** {latest_event['Date']}"
                )

                st.write(
                    f"**Time:** {latest_event['Time']}"
                )

                # CLEAR SECURITY ACTIVITY LOG

                if st.button(
                    "🗑️ CLEAR SECURITY ACTIVITY LOG",
                    key="clear_security_activity"
                ):
                    st.session_state.activity_log = []

                    st.success("Security activity log cleared successfully!")

                    st.rerun()

                st.table(styled_activity_df)

        
        
# ==========================================
# 10. MESSAGE ANALYTICS VISUALIZATION
# ==========================================

if page == "📊 Analytics":

    st.markdown(
        '<h2 class="analytics-heading">📈 Message Detection Analytics</h2>',
        unsafe_allow_html=True
    )
    st.caption(
        "Visual representation of your spam detection activities."
    )

    if st.session_state.history:

        spam_count = sum(
            1 for item in st.session_state.history
            if str(item["Prediction"]).strip().lower() == "spam"
        )
        ham_count = len(st.session_state.history) - spam_count

        fig, ax = plt.subplots(figsize=(8, 4))

        fig.patch.set_facecolor("#101820")
        ax.set_facecolor("#000000")

        categories = ["Spam Messages", "Safe Messages"]
        values = [spam_count, ham_count]

        ax.bar(
            categories,
            values,
            width=0.5,
            color=["#FF3030", "#00FF66"],
            edgecolor="#FFFFFF",
            linewidth=1.2,
            alpha=0.95
        )

        ax.set_title(
            "Spam vs Safe Message Distribution",
            fontsize=14,
            fontweight="bold",
            color="#00FF66",
            pad=18
        )
        ax.set_ylabel("Number of Messages")
        ax.set_xlabel("Classification")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#808080")
        ax.spines["left"].set_color("#808080")
        ax.tick_params(axis="x", colors="#FFFFFF")
        ax.tick_params(axis="y", colors="#FFFFFF")
        ax.grid(
            axis="y",
            linestyle="--",
            color="#00FF66",
            alpha=0.2
        )
        ax.set_axisbelow(True)

        for bar in ax.patches:
            height = bar.get_height()
            ax.annotate(
                f"{int(height)}",
                (bar.get_x() + bar.get_width() / 2, height),
                ha="center",
                va="bottom",
                color="#FFFFFF",
                fontsize=12,
                fontweight="bold",
                xytext=(0, 7),
                textcoords="offset points"
            )

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Analytics will appear after you analyze your first message."
        )

# ==========================================
# 11. ANALYSIS HISTORY
# ==========================================

if page == "📜 History":

    st.markdown(
        '<h2 class="history-heading">📜 Message Analysis History</h2>',
        unsafe_allow_html=True
    )
    st.caption(
        "Review and manage your previously analyzed messages."
    )

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        with st.container(border=True, key="history_container"):

            st.subheader("📋 Previous Analysis Records")

            styled_history = (
                history_df.style
                .set_properties(**{
                    "background-color": "#000000",
                    "color": "#FFFFFF",
                    "border": "1px solid #00BFFF"
                })
                .set_table_styles([
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#06121C"),
                            ("color", "#00BFFF"),
                            ("font-weight", "bold"),
                            ("border", "1px solid #00BFFF")
                        ]
                    }
                ])
            )

        st.dataframe(
            styled_history,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 DOWNLOAD ANALYSIS HISTORY",
            data=csv,
            file_name="spam_detection_history.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_history"
        )

        if st.button(
            "🗑 CLEAR ANALYSIS HISTORY",
            use_container_width=True,
            key="clear_history"
        ):

            st.session_state.history = []
            st.session_state.last_prediction = None
            st.session_state.last_confidence = 0.0
            st.session_state.last_message = None
            st.session_state.total_message = 0
            st.session_state.spam_count = 0
            st.session_state.safe_count = 0
            st.rerun()

    else:

        with st.container(border=True, key="empty_history"):

            st.info(
                "No analysis records available yet. "
                "Analyze a message to start building your history."
            )
        
# ==========================================
# 12. TECHNICAL INFORMATION
# ==========================================
    st.markdown(
        '<h2 class="technical-heading">⚙ Technical Information</h2>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Explore the machine learning technology behind this application."
    )

    with st.expander(
        "🧠 MACHINE LEARNING MODEL",
        key="ml_model_expander"
    ):
        st.subheader("Classification Algorithm")
        st.write("Naive Bayes Classification")

        st.subheader("Feature Extraction")
        st.write("TF-IDF (Term Frequency-Inverse Document Frequency)")

        st.subheader("Classification Task")
        st.write("Binary Text Classification")

        st.subheader("Prediction Categories")
        col1, col2 = st.columns(2)

        with col1:
            with st.container(border=True, key="ham_category"):
                st.markdown(
                    '<div style="text-align: center; padding: 12px; color: #00FF66; '
                    'font-weight: 900; text-shadow: 0 0 12px #00FF66;">'
                    '✅ HAM<br>Legitimate Message</div>',
                    unsafe_allow_html=True
                )

        with col2:
            with st.container(border=True, key="spam_category"):
                st.markdown(
                    '<div style="text-align: center; padding: 12px; color: #FF3030; '
                    'font-weight: 900; text-shadow: 0 0 12px #FF3030;">'
                    '⚠️ SPAM<br>Unwanted Message</div>',
                    unsafe_allow_html=True
                )

    with st.expander(
        "💻 TECHNOLOGIES USED",
        key="technologies_expander"
    ):
        technologies = [
            "Python",
            "Scikit-learn",
            "Pandas",
            "NumPy",
            "Matplotlib",
            "Streamlit",
            "Joblib"
        ]

        for technology in technologies:
            st.write(f"• {technology}")

    with st.expander(
        "🔬 HOW THE SYSTEM WORKS",
        key="system_workflow_expander"
    ):
        st.markdown("**Step 1:** A user enters an SMS message.")
        st.markdown("**Step 2:** TF-IDF converts the text into numerical features.")
        st.markdown("**Step 3:** The trained Naive Bayes model analyzes the features.")
        st.markdown("**Step 4:** The model predicts whether the message is Spam or Ham.")
        st.markdown("**Step 5:** The application displays the prediction and confidence score.")
    
# ==========================================
# 13. PROFESSIONAL FOOTER
# ==========================================


st.caption(
    "Intelligent Message Classification Powered by Machine Learning."
)

st.write(
    "Developed & Design by ADUBASIM NONSO MIRACLE"
)

st.caption(
    "© 2026 AI Spam Detector. All Rights Reserved."
)
    