import sys
import os
import re
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Add workspace and src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import load_data
from src.classifier import train_and_evaluate, get_stopwords

# Page Config
st.set_page_config(
    page_title="SMS Spam AI Classifier",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set custom styling for premium look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Font overrides */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header card */
    .main-header {
        background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.3);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: white !important;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.2rem;
        opacity: 0.95;
        font-weight: 300;
    }
    
    /* Metric Cards */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin-bottom: 2rem;
        flex-wrap: wrap;
    }
    .metric-card {
        flex: 1;
        min-width: 180px;
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(148, 163, 184, 0.15);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 20px -8px rgba(99, 102, 241, 0.2);
        border-color: rgba(99, 102, 241, 0.4);
    }
    .metric-val {
        font-size: 2.5rem;
        font-weight: 800;
        color: #6366f1;
        margin-bottom: 0.2rem;
    }
    .metric-lbl {
        font-size: 0.9rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Classification Badges */
    .spam-badge {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 0.5rem 1.5rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 1.3rem;
        display: inline-block;
        border: 1px solid #fca5a5;
        margin-bottom: 1rem;
    }
    .ham-badge {
        background-color: #dcfce7;
        color: #15803d;
        padding: 0.5rem 1.5rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 1.3rem;
        display: inline-block;
        border: 1px solid #86efac;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Application Header HTML
st.markdown("""
<div class="main-header">
    <h1>✉️ SMS Spam AI Classifier</h1>
    <p>Train, evaluate, and test natural language processing models to identify mobile spam messages.</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state for caching training info
if 'trained_pipeline' not in st.session_state:
    st.session_state.trained_pipeline = None
    st.session_state.metrics = None
    st.session_state.predictive_features = None
    st.session_state.dataset = None
    st.session_state.is_full_dataset = None
    st.session_state.splits = None
    st.session_state.current_config = {}

# 1. LOAD DATA ONCE
@st.cache_data(show_spinner="Loading SMS Spam Collection dataset...")
def get_cached_data():
    return load_data()

try:
    df, is_full = get_cached_data()
    st.session_state.dataset = df
    st.session_state.is_full_dataset = is_full
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# 2. SIDEBAR CONFIGURATION
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/561/561127.png", width=80)
st.sidebar.header("🛠️ Configuration Panel")

st.sidebar.subheader("1. Text Vectorizer")
vectorizer_type = st.sidebar.selectbox(
    "Feature Representation",
    ["TF-IDF", "Count Vectorizer (Bag of Words)"],
    help="TF-IDF weights words based on their document frequency. Count Vectorizer uses raw frequencies."
)

ngram_range_select = st.sidebar.selectbox(
    "N-gram Range",
    ["Unigrams only (1, 1)", "Unigrams & Bigrams (1, 2)", "Unigrams, Bigrams & Trigrams (1, 3)"],
    index=0
)
ngram_map = {
    "Unigrams only (1, 1)": (1, 1),
    "Unigrams & Bigrams (1, 2)": (1, 2),
    "Unigrams, Bigrams & Trigrams (1, 3)": (1, 3)
}
ngram_range = ngram_map[ngram_range_select]

st.sidebar.subheader("2. Text Cleaning")
remove_stopwords = st.sidebar.checkbox("Remove Stop Words", value=True, help="Filter out common words (e.g. 'the', 'is')")
use_stemming = st.sidebar.checkbox("Use Word Stemming", value=True, help="Reduce words to their root form (e.g. 'running' -> 'run')")

st.sidebar.subheader("3. Model Selection")
model_type = st.sidebar.selectbox(
    "Classifier Algorithm",
    ["Naive Bayes", "Logistic Regression", "Support Vector Machine"]
)

# Hyperparameters based on chosen model
model_params = {}
if model_type == "Naive Bayes":
    alpha = st.sidebar.slider("Laplace Smoothing (Alpha)", 0.01, 5.0, 1.0, 0.1)
    model_params["alpha"] = alpha
elif model_type == "Logistic Regression":
    C = st.sidebar.slider("Inverse Regularization Strength (C)", 0.01, 10.0, 1.0, 0.1)
    solver = st.sidebar.selectbox("Solver", ["lbfgs", "liblinear"])
    model_params["C"] = C
    model_params["solver"] = solver
elif model_type == "Support Vector Machine":
    C = st.sidebar.slider("Regularization Parameter (C)", 0.1, 10.0, 1.0, 0.1)
    kernel = st.sidebar.selectbox("Kernel Function", ["linear", "rbf", "sigmoid"])
    model_params["C"] = C
    model_params["kernel"] = kernel
    # SVM takes longer with probability=True, but required for confidence sliders.
    model_params["probability"] = True

st.sidebar.subheader("4. Validation Split")
test_size = st.sidebar.slider("Test Split Size (%)", 10, 50, 20, 5) / 100.0

# Detect configuration change to prompt training
config_key = {
    "vectorizer_type": vectorizer_type,
    "ngram_range": ngram_range,
    "remove_stopwords": remove_stopwords,
    "use_stemming": use_stemming,
    "model_type": model_type,
    "model_params": model_params,
    "test_size": test_size
}

# Training action
train_btn = st.sidebar.button("🚀 Train Model", use_container_width=True)

# Autotrain on startup if not already trained
should_train = train_btn or (st.session_state.trained_pipeline is None)

if should_train:
    with st.spinner("Preprocessing text and training model..."):
        # Compile vectorizer arguments
        vectorizer_params = {
            "ngram_range": ngram_range,
            "lowercase": True
        }
        
        # Train and evaluate
        pipeline, metrics, pred_features, splits = train_and_evaluate(
            df=st.session_state.dataset,
            model_type=model_type,
            vectorizer_type=vectorizer_type,
            test_size=test_size,
            random_state=42,
            remove_stopwords=remove_stopwords,
            use_stemming=use_stemming,
            model_params=model_params,
            vectorizer_params=vectorizer_params
        )
        
        # Save to session state
        st.session_state.trained_pipeline = pipeline
        st.session_state.metrics = metrics
        st.session_state.predictive_features = pred_features
        st.session_state.splits = splits
        st.session_state.current_config = config_key
        st.sidebar.success("Model trained successfully!")

# Display dataset details in sidebar
if st.session_state.is_full_dataset:
    st.sidebar.info(f"📊 Dataset: **Full UCI Collection** ({len(st.session_state.dataset)} messages loaded)")
else:
    st.sidebar.warning(f"⚠️ Offline Fallback Loaded ({len(st.session_state.dataset)} messages loaded due to connection limitations)")

# 3. DEFINE TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset & EDA", 
    "📈 Evaluation Metrics", 
    "🔮 Test Single Message", 
    "📂 Batch Classification"
])

# ================= TAB 1: EDA =================
with tab1:
    st.subheader("Exploratory Data Analysis")
    
    # Grid of stats
    total_msgs = len(df)
    spam_count = len(df[df['label'] == 'spam'])
    ham_count = len(df[df['label'] == 'ham'])
    spam_pct = (spam_count / total_msgs) * 100
    ham_pct = (ham_count / total_msgs) * 100
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{total_msgs}</div>
            <div class="metric-lbl">Total SMS Messages</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="color: #10b981;">{ham_count} ({ham_pct:.1f}%)</div>
            <div class="metric-lbl">Legitimate (Ham)</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="color: #ef4444;">{spam_count} ({spam_pct:.1f}%)</div>
            <div class="metric-lbl">Spam Messages</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("---")
    
    # Plots
    st.write("### Data Distributions")
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    
    # Custom palette
    colors = ['#10b981', '#ef4444'] # Green, Red
    
    # Plot 1: Class Balance Pie
    ax[0].pie(
        [ham_count, spam_count], 
        labels=['Legitimate (Ham)', 'Spam'], 
        autopct='%1.1f%%', 
        startangle=90, 
        colors=colors,
        explode=(0, 0.1),
        textprops={'fontsize': 12, 'weight': 'bold'}
    )
    ax[0].set_title("Class Proportion", fontsize=14, weight='bold', pad=20)
    
    # Plot 2: Length Distribution
    # Add length column
    df_len = df.copy()
    df_len['length'] = df_len['message'].apply(len)
    
    sns.histplot(
        data=df_len, 
        x='length', 
        hue='label', 
        bins=60, 
        kde=True, 
        ax=ax[1], 
        palette={'ham': '#10b981', 'spam': '#ef4444'},
        multiple="dodge",
        shrink=.8
    )
    ax[1].set_title("Message Character Length Distribution", fontsize=14, weight='bold', pad=20)
    ax[1].set_xlabel("Message Length (Characters)", fontsize=11)
    ax[1].set_ylabel("Frequency", fontsize=11)
    ax[1].set_xlim(0, 300) # Cut off extreme values for visual cleanliness
    
    st.pyplot(fig)
    
    st.markdown("""
    > [!TIP]
    > **EDA Insight**: Legitimate messages (ham) are heavily skewed towards shorter lengths (typically under 100 characters), while spam messages peak around 130–160 characters. This length pattern makes character count an excellent feature for spam classifiers.
    """)
    
    # Dataset Table Viewer
    st.write("### Browse Raw Dataset Samples")
    with st.expander("Click to view raw messages table"):
        search_query = st.text_input("Filter messages by keyword:")
        filtered_df = df
        if search_query:
            filtered_df = df[df['message'].str.contains(search_query, case=False)]
        st.dataframe(filtered_df, use_container_width=True)

# ================= TAB 2: EVALUATION =================
with tab2:
    st.subheader("Model Performance Diagnostics")
    
    metrics = st.session_state.metrics
    pred_features = st.session_state.predictive_features
    
    # Metrics display
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{metrics['accuracy']:.4f}</div>
            <div class="metric-lbl">Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{metrics['precision']:.4f}</div>
            <div class="metric-lbl">Precision</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{metrics['recall']:.4f}</div>
            <div class="metric-lbl">Recall (Sensitivity)</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{metrics['f1_score']:.4f}</div>
            <div class="metric-lbl">F1-Score</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("---")
    
    # Details Grid
    eval_col1, eval_col2 = st.columns([1, 1])
    
    with eval_col1:
        st.write("#### Confusion Matrix")
        cm = metrics['confusion_matrix']
        
        # Plot confusion matrix cleanly
        fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues', 
            xticklabels=['Predicted Ham', 'Predicted Spam'], 
            yticklabels=['Actual Ham', 'Actual Spam'],
            cbar=False,
            annot_kws={'size': 14, 'weight': 'bold'},
            ax=ax_cm
        )
        ax_cm.set_title("Validation Confusion Matrix", fontsize=12, pad=15, weight='bold')
        st.pyplot(fig_cm)
        
        # Display classification explanation
        st.markdown(f"""
        - **True Negatives (Correct Legit)**: `{cm[0][0]}` messages correctly flagged as legitimate.
        - **False Positives (Type I Error)**: `{cm[0][1]}` legitimate messages incorrectly marked as spam.
        - **False Negatives (Type II Error)**: `{cm[1][0]}` spam messages missed by the filter.
        - **True Positives (Correct Spam)**: `{cm[1][1]}` spam messages correctly identified.
        """)
        
    with eval_col2:
        st.write("#### Full Classification Report")
        report_df = pd.DataFrame(metrics['classification_report']).transpose()
        st.dataframe(report_df.style.format(precision=4), use_container_width=True)
        
        # Brief description of metrics
        st.info("""
        * **Precision**: What percentage of flagged spam was actually spam? (Crucial: false spam flags annoy users).
        * **Recall**: What percentage of total spam did we successfully block?
        * **F1-Score**: The harmonic mean of Precision and Recall.
        """)
        
    # Top features charts
    st.write("---")
    st.write("### Model Coefficients: Predictive Features")
    
    if pred_features is not None:
        feat_col1, feat_col2 = st.columns(2)
        
        with feat_col1:
            st.write("#### 🔴 Top 15 Spam-Indicating Words")
            spam_feat_df = pd.DataFrame(pred_features["spam"][:15])
            fig_spam, ax_spam = plt.subplots(figsize=(8, 6))
            sns.barplot(
                x="score", 
                y="word", 
                data=spam_feat_df, 
                ax=ax_spam, 
                palette="Reds_r"
            )
            ax_spam.set_title("Spam Coefficients (Log Odds / Odds Ratio)", fontsize=11, weight='bold')
            ax_spam.set_xlabel("Significance Score")
            st.pyplot(fig_spam)
            
        with feat_col2:
            st.write("#### 🟢 Top 15 Legitimate-Indicating Words")
            ham_feat_df = pd.DataFrame(pred_features["ham"][:15])
            fig_ham, ax_ham = plt.subplots(figsize=(8, 6))
            sns.barplot(
                x="score", 
                y="word", 
                data=ham_feat_df, 
                ax=ax_ham, 
                palette="Greens"
            )
            ax_ham.set_title("Ham Coefficients (Log Odds / Odds Ratio)", fontsize=11, weight='bold')
            ax_ham.set_xlabel("Significance Score")
            st.pyplot(fig_ham)
    else:
        st.warning("Feature importance is not available for this model configuration (e.g., non-linear SVM kernels). Select Logistic Regression, Naive Bayes, or SVM with a Linear Kernel to visualize predictive features.")

# ================= TAB 3: SINGLE PREDICTION =================
with tab3:
    st.subheader("Test Model with Custom Message")
    st.write("Enter an SMS message below to evaluate its classification status in real time.")
    
    input_text = st.text_area(
        "Message Text:",
        value="URGENT! Your mobile number has won a £2,000 bonus prize. Call 09061213237 now to claim. Expiry tomorrow!",
        height=120,
        placeholder="Type or paste SMS content here..."
    )
    
    if input_text.strip():
        pipeline = st.session_state.trained_pipeline
        
        # Classify
        pred = pipeline.predict([input_text])[0]
        
        # Estimate probability
        if hasattr(pipeline.named_steps['classifier'], 'predict_proba'):
            probs = pipeline.predict_proba([input_text])[0]
            confidence = probs[pred] * 100
        else:
            confidence = None
            
        st.write("### Prediction Results:")
        
        if pred == 1:
            st.markdown('<div class="spam-badge">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
            if confidence:
                st.write(f"Confidence score: **{confidence:.2f}%**")
                st.progress(int(confidence))
        else:
            st.markdown('<div class="ham-badge">✅ LEGITIMATE (HAM)</div>', unsafe_allow_html=True)
            if confidence:
                st.write(f"Confidence score: **{confidence:.2f}%**")
                st.progress(int(confidence))
                
        # Word highlight explanation
        st.write("#### Keyword Analysis")
        st.write("Here is how the classifier evaluates your message. Words highlighted in **Red** strongly predict Spam, while words in **Blue** predict Legitimate (Ham) based on feature importances.")
        
        pred_features = st.session_state.predictive_features
        spam_words = [w["word"] for w in (pred_features["spam"] if pred_features else [])]
        ham_words = [w["word"] for w in (pred_features["ham"] if pred_features else [])]
        
        words = input_text.split()
        highlighted_words = []
        for word in words:
            # Strip non-alphanumeric chars for matching
            cleaned = re.sub(r'[^a-zA-Z0-9]', '', word).lower()
            if cleaned in spam_words:
                highlighted_words.append(f"<span style='color: #ef4444; font-weight: 700; text-decoration: underline;'>{word}</span>")
            elif cleaned in ham_words:
                highlighted_words.append(f"<span style='color: #3b82f6; font-weight: 700; text-decoration: underline;'>{word}</span>")
            else:
                highlighted_words.append(word)
                
        highlighted_text = " ".join(highlighted_words)
        st.markdown(f"""
        <div style="background-color: rgba(148, 163, 184, 0.05); padding: 1.5rem; border-radius: 10px; border-left: 5px solid #6366f1; line-height: 1.6; font-size: 1.15rem;">
            {highlighted_text}
        </div>
        """, unsafe_allow_html=True)
        
        # Detailed diagnostic expander
        with st.expander("Show detailed text processing pipeline step-by-step"):
            st.write("##### 1. Raw Input Text")
            st.code(input_text)
            
            st.write("##### 2. Applied Preprocessing Tokenizer")
            # Pull preprocessor callable from the vectorizer
            preprocessor = pipeline.named_steps['vectorizer'].preprocessor
            preprocessed_str = preprocessor(input_text)
            st.code(preprocessed_str.split())
            
            st.write("##### 3. Vectorized Sparse Vector representation (non-zero tokens)")
            vectorized_matrix = pipeline.named_steps['vectorizer'].transform([input_text])
            feature_names = pipeline.named_steps['vectorizer'].get_feature_names_out()
            
            non_zeros = vectorized_matrix.nonzero()[1]
            non_zero_feats = {feature_names[i]: vectorized_matrix[0, i] for i in non_zeros}
            st.json(non_zero_feats)
    else:
        st.warning("Please enter some message text to test.")

# ================= TAB 4: BATCH INFERENCE =================
with tab4:
    st.subheader("Batch Message Classification")
    st.write("Upload a CSV file with message logs to perform bulk classification predictions.")
    
    # Create sample CSV content to download
    sample_df = pd.DataFrame({
        "message": [
            "Hi, did you get the documents I emailed you?",
            "FREE entry into our competition to win a cash prize! Text WIN to 80085 now!",
            "I will call you in 5 minutes when I get in the office.",
            "URGENT: Your account statement is ready. Call 0800-445566 to check your credit."
        ]
    })
    
    sample_csv = sample_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Download Sample CSV Template",
        sample_csv,
        "sample_sms.csv",
        "text/csv",
        key='download-sample-csv'
    )
    
    st.write("---")
    
    uploaded_file = st.file_uploader("Upload CSV Message File", type=["csv"])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            # Message column selection
            col_options = batch_df.columns.tolist()
            text_col = st.selectbox(
                "Select the Column containing the SMS texts:",
                col_options,
                index=0 if "message" in col_options else (col_options.index("text") if "text" in col_options else 0)
            )
            
            if st.button("🔮 Run Batch Predictions", use_container_width=True):
                with st.spinner("Processing batch inputs..."):
                    pipeline = st.session_state.trained_pipeline
                    
                    # Convert to list and predict
                    messages = batch_df[text_col].fillna("").astype(str).tolist()
                    predictions = pipeline.predict(messages)
                    
                    # Add to df
                    batch_df['prediction_label'] = ['spam' if p == 1 else 'ham' for p in predictions]
                    
                    # Add confidence if available
                    if hasattr(pipeline.named_steps['classifier'], 'predict_proba'):
                        probs = pipeline.named_steps['classifier'].predict_proba(messages)
                        batch_df['prediction_confidence'] = [probs[i][predictions[i]] for i in range(len(predictions))]
                    
                    st.write("### Prediction Results Preview:")
                    st.dataframe(batch_df.head(20), use_container_width=True)
                    
                    # Visual representation of predictions
                    spam_count = (batch_df['prediction_label'] == 'spam').sum()
                    ham_count = (batch_df['prediction_label'] == 'ham').sum()
                    
                    fig_batch, ax_batch = plt.subplots(figsize=(6, 3))
                    sns.countplot(x='prediction_label', data=batch_df, ax=ax_batch, palette=['#10b981', '#ef4444'])
                    ax_batch.set_title("Batch Prediction Distribution")
                    st.pyplot(fig_batch)
                    
                    # Download predicted CSV
                    result_csv = batch_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📥 Download Annotated Prediction CSV",
                        result_csv,
                        "sms_predictions.csv",
                        "text/csv",
                        key='download-prediction-results',
                        use_container_width=True
                    )
        except Exception as e:
            st.error(f"Error parsing uploaded CSV file: {e}")
