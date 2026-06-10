import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Try to download NLTK data for stemming; use fallback if offline
try:
    import nltk
    from nltk.stem import PorterStemmer
    # Download stopwords silently if possible
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords
    nltk_stopwords = set(stopwords.words('english'))
except Exception as e:
    print(f"NLTK setup skipped or offline: {e}. Using custom fallback preprocessors.")
    nltk = None
    PorterStemmer = None
    nltk_stopwords = None

# Comprehensive set of common English stopwords for offline fallback
FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", 
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", 
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", 
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", 
    "with", "about", "against", "between", "into", "through", "during", "before", "after", 
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", 
    "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", 
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", 
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", 
    "should", "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "couldn", "didn", 
    "doesn", "hadn", "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", 
    "shouldn", "wasn", "weren", "won", "wouldn"
}

def get_stopwords():
    """Returns the set of stopwords to use."""
    if nltk_stopwords:
        return nltk_stopwords
    return FALLBACK_STOPWORDS

class TextPreprocessor:
    """Custom preprocessor to clean, stem, and remove stopwords from text."""
    def __init__(self, remove_stopwords=True, use_stemming=True):
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.stopwords = get_stopwords()
        
        # Instantiate PorterStemmer if available
        if use_stemming and PorterStemmer:
            self.stemmer = PorterStemmer()
        else:
            self.stemmer = None

    def __call__(self, text):
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove punctuation and special characters, keeping alphanumeric and whitespace
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        
        # Split into tokens (words)
        tokens = text.split()
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
            
        # Apply stemming
        if self.use_stemming and self.stemmer:
            tokens = [self.stemmer.stem(t) for t in self.stemmer_tokens(tokens)]
            
        return " ".join(tokens)

    def stemmer_tokens(self, tokens):
        # Helper to avoid stemmer crashes on weird tokens
        valid_tokens = []
        for t in tokens:
            if len(t) < 20: # Avoid very long strings that might slow down stemming
                valid_tokens.append(t)
            else:
                valid_tokens.append(t[:20])
        return valid_tokens

def build_model_pipeline(vectorizer_type="TF-IDF", model_type="Naive Bayes", 
                         remove_stopwords=True, use_stemming=True, 
                         vectorizer_params=None, model_params=None):
    """
    Constructs a scikit-learn Pipeline with the specified preprocessor, vectorizer, and classifier.
    """
    # Preprocessor
    preprocessor = TextPreprocessor(remove_stopwords=remove_stopwords, use_stemming=use_stemming)
    
    # Vectorizer
    v_params = vectorizer_params or {}
    # Use our preprocessor callable
    if vectorizer_type == "TF-IDF":
        vectorizer = TfidfVectorizer(preprocessor=preprocessor, **v_params)
    else:
        vectorizer = CountVectorizer(preprocessor=preprocessor, **v_params)
        
    # Classifier
    m_params = model_params or {}
    if model_type == "Naive Bayes":
        classifier = MultinomialNB(**m_params)
    elif model_type == "Logistic Regression":
        classifier = LogisticRegression(max_iter=1000, **m_params)
    elif model_type == "Support Vector Machine":
        # Support Vector Machine
        # Ensure probability estimates are enabled for confidence prediction
        if "probability" not in m_params:
            m_params["probability"] = True
        classifier = SVC(**m_params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    # Build Pipeline
    pipeline = Pipeline([
        ('vectorizer', vectorizer),
        ('classifier', classifier)
    ])
    
    return pipeline

def get_top_predictive_features(pipeline, model_type, n=20):
    """
    Extracts the top features (words) that influence predictions towards Spam vs Ham.
    """
    vectorizer = pipeline.named_steps['vectorizer']
    classifier = pipeline.named_steps['classifier']
    
    # Check if feature names are available
    if not hasattr(vectorizer, 'get_feature_names_out'):
        return None
        
    feature_names = vectorizer.get_feature_names_out()
    if len(feature_names) == 0:
        return None
        
    top_spam = []
    top_ham = []
    
    try:
        if model_type == "Logistic Regression":
            coefs = classifier.coef_[0]
            # Match features with coefficients
            feature_coefs = sorted(zip(feature_names, coefs), key=lambda x: x[1], reverse=True)
            top_spam = [{"word": word, "score": float(score)} for word, score in feature_coefs[:n]]
            top_ham = [{"word": word, "score": float(score)} for word, score in feature_coefs[-n:]]
            # reverse top_ham to show most negative (most ham) first
            top_ham = sorted(top_ham, key=lambda x: x["score"])
            
        elif model_type == "Naive Bayes":
            # In MultinomialNB, feature_log_prob_ contains log probabilities of features given class.
            # Shape is (n_classes, n_features)
            # Class 0: Ham, Class 1: Spam
            log_prob_ham = classifier.feature_log_prob_[0]
            log_prob_spam = classifier.feature_log_prob_[1]
            
            # Use log likelihood ratio to find most discriminative features
            # log(P(W|Spam) / P(W|Ham)) = log P(W|Spam) - log P(W|Ham)
            ratios = log_prob_spam - log_prob_ham
            feature_ratios = sorted(zip(feature_names, ratios), key=lambda x: x[1], reverse=True)
            
            top_spam = [{"word": word, "score": float(score)} for word, score in feature_ratios[:n]]
            top_ham = [{"word": word, "score": float(score)} for word, score in feature_ratios[-n:]]
            top_ham = sorted(top_ham, key=lambda x: x["score"])
            
        elif model_type == "Support Vector Machine" and hasattr(classifier, 'coef_') and classifier.coef_ is not None:
            # Linear SVC has coef_
            # For non-linear (RBF) SVC, coef_ is not available.
            coefs = classifier.coef_.toarray()[0] if hasattr(classifier.coef_, 'toarray') else classifier.coef_[0]
            feature_coefs = sorted(zip(feature_names, coefs), key=lambda x: x[1], reverse=True)
            top_spam = [{"word": word, "score": float(score)} for word, score in feature_coefs[:n]]
            top_ham = [{"word": word, "score": float(score)} for word, score in feature_coefs[-n:]]
            top_ham = sorted(top_ham, key=lambda x: x["score"])
            
    except Exception as e:
        print(f"Could not calculate predictive features: {e}")
        return None
        
    if not top_spam and not top_ham:
        return None
        
    return {
        "spam": top_spam,
        "ham": top_ham
    }

def train_and_evaluate(df, model_type="Naive Bayes", vectorizer_type="TF-IDF", 
                       test_size=0.2, random_state=42, remove_stopwords=True, 
                       use_stemming=True, model_params=None, vectorizer_params=None):
    """
    Splits the data, builds the pipeline, trains it, evaluates it,
    and returns metrics, the pipeline, train-test sets, and feature importances.
    """
    # Map text labels to binary: ham -> 0, spam -> 1
    # Check if labels are string or integer
    if df['label'].dtype == object or isinstance(df['label'].iloc[0], str):
        df = df.copy()
        df['label_bin'] = df['label'].map({'ham': 0, 'spam': 1})
    else:
        df = df.copy()
        df['label_bin'] = df['label']
        
    # Handle NaN values if any
    df = df.dropna(subset=['label_bin', 'message'])
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], 
        df['label_bin'], 
        test_size=test_size, 
        random_state=random_state,
        stratify=df['label_bin'] # Ensure class proportions are maintained
    )
    
    # Build pipeline
    pipeline = build_model_pipeline(
        vectorizer_type=vectorizer_type,
        model_type=model_type,
        remove_stopwords=remove_stopwords,
        use_stemming=use_stemming,
        vectorizer_params=vectorizer_params,
        model_params=model_params
    )
    
    # Fit model
    pipeline.fit(X_train, y_train)
    
    # Predictions
    y_pred = pipeline.predict(X_test)
    
    # Check if model supports predict_proba (like NB, LR, or SVC with probability=True)
    if hasattr(pipeline.named_steps['classifier'], 'predict_proba'):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_prob = None
        
    # Compute metrics (positive class = 1 i.e. spam)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    report = classification_report(
        y_test, 
        y_pred, 
        target_names=['Ham', 'Spam'], 
        output_dict=True,
        zero_division=0
    )
    
    # Top predictive features
    predictive_features = get_top_predictive_features(pipeline, model_type)
    
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": conf_matrix,
        "classification_report": report,
        "y_test": y_test.values,
        "y_pred": y_pred,
        "y_prob": y_prob
    }
    
    return pipeline, metrics, predictive_features, (X_train, X_test, y_train, y_test)
