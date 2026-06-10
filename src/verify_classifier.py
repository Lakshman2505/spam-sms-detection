import os
import sys

# Ensure parent directory is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import load_data
from src.classifier import train_and_evaluate

def test_pipeline():
    print("--- Starting SMS Spam Classifier Sanity Tests ---")
    
    # 1. Test dataset loading
    print("\n[Test 1] Loading dataset...")
    df, is_full = load_data()
    print(f"Dataset loaded. Total rows: {len(df)}")
    print(f"Using full dataset: {is_full}")
    assert len(df) > 0, "Dataset should have at least 1 record"
    print("✓ Data loading test passed.")
    
    # 2. Test model training for all classifiers
    classifiers = ["Naive Bayes", "Logistic Regression", "Support Vector Machine"]
    for classifier_name in classifiers:
        print(f"\n[Test 2] Training and evaluating: {classifier_name}...")
        try:
            pipeline, metrics, pred_features, splits = train_and_evaluate(
                df=df,
                model_type=classifier_name,
                vectorizer_type="TF-IDF",
                test_size=0.2,
                random_state=42,
                remove_stopwords=True,
                use_stemming=True
            )
            print(f"✓ Training success for {classifier_name}.")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1-Score: {metrics['f1_score']:.4f}")
            
            # Check prediction
            test_msg = "URGENT! Call 09066612661 now to claim your cash prize!"
            pred = pipeline.predict([test_msg])[0]
            pred_label = "spam" if pred == 1 else "ham"
            print(f"  Prediction test for '{test_msg}': {pred_label}")
            
            # Check predictive features
            if pred_features:
                print(f"  Top 3 spam words: {[w['word'] for w in pred_features['spam'][:3]]}")
                print(f"  Top 3 ham words: {[w['word'] for w in pred_features['ham'][:3]]}")
            else:
                print("  Feature importances not available (expected for non-linear SVM).")
        except Exception as e:
            print(f"❌ Error training {classifier_name}: {e}")
            raise e

    print("\n--- All Sanity Tests Completed Successfully! ---")

if __name__ == "__main__":
    test_pipeline()
