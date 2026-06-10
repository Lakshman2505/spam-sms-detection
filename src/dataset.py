import os
import urllib.request
import pandas as pd

# Standard public repository URL for the SMS Spam Collection dataset
DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
LOCAL_FILE = "data/sms_spam_collection.tsv"

# A robust offline fallback dataset in case there's no internet connection
OFFLINE_FALLBACK = [
    {"label": "ham", "message": "Hey, are you free to grab lunch today? Let me know."},
    {"label": "ham", "message": "I'm on my way home, will be there in 10 minutes. Please set the table."},
    {"label": "ham", "message": "Did you study for the exam tomorrow? I'm so stressed out."},
    {"label": "ham", "message": "Thanks for the birthday wishes! Had a great day yesterday."},
    {"label": "ham", "message": "Can you send me the slides from today's presentation?"},
    {"label": "ham", "message": "Sorry, I can't make it to the meeting. Let's reschedule for Thursday."},
    {"label": "ham", "message": "Hey! Long time no see. How have you been?"},
    {"label": "ham", "message": "The weather is beautiful today, let's go for a walk in the park."},
    {"label": "ham", "message": "I left my keys at your place. Did you find them?"},
    {"label": "ham", "message": "Sure, I'll help you move the furniture this weekend. See you Saturday."},
    {"label": "ham", "message": "Can we talk later? I'm in a middle of a lecture."},
    {"label": "ham", "message": "Just checking in to see if you arrived safely. Text me when you get this."},
    {"label": "ham", "message": "Do you need anything from the grocery store? I'm there right now."},
    {"label": "ham", "message": "That movie was amazing, we should watch the sequel sometime next week."},
    {"label": "ham", "message": "Happy New Year! Wish you health and happiness in the coming year."},
    {"label": "spam", "message": "CONGRATULATIONS! You have won a 1-week all-expenses-paid trip to Hawaii. Call 0800-123456 now to claim!"},
    {"label": "spam", "message": "URGENT! Your account has been compromised. Please visit http://verify-secure.com to reset your password immediately."},
    {"label": "spam", "message": "Get a guaranteed £500 Amazon gift card! Just text 'GIFT' to 88442. Premium SMS rates apply."},
    {"label": "spam", "message": "Double your money in just 24 hours! Safe and guaranteed. Join our scheme today by clicking here: bit.ly/easy-cash"},
    {"label": "spam", "message": "FREE ringtone! Reply with 'YES' to get your free download link. T&C apply. £3/msg."},
    {"label": "spam", "message": "Private! Your account statement for 2026 shows un-claimed points. Call 08719899217 now. Expiry 30/06/2026."},
    {"label": "spam", "message": "WINNER! You've been selected for a free iPad! Claim your prize now at http://win-ipad.com/claim."},
    {"label": "spam", "message": "LOANS up to £1000! No credit check. Immediate approval. Text LOAN to 60070 now to apply."},
    {"label": "spam", "message": "Exclusive Offer: Get 80% off on designer watches. Visit luxury-time.net now. Limited stock!"},
    {"label": "spam", "message": "You have 1 new voicemail. To listen, dial 09066612661. Charge £1.50 per min."},
    {"label": "spam", "message": "Congratulations! You've won £2,000 cash. To claim, call 09050000301. T&Cs apply."},
    {"label": "spam", "message": "Urgent! Please call 09061213237 from landline. Your cash prize awaits claim number 57321."},
    {"label": "spam", "message": "HOT deals! Reply YES to join. Get cheap deals directly to your mobile. Stop send STOP to 8282."},
    {"label": "spam", "message": "Wanna chat? Text CHAT to 80082. Local rates apply. 18+ only."},
    {"label": "spam", "message": "FINAL reminder! Your parcel is pending. Visit postal-track-now.info to arrange delivery."}
]

def load_data(data_dir="data"):
    """
    Loads the SMS spam dataset.
    First checks if 'data/sms_spam_collection.tsv' exists locally.
    If not, downloads it from the web repository and caches it locally.
    If offline or download fails, loads a fallback list of 30 standard messages.
    
    Returns:
        pd.DataFrame: A DataFrame with columns ['label', 'message']
        bool: True if loaded from a full dataset (local or downloaded), False if fallback was used.
    """
    os.makedirs(data_dir, exist_ok=True)
    
    if os.path.exists(LOCAL_FILE):
        try:
            df = pd.read_csv(LOCAL_FILE, sep='\t', names=['label', 'message'], header=None)
            # Ensure columns are labeled correctly and standard
            df = df.dropna(subset=['label', 'message'])
            return df, True
        except Exception as e:
            print(f"Error reading local file: {e}. Attempting download...")
            
    # Try downloading
    try:
        print(f"Downloading dataset from {DATA_URL}...")
        # Add a headers agent to avoid blockages
        req = urllib.request.Request(
            DATA_URL, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            data = response.read().decode('utf-8')
            
        with open(LOCAL_FILE, 'w', encoding='utf-8') as f:
            f.write(data)
            
        df = pd.read_csv(LOCAL_FILE, sep='\t', names=['label', 'message'], header=None)
        df = df.dropna(subset=['label', 'message'])
        return df, True
    except Exception as e:
        print(f"Failed to download dataset: {e}. Using offline fallback dataset.")
        # Create DataFrame from fallback
        df = pd.DataFrame(OFFLINE_FALLBACK)
        # Save fallback to file so it can be viewed locally
        try:
            df.to_csv(LOCAL_FILE, sep='\t', index=False, header=False)
        except Exception as write_err:
            print(f"Could not save fallback dataset to local file: {write_err}")
        return df, False
