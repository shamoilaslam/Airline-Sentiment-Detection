"""
Flask Backend for Airline Sentiment Classification
Frontend files served from templates/ folder
Model files loaded from trained_models/ folder
"""

import joblib
import re
from nltk.corpus import stopwords
import nltk
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Download required NLTK data on first run
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# ============================================================================
# LOAD PRE-TRAINED MODEL AND VECTORIZER
# ============================================================================
try:
    model = joblib.load('trained_models/sentiment_model.pkl')
    vectorizer = joblib.load('trained_models/tfidf_vectorizer.pkl')
    stop_words = set(stopwords.words('english'))
    print("✓ Model and vectorizer loaded successfully!")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None
    vectorizer = None

# ============================================================================
# TEXT CLEANING FUNCTION (Must match training preprocessing exactly)
# ============================================================================

def clean_text(text):
    """
    Clean and preprocess text using the same pipeline as model training.
    
    Steps:
    1. Lowercasing
    2. Remove special characters and punctuation
    3. Remove numbers
    4. Tokenization
    5. Stop word removal
    6. Whitespace handling
    """
    # Lowercase
    text = text.lower()
    
    # Remove special characters and punctuation
    text = re.sub(r'[!@#$%^&*()_+=\[\]{};:\'",.<>?/\\|-]', '', text)
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Tokenize and remove stopwords
    tokens = text.split()
    cleaned_tokens = [word for word in tokens if word not in stop_words and len(word) > 0]
    
    # Rejoin
    cleaned_text = ' '.join(cleaned_tokens)
    
    return cleaned_text

def predict_sentiment(user_text):
    """
    Predict sentiment from raw user input.
    
    Args:
        user_text (str): Raw text input
        
    Returns:
        dict: Prediction result with sentiment, confidence, and scores
    """
    if not user_text or not user_text.strip():
        return {
            'sentiment': 'unknown',
            'confidence': 0.0,
            'error': 'Empty input',
            'success': False
        }
    
    try:
        # Clean the text using same pipeline as training
        cleaned_text = clean_text(user_text)
        
        if not cleaned_text:
            return {
                'sentiment': 'unknown',
                'confidence': 0.0,
                'error': 'Text became empty after cleaning',
                'success': False
            }
        
        # Vectorize using learned vocabulary
        text_tfidf = vectorizer.transform([cleaned_text])
        
        # Predict sentiment
        prediction = model.predict(text_tfidf)[0]
        
        # Get confidence scores for all classes
        probabilities = model.predict_proba(text_tfidf)[0]
        confidence_dict = {}
        for idx, sentiment_class in enumerate(model.classes_):
            confidence_dict[sentiment_class] = float(probabilities[idx])
        
        max_confidence = max(confidence_dict.values())
        
        return {
            'sentiment': str(prediction),
            'confidence': round(max_confidence, 4),
            'scores': {sentiment: round(score, 4) 
                      for sentiment, score in confidence_dict.items()},
            'success': True
        }
        
    except Exception as e:
        return {
            'sentiment': 'error',
            'confidence': 0.0,
            'error': str(e),
            'success': False
        }

# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.route('/')
def home():
    """Serve the HTML frontend from templates folder."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_api():
    """JSON API endpoint for sentiment prediction."""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({
                'success': False,
                'error': 'Empty text provided'
            }), 400
        
        result = predict_sentiment(text)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for deployment monitoring."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None,
        'application': 'Airline Sentiment Classifier'
    })

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500

# ============================================================================
# APPLICATION ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    # For development only - use proper WSGI server on production
    app.run(debug=False, host='0.0.0.0', port=5000)
