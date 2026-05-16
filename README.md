# 🛫 Airline Sentiment Detection

A machine learning project that analyzes airline tweets to classify sentiment as **Positive**, **Negative**, or **Neutral** using Natural Language Processing and a trained Naive Bayes classifier.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-2.0+-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

## 📋 Project Overview

This project leverages a **Multinomial Naive Bayes classifier** trained on the Twitter US Airline Sentiment dataset to perform real-time sentiment analysis on airline-related text. It includes a complete pipeline from data preprocessing to a production-ready web application.

### Key Features

- ✈️ **Sentiment Classification** - Classify tweets/reviews into Positive, Negative, or Neutral categories
- 🎨 **Intuitive Web Interface** - Beautiful, responsive UI with purple gradient design
- 📊 **Confidence Scores** - View prediction confidence and detailed sentiment breakdown
- 🤖 **Pre-trained Model** - Ready-to-use model trained on 14,640+ airline tweets
- ⚡ **Real-time Analysis** - Get instant predictions on new text inputs
- 📈 **High Accuracy** - 60-70% accuracy on test data
- 🌍 **Live Deployment** - Deploy-ready application

## 📊 Dataset

| Aspect | Details |
|--------|---------|
| **Source** | Twitter US Airline Sentiment (Kaggle) |
| **Total Tweets** | 14,640 |
| **Sentiment Classes** | Positive, Negative, Neutral |
| **Model Accuracy** | 60-70% |
| **Train/Test Split** | 80/20 |

## 🛠️ Technology Stack

| Component | Technology |
|-----------|-----------|
| **Backend** | Python, Flask |
| **ML Libraries** | scikit-learn, NLTK |
| **Frontend** | HTML5, CSS3, JavaScript |
| **Model** | Multinomial Naive Bayes |
| **Vectorization** | TF-IDF |
| **Data Processing** | Pandas, NumPy |

## 🧹 Text Preprocessing Pipeline

The model uses an 8-step preprocessing pipeline to ensure consistent text cleaning:

1. **Lowercasing** - Convert all text to lowercase
2. **Special Characters Removal** - Remove punctuation and special characters
3. **Number Removal** - Strip all numeric values
4. **Tokenization** - Split text into individual tokens
5. **Stop Word Removal** - Filter common English stop words (NLTK)
6. **Whitespace Handling** - Normalize whitespace
7. **Label Encoding** - Convert sentiment labels to numeric values
8. **TF-IDF Vectorization** - Transform text into feature vectors

## 📁 Project Structure

```
airline_sentiment_detection_assignment/
├── backend.py                         # Flask application
├── sentiment_detection_code.ipynb      # Jupyter notebook with model training
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── templates/
│   └── index.html                      # Web interface
├── trained_models/
│   ├── sentiment_model.pkl             # Trained Naive Bayes model
│   └── tfidf_vectorizer.pkl            # TF-IDF vectorizer
├── toy_sentiment_dataset.csv           # Sample dataset
├── cleaned_toy_data.csv                # Cleaned sample data
└── Tweets.csv                          # Full dataset
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (optional)

### Installation

1. **Clone the repository** (or download the files)
   ```bash
   git clone <repository-url>
   cd airline_sentiment_detection_assignment
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data**
   ```bash
   python -c "import nltk; nltk.download('stopwords')"
   ```

### Running the Application

1. **Start the Flask server**
   ```bash
   python backend.py
   ```

2. **Open in your browser**
   - Navigate to `http://localhost:5000`

3. **Analyze sentiment**
   - Enter an airline tweet or review
   - Click the analyze button
   - View the sentiment prediction and confidence score

## 💻 Usage Examples

### Web Interface

Simply type or paste airline-related text and click "Analyze" to get:
- Predicted sentiment (Positive, Negative, Neutral)
- Confidence score (0-100%)
- Detailed sentiment breakdown

### Example Inputs

- "The airline staff was incredibly friendly and helpful!"
- "Flight was delayed by 3 hours with no explanation."
- "Average experience, nothing special."

## 📈 Model Performance

- **Accuracy**: 60-70%
- **Algorithm**: Multinomial Naive Bayes
- **Feature Extraction**: TF-IDF Vectorizer
- **Training Data**: 14,640 labeled tweets

## 📓 Jupyter Notebook

The `sentiment_detection_code.ipynb` notebook contains:
- Data exploration and visualization
- Model training and evaluation
- Performance metrics and confusion matrix
- Model serialization

To run the notebook:
```bash
jupyter notebook sentiment_detection_code.ipynb
```

## 🌐 Live Deployment

The application is deployed and accessible at:
**[https://shamoilaslam.pythonanywhere.com/](https://shamoilaslam.pythonanywhere.com/)**

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Improvement Ideas

- Implement more advanced NLP models (LSTM, BERT)
- Add sentiment intensity levels
- Support multiple languages
- Improve model accuracy with better features
- Add API endpoint documentation

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👤 Author

**Shamoil Aslam**
- GitHub: [@shamoilaslam](https://github.com/shamoilaslam)
- PythonAnywhere: [shamoilaslam.pythonanywhere.com](https://shamoilaslam.pythonanywhere.com/)

## 🙏 Acknowledgments

- Dataset: [Twitter US Airline Sentiment (Kaggle)](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
- Libraries: Flask, scikit-learn, NLTK, Pandas
- Inspired by NLP best practices and sentiment analysis tutorials

## 📧 Support

If you have any questions or issues, please open an issue on GitHub or contact the author.

---

**Made with ❤️ for NLP Enthusiasts**
3. Click "Analyze Sentiment"
4. View the prediction, confidence, and detailed scores

## Example Predictions

- **Positive**: "Best flight ever! Amazing customer service" → POSITIVE ✅
- **Negative**: "Terrible experience, long delays" → NEGATIVE ❌
- **Neutral**: "The flight was on time" → NEUTRAL ➡️

## Project Structure

```
emotion_detection_assignment/
├── backend.py                    # Flask application
├── requirements.txt              # Python dependencies
├── templates/index.html          # Frontend interface
├── trained_models/              # Pre-trained model files
└── sentiment_detection_code.ipynb  # Training notebook
```

## Assignment Completion

✅ Task 1: Code Review & Execution  
✅ Task 2: Dataset Selection  
✅ Task 3: Toy Dataset Creation  
✅ Task 4: Model Adaptation  
✅ Task 5: Cloud Deployment  
✅ Task 6: Live Testing & Validation

## Author

NLP Assignment - Emotion Detection / Sentiment Classification

---

**Try it now:** [https://shamoilaslam.pythonanywhere.com/](https://shamoilaslam.pythonanywhere.com/)
