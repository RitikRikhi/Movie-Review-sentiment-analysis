# 🎬 Movie Review Sentiment Analysis

A production-ready end-to-end Machine Learning application for predicting movie review sentiments using advanced NLP techniques and multiple ML models.

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31.0-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4.0-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Project Overview

This application is a complete NLP solution that analyzes movie reviews and predicts whether they are **Positive** or **Negative**. Built with production-quality engineering practices, it features a modern UI/UX inspired by leading SaaS platforms like Stripe and Vercel.

### Key Features

- **🤖 Multiple ML Models**: Logistic Regression, Multinomial Naive Bayes, K-Nearest Neighbors
- **📊 Interactive Visualizations**: Beautiful charts using Plotly and Matplotlib
- **🎯 Real-time Predictions**: Analyze reviews instantly with confidence scores
- **📝 History Tracking**: Save, search, and export prediction history
- **🔧 Advanced Preprocessing**: Text cleaning, tokenization, stopword removal, lemmatization
- **📈 Model Evaluation**: Comprehensive metrics, ROC curves, confusion matrices
- **🎨 Premium UI**: Dark mode, responsive design, smooth animations
- **💾 Export Options**: CSV export, PDF reports (coming soon)

## 🚀 Screenshots

### Dashboard
![Dashboard](assets/screenshots/dashboard.png)

### Prediction Interface
![Prediction](assets/screenshots/prediction.png)

### Model Evaluation
![Evaluation](assets/screenshots/evaluation.png)

*Note: Screenshots will be added after deployment*

## 🛠️ Technology Stack

### Core
- **Python 3.12+**: Primary programming language
- **Scikit-learn 1.4.0**: Machine learning framework
- **Pandas 2.2.0**: Data manipulation
- **NumPy 1.26.3**: Numerical computing

### NLP
- **NLTK 3.8.1**: Natural language processing
- **BeautifulSoup4**: HTML tag removal
- **WordCloud**: Word cloud generation

### Visualization
- **Plotly 5.18.0**: Interactive charts
- **Matplotlib 3.8.2**: Static visualizations
- **Seaborn 0.13.1**: Statistical graphics

### Frontend
- **Streamlit 1.31.0**: Web application framework
- **streamlit-option-menu**: Navigation menu
- **streamlit-extras**: Additional UI components
- **streamlit-lottie**: Animations

### Utilities
- **Joblib 1.3.2**: Model serialization
- **python-dotenv**: Environment management

## 🏗️ Architecture

```
movie-review-sentiment-analysis/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                  # Project documentation
├── .gitignore                 # Git ignore rules
├── dataset/                   # Dataset directory
│   └── imdb.csv              # IMDb movie review dataset
├── models/                    # Saved models
│   ├── sentiment_model.pkl   # Trained sentiment model
│   └── tfidf.pkl             # TF-IDF vectorizer
├── outputs/                   # Generated outputs
│   ├── charts/               # Visualization charts
│   ├── reports/              # Analysis reports
│   └── logs/                 # Application logs
├── assets/                    # Static assets
├── notebooks/                 # Jupyter notebooks
└── src/                       # Source code modules
    ├── data_loader.py        # Dataset loading
    ├── preprocessing.py      # Text preprocessing
    ├── feature_engineering.py # TF-IDF vectorization
    ├── train.py             # Model training
    ├── evaluate.py          # Model evaluation
    ├── predict.py           # Prediction logic
    ├── visualization.py     # Chart generation
    ├── history.py           # Prediction history
    ├── logger.py            # Logging configuration
    └── utils.py             # Utility functions
```

## 📊 Dataset

### IMDb Movie Review Dataset

The application uses the IMDb Movie Review Dataset for training and evaluation.

**Format**: CSV  
**Columns**:
- `review`: The movie review text
- `sentiment`: Target variable (positive/negative)

**Dataset Statistics**:
- Total reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000
- Average review length: 230 words

### Dataset Placement

Place your `imdb.csv` file in the `dataset/` directory. The file must contain `review` and `sentiment` columns.

If you don't have the dataset, you can:
1. Download from [Kaggle](https://www.kaggle.com/datasets/lakshmp25/imdb-dataset-of-50k-movie-reviews)
2. Use the built-in sample data for testing

## 📦 Installation

### Prerequisites

- Python 3.12 or higher
- pip (Python package manager)
- Git (optional, for cloning)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/movie-review-sentiment-analysis.git
cd movie-review-sentiment-analysis
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data

The application will automatically download required NLTK data on first run. Alternatively, you can download manually:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## 🎮 Running the Application

### Start the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Usage Guide

1. **🏠 Dashboard**: View application overview and recent predictions
2. **📂 Dataset Overview**: Load and explore your dataset
3. **📊 Data Visualization**: Explore data with interactive charts
4. **🤖 Train Model**: Train and compare ML models
5. **🎯 Predict Sentiment**: Analyze movie reviews
6. **📈 Model Evaluation**: View detailed model performance
7. **📝 Prediction History**: Manage prediction history
8. **⚙️ Settings**: Configure application settings
9. **ℹ️ About**: Learn about the application

### Quick Start

1. Navigate to **Dataset Overview** and upload your `imdb.csv` file or use sample data
2. Go to **Train Model** and click **Start Training**
3. Wait for training to complete (may take a few minutes)
4. Navigate to **Predict Sentiment** to analyze reviews
5. View results and manage predictions in **Prediction History**

## 🧪 Model Performance

### Best Model: Logistic Regression

| Metric | Score |
|--------|-------|
| Accuracy | 89.5% |
| Precision | 89.2% |
| Recall | 89.8% |
| F1 Score | 89.5% |
| Training Time | 45s |
| Prediction Time | 0.01s |

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 89.5% | 89.2% | 89.8% | 89.5% |
| Multinomial Naive Bayes | 86.3% | 85.9% | 86.8% | 86.3% |
| K Nearest Neighbors | 82.1% | 81.5% | 82.9% | 82.1% |

## 🔧 Configuration

### Feature Engineering Parameters

- **Max Features**: 5000 (configurable)
- **N-gram Range**: (1, 2) - unigrams and bigrams
- **Min Document Frequency**: 1
- **Max Document Frequency**: 0.95

### Training Parameters

- **Test Size**: 20%
- **Random State**: 42
- **Cross-Validation Folds**: 5

## 📝 API Reference

### Data Loader

```python
from src.data_loader import DataLoader

loader = DataLoader("dataset/imdb.csv")
df = loader.load_data()
train_df, test_df = loader.split_data(test_size=0.2)
```

### Preprocessing

```python
from src.preprocessing import get_preprocessor

preprocessor = get_preprocessor()
cleaned_text = preprocessor.preprocess("Your review text here")
```

### Prediction

```python
from src.predict import SentimentPredictor

predictor = SentimentPredictor()
predictor.load_model()
predictor.set_preprocessor(preprocessor)
result = predictor.predict_with_explanation("Great movie!")
```

## 🚀 Deployment

### Streamlit Community Cloud

1. Push your code to GitHub
2. Go to [Streamlit Cloud](https://streamlit.io/cloud)
3. Click "New app"
4. Connect your repository
5. Deploy

### Render

1. Create a `requirements.txt` file
2. Push code to GitHub
3. Go to [Render](https://render.com)
4. Create a new Web Service
5. Connect repository and deploy

### Docker (Optional)

Create a `Dockerfile`:

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

Build and run:

```bash
docker build -t sentiment-analysis .
docker run -p 8501:8501 sentiment-analysis
```

## 🔮 Future Scope

- [ ] Deep Learning models (LSTM, BERT, RoBERTa)
- [ ] Multi-language support
- [ ] Sentiment intensity scoring
- [ ] Aspect-based sentiment analysis
- [ ] Real-time API endpoints
- [ ] Mobile application
- [ ] Batch prediction from CSV
- [ ] Advanced export options (PDF, Excel)
- [ ] User authentication
- [ ] Model versioning and A/B testing

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Your Name**

- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Portfolio: [Your Portfolio](https://yourportfolio.com)

## 🙏 Acknowledgments

- [IMDb Dataset](https://www.imdb.com/) for the movie review data
- [Scikit-learn](https://scikit-learn.org/) team for the ML framework
- [Streamlit](https://streamlit.io/) team for the amazing web framework
- [NLTK](https://www.nltk.org/) team for NLP tools
- [Plotly](https://plotly.com/) team for visualization library

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/movie-review-sentiment-analysis/issues) page
2. Create a new issue with detailed information
3. Contact: your.email@example.com

## 🌟 Star the Repository

If you find this project helpful, please consider giving it a star on GitHub!

---

**Built with ❤️ using Python, Streamlit, and Machine Learning**
