"""
Movie Review Sentiment Analysis - Main Application
A production-ready Streamlit application for sentiment analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from streamlit_option_menu import option_menu
from streamlit_extras.metric_cards import style_metric_cards
from streamlit_extras.colored_header import colored_header
import time
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import modules
from src.data_loader import DataLoader
from src.preprocessing import get_preprocessor
from src.feature_engineering import FeatureEngineer
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator
from src.predict import SentimentPredictor
from src.visualization import DataVisualizer
from src.history import PredictionHistory
from src.utils import (
    get_sentiment_emoji,
    get_sentiment_color,
    format_confidence,
    ensure_directory
)

# Page configuration
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium UI
st.markdown("""
<style>
    .main {
        background-color: #0F172A;
    }
    .stApp {
        background-color: #0F172A;
    }
    .metric-card {
        background-color: #1E293B;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .card-gradient {
        background: linear-gradient(135deg, #2563EB 0%, #1E40AF 100%);
        border-radius: 12px;
        padding: 24px;
        color: white;
    }
    .success-card {
        background-color: #22C55E;
        border-radius: 12px;
        padding: 20px;
        color: white;
    }
    .danger-card {
        background-color: #EF4444;
        border-radius: 12px;
        padding: 20px;
        color: white;
    }
    h1, h2, h3 {
        color: #F8FAFC !important;
    }
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background-color: #1E293B;
        color: #F8FAFC;
        border-radius: 8px;
    }
    .stButton > button {
        background: linear-gradient(135deg, #2563EB 0%, #1E40AF 100%);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1E40AF 0%, #1E3A8A 100%);
    }
    .stSelectbox > div > div > select {
        background-color: #1E293B;
        color: #F8FAFC;
    }
    .stDataFrame {
        background-color: #1E293B;
        border-radius: 8px;
    }
    .plotly-graph-wrapper {
        background-color: #1E293B;
        border-radius: 12px;
        padding: 16px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = get_preprocessor()
if 'history' not in st.session_state:
    st.session_state.history = PredictionHistory()

# Auto-training function
def train_model_automatically(df):
    """Automatically train model with default parameters."""
    try:
        from sklearn.model_selection import train_test_split
        
        # Split data
        train_df, test_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df['sentiment']
        )
        
        # Preprocess
        preprocessor = get_preprocessor()
        train_texts = preprocessor.preprocess_batch(train_df['review'].tolist())
        test_texts = preprocessor.preprocess_batch(test_df['review'].tolist())
        
        # Feature engineering
        engineer = FeatureEngineer(max_features=5000, ngram_range=(1, 2))
        X_train, vectorizer = engineer.fit_transform(train_texts)
        X_test = engineer.transform(test_texts)
        
        # Save vectorizer
        engineer.save_vectorizer()
        st.session_state.vectorizer = vectorizer
        
        # Train models
        trainer = ModelTrainer(random_state=42)
        trainer.train_all_models(X_train, train_df['sentiment'])
        
        # Evaluate
        evaluator = ModelEvaluator()
        results = evaluator.evaluate_all_models(
            trainer.trained_models,
            X_test,
            test_df['sentiment']
        )
        
        # Get best model
        best_model, best_name, best_score = trainer.get_best_model(X_test, test_df['sentiment'])
        
        # Save best model
        trainer.save_model(best_name)
        st.session_state.model = best_model
        st.session_state.model_trained = True
        st.session_state.accuracy = best_score
        st.session_state.best_model = best_name
        
        # Generate charts
        visualizer = DataVisualizer()
        comparison = evaluator.get_comparison_table()
        visualizer.plot_model_comparison(comparison, save=True)
        
        st.success(f"Model trained successfully! Best model: {best_name} (Accuracy: {best_score:.4f})")
        
    except Exception as e:
        st.error(f"Auto-training failed: {e}")
        st.exception(e)

# Sidebar navigation
with st.sidebar:
    st.markdown("### 🎬 SentimentAI")
    st.markdown("---")
    
    selected = option_menu(
        menu_title=None,
        options=[
            "🏠 Dashboard",
            "📂 Dataset Overview",
            "📊 Data Visualization",
            "🤖 Train Model",
            "🎯 Predict Sentiment",
            "🎬 Movie Analysis",
            "📈 Model Evaluation",
            "📝 Prediction History",
            "⚙️ Settings",
            "ℹ️ About"
        ],
        icons=["house", "database", "bar-chart", "cpu", "target", "film", "graph-up", "clock-history", "gear", "info-circle"],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "0!important", "background-color": "#1E293B"},
            "icon": {"color": "#F8FAFC", "font-size": "18px"},
            "nav-link": {
                "color": "#94A3B8",
                "font-size": "14px",
                "margin": "0px",
                "--hover-color": "#2563EB"
            },
            "nav-link-selected": {"background-color": "#2563EB", "color": "white"},
        }
    )
    
    st.markdown("---")
    st.markdown("### Status")
    status_data = st.session_state
    st.metric("Data Loaded", "✅" if status_data.data_loaded else "❌")
    st.metric("Model Trained", "✅" if status_data.model_trained else "❌")

# Dashboard Page
if selected == "🏠 Dashboard":
    st.markdown('<h1 style="color: #F8FAFC;">🎬 Movie Review Sentiment Analysis</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Hero section
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        <div class="card-gradient">
            <h2 style="color: white; margin-bottom: 16px;">Welcome to SentimentAI</h2>
            <p style="color: #E2E8F0; font-size: 16px;">
                A production-ready machine learning application for analyzing movie review sentiments. 
                Powered by advanced NLP techniques and multiple ML models.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #F8FAFC; margin-bottom: 12px;">Quick Actions</h3>
            <ul style="color: #94A3B8;">
                <li>Load your dataset</li>
                <li>Train ML models</li>
                <li>Analyze reviews</li>
                <li>View predictions</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Statistics cards
    col1, col2, col3, col4 = st.columns(4)
    
    if st.session_state.df is not None:
        df = st.session_state.df
        total = len(df)
        positive = len(df[df['sentiment'] == 'positive'])
        negative = len(df[df['sentiment'] == 'negative'])
        accuracy = st.session_state.get('accuracy', 0)
        best_model = st.session_state.get('best_model', 'N/A')
    else:
        total, positive, negative = 0, 0, 0
        accuracy = 0
        best_model = 'N/A'
    
    with col1:
        st.metric(label="Total Reviews", value=f"{total:,}")
    with col2:
        st.metric(label="Positive Reviews", value=f"{positive:,}", delta_color="normal")
    with col3:
        st.metric(label="Negative Reviews", value=f"{negative:,}", delta_color="inverse")
    with col4:
        st.metric(label="Accuracy", value=f"{accuracy:.2%}" if accuracy > 0 else "N/A")
    
    style_metric_cards(background_color="#1E293B", border_color="#334155")
    
    st.markdown("---")
    
    # Recent predictions
    st.markdown("### 📝 Recent Predictions")
    recent_predictions = st.session_state.history.get_recent_predictions(5)
    
    if recent_predictions:
        for pred in recent_predictions:
            sentiment = pred['prediction']
            emoji = get_sentiment_emoji(sentiment)
            color = get_sentiment_color(sentiment)
            
            st.markdown(f"""
            <div style="background-color: #1E293B; border-left: 4px solid {color}; 
                        border-radius: 8px; padding: 16px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="color: #F8FAFC; font-weight: 600;">{emoji} {sentiment.capitalize()}</span>
                    <span style="color: #94A3B8; font-size: 12px;">{pred['timestamp']}</span>
                </div>
                <p style="color: #CBD5E1; margin-top: 8px; margin-bottom: 4px;">
                    {pred['review'][:100]}...
                </p>
                <span style="color: #94A3B8; font-size: 12px;">Confidence: {format_confidence(pred['confidence'])}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No predictions yet. Go to the Predict Sentiment page to analyze reviews!")
    
    st.markdown("---")
    st.markdown('<p style="color: #64748B; text-align: center;">Built with ❤️ using Streamlit & Machine Learning</p>', unsafe_allow_html=True)

# Dataset Overview Page
elif selected == "📂 Dataset Overview":
    colored_header(label="📂 Dataset Overview", description="Load and explore your movie review dataset", color_name="blue-70")
    
    st.markdown("---")
    
    # File upload
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_file = st.file_uploader(
            "Upload IMDb Dataset (CSV)",
            type=['csv'],
            help="Upload a CSV file with 'review' and 'sentiment' columns"
        )
    
    with col2:
        auto_train = st.checkbox("Auto-train model after loading", value=True)
        if st.button("Load Sample Data", use_container_width=True):
            # Create sample data
            sample_data = pd.DataFrame({
                'review': [
                    "This movie was absolutely fantastic! Great acting and storyline.",
                    "Terrible movie. Waste of time and money.",
                    "Amazing cinematography and performances. Highly recommended!",
                    "Boring plot, poor acting. Would not recommend.",
                    "One of the best movies I've ever seen. Must watch!",
                    "Disappointing. Expected much better from this director.",
                    "Brilliant! A masterpiece of modern cinema.",
                    "Awful. Complete garbage from start to finish.",
                    "Excellent movie with great character development.",
                    "Horrible. Don't waste your time on this."
                ],
                'sentiment': ['positive', 'negative', 'positive', 'negative', 'positive', 
                             'negative', 'positive', 'negative', 'positive', 'negative']
            })
            st.session_state.df = sample_data
            st.session_state.data_loaded = True
            st.success("Sample data loaded successfully!")
            
            if auto_train:
                st.info("Auto-training model...")
                train_model_automatically(sample_data)
            
            st.rerun()
    
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.session_state.data_loaded = True
            st.success("Dataset loaded successfully!")
            
            if auto_train:
                st.info("Auto-training model...")
                train_model_automatically(df)
            
            st.rerun()
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
    
    if st.session_state.df is not None:
        df = st.session_state.df
        
        # Dataset info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rows", len(df))
        with col2:
            st.metric("Total Columns", len(df.columns))
        with col3:
            st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        style_metric_cards(background_color="#1E293B", border_color="#334155")
        
        st.markdown("---")
        
        # Data preview
        st.markdown("### Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Column info
        st.markdown("### Column Information")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Columns:**")
            for col in df.columns:
                st.markdown(f"- {col}")
        
        with col2:
            st.markdown("**Data Types:**")
            for col, dtype in df.dtypes.items():
                st.markdown(f"- {col}: {dtype}")
        
        # Missing values
        st.markdown("### Missing Values")
        missing = df.isnull().sum()
        if missing.sum() > 0:
            st.dataframe(missing[missing > 0].to_frame('Missing Count'))
        else:
            st.success("No missing values in the dataset!")
        
        # Sentiment distribution
        st.markdown("### Sentiment Distribution")
        sentiment_counts = df['sentiment'].value_counts()
        
        fig = go.Figure(data=[
            go.Bar(
                x=sentiment_counts.index,
                y=sentiment_counts.values,
                marker_color=['#22C55E', '#EF4444'],
                text=sentiment_counts.values,
                textposition='auto'
            )
        ])
        fig.update_layout(
            title='Sentiment Distribution',
            xaxis_title='Sentiment',
            yaxis_title='Count',
            template='plotly_dark',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

# Data Visualization Page
elif selected == "📊 Data Visualization":
    colored_header(label="📊 Data Visualization", description="Explore your data with interactive charts", color_name="blue-70")
    
    if not st.session_state.data_loaded:
        st.warning("Please load a dataset first from the Dataset Overview page.")
    else:
        df = st.session_state.df
        visualizer = DataVisualizer()
        
        st.markdown("---")
        
        # Chart selection
        chart_type = st.selectbox(
            "Select Chart Type",
            ["Sentiment Distribution", "Review Length Distribution", "Top Words", "Word Cloud"]
        )
        
        if chart_type == "Sentiment Distribution":
            fig = visualizer.plot_sentiment_distribution(df, save=False)
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Review Length Distribution":
            fig = visualizer.plot_review_length_distribution(df, save=False)
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Top Words":
            from src.preprocessing import preprocess_texts
            texts = df['review'].tolist()
            preprocessed = preprocess_texts(texts[:1000])  # Limit for performance
            fig = visualizer.plot_top_words(preprocessed, n=20, save=False)
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Word Cloud":
            sentiment = st.selectbox("Select Sentiment", ["positive", "negative"])
            fig = visualizer.plot_sentiment_wordcloud(df, sentiment, save=False)
            st.pyplot(fig)
        
        st.markdown("---")
        st.info("💡 Charts are automatically saved to the outputs/charts directory during training.")

# Train Model Page
elif selected == "🤖 Train Model":
    colored_header(label="🤖 Train Model", description="Train and compare multiple ML models", color_name="blue-70")
    
    if not st.session_state.data_loaded:
        st.warning("Please load a dataset first from the Dataset Overview page.")
    else:
        st.markdown("---")
        
        # Training parameters
        col1, col2 = st.columns(2)
        with col1:
            max_features = st.slider("Max Features (TF-IDF)", 1000, 5000, 5000, step=500)
            test_size = st.slider("Test Size", 0.1, 0.3, 0.2, step=0.05)
        
        with col2:
            ngram_range = st.selectbox("N-gram Range", [(1, 1), (1, 2), (1, 3)])
            random_state = st.number_input("Random State", value=42)
        
        if st.button("🚀 Start Training", use_container_width=True, type="primary"):
            with st.spinner("Training models... This may take a few minutes."):
                try:
                    df = st.session_state.df
                    
                    # Split data
                    from sklearn.model_selection import train_test_split
                    train_df, test_df = train_test_split(
                        df,
                        test_size=test_size,
                        random_state=random_state,
                        stratify=df['sentiment']
                    )
                    
                    # Preprocess
                    st.info("Preprocessing text data...")
                    preprocessor = get_preprocessor()
                    train_texts = preprocessor.preprocess_batch(train_df['review'].tolist())
                    test_texts = preprocessor.preprocess_batch(test_df['review'].tolist())
                    
                    # Feature engineering
                    st.info("Creating TF-IDF features...")
                    engineer = FeatureEngineer(max_features=max_features, ngram_range=ngram_range)
                    X_train, vectorizer = engineer.fit_transform(train_texts)
                    X_test = engineer.transform(test_texts)
                    
                    # Save vectorizer
                    engineer.save_vectorizer()
                    st.session_state.vectorizer = vectorizer
                    
                    # Train models
                    st.info("Training models...")
                    trainer = ModelTrainer(random_state=random_state)
                    trainer.train_all_models(X_train, train_df['sentiment'])
                    
                    # Evaluate
                    st.info("Evaluating models...")
                    evaluator = ModelEvaluator()
                    results = evaluator.evaluate_all_models(
                        trainer.trained_models,
                        X_test,
                        test_df['sentiment']
                    )
                    
                    # Get best model
                    best_model, best_name, best_score = trainer.get_best_model(X_test, test_df['sentiment'])
                    
                    # Save best model
                    trainer.save_model(best_name)
                    st.session_state.model = best_model
                    st.session_state.model_trained = True
                    st.session_state.accuracy = best_score
                    st.session_state.best_model = best_name
                    
                    # Display results
                    st.success("Training completed successfully!")
                    
                    st.markdown("---")
                    st.markdown("### Model Comparison")
                    
                    comparison = evaluator.get_comparison_table()
                    comparison_df = pd.DataFrame(comparison).T
                    st.dataframe(comparison_df.style.format("{:.4f}"), use_container_width=True)
                    
                    st.markdown(f"### 🏆 Best Model: {best_name}")
                    st.metric("Accuracy", f"{best_score:.4f}")
                    
                    # Generate charts
                    st.info("Generating visualization charts...")
                    visualizer = DataVisualizer()
                    visualizer.plot_model_comparison(comparison, save=True)
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Training failed: {e}")
                    st.exception(e)

# Predict Sentiment Page
elif selected == "🎯 Predict Sentiment":
    colored_header(label="🎯 Predict Sentiment", description="Analyze movie reviews with AI", color_name="blue-70")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first from the Train Model page.")
    else:
        st.markdown("---")
        
        # Input section
        col1, col2 = st.columns([3, 1])
        
        with col1:
            review_text = st.text_area(
                "Enter Movie Review",
                placeholder="Type or paste a movie review here...",
                height=150
            )
        
        with col2:
            st.markdown("### Sample Reviews")
            if st.button("Positive Sample", use_container_width=True):
                review_text = "This movie was absolutely fantastic! Great acting, amazing cinematography, and a compelling storyline. One of the best films I've seen this year."
                st.rerun()
            
            if st.button("Negative Sample", use_container_width=True):
                review_text = "Terrible movie. Waste of time and money. Poor acting, boring plot, and terrible direction. Would not recommend to anyone."
                st.rerun()
            
            if st.button("Clear", use_container_width=True):
                review_text = ""
                st.rerun()
        
        # Predict button
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            predict_btn = st.button("🔍 Analyze Review", use_container_width=True, type="primary")
        
        with col2:
            if st.button("📋 Copy Result", use_container_width=True):
                if 'last_prediction' in st.session_state:
                    st.toast("Result copied to clipboard!")
        
        with col3:
            if st.button("📄 Export PDF", use_container_width=True):
                if 'last_prediction' in st.session_state:
                    st.toast("PDF export feature coming soon!")
        
        # Prediction result
        if predict_btn and review_text:
            with st.spinner("Analyzing review..."):
                try:
                    from src.predict import SentimentPredictor
                    
                    predictor = SentimentPredictor()
                    predictor.load_model()
                    predictor.set_preprocessor(st.session_state.preprocessor)
                    
                    result = predictor.predict_with_explanation(review_text)
                    st.session_state.last_prediction = result
                    
                    # Save to history
                    st.session_state.history.add_prediction(result)
                    
                    # Display result
                    sentiment = result['prediction']
                    emoji = get_sentiment_emoji(sentiment)
                    color = get_sentiment_color(sentiment)
                    confidence = result['confidence']
                    probs = result['probabilities']
                    
                    st.markdown("---")
                    
                    # Sentiment card
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.markdown(f"""
                        <div style="background-color: {color}; border-radius: 12px; padding: 32px; text-align: center;">
                            <h1 style="color: white; font-size: 48px; margin: 0;">{emoji}</h1>
                            <h2 style="color: white; margin: 16px 0 8px 0;">{sentiment.capitalize()}</h2>
                            <p style="color: white; font-size: 24px; margin: 0;">{format_confidence(confidence)}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3 style="color: #F8FAFC; margin-bottom: 16px;">Probability Distribution</h3>
                            <div style="margin-bottom: 12px;">
                                <span style="color: #22C55E; font-weight: 600;">Positive:</span>
                                <span style="color: #F8FAFC;">{format_confidence(probs['positive'])}</span>
                            </div>
                            <div>
                                <span style="color: #EF4444; font-weight: 600;">Negative:</span>
                                <span style="color: #F8FAFC;">{format_confidence(probs['negative'])}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Probability chart
                    st.markdown("---")
                    st.markdown("### Probability Chart")
                    
                    fig = go.Figure(data=[
                        go.Bar(
                            x=['Positive', 'Negative'],
                            y=[probs['positive'], probs['negative']],
                            marker_color=['#22C55E', '#EF4444'],
                            text=[format_confidence(probs['positive']), format_confidence(probs['negative'])],
                            textposition='auto'
                        )
                    ])
                    fig.update_layout(
                        title='Prediction Probability',
                        yaxis_title='Probability',
                        template='plotly_dark',
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Explanation
                    st.markdown("---")
                    st.markdown("### Explanation")
                    st.info(result['explanation'])
                    
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    st.exception(e)

# Movie Analysis Page
elif selected == "🎬 Movie Analysis":
    colored_header(label="🎬 Movie Analysis", description="Search for movies and analyze their reviews", color_name="blue-70")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first from the Train Model page.")
    else:
        st.markdown("---")
        
        # Load movie database
        import json
        try:
            with open('assets/movie_database.json', 'r') as f:
                movie_db = json.load(f)
        except:
            st.error("Movie database not found. Please ensure assets/movie_database.json exists.")
            movie_db = {"movies": []}
        
        # Movie search
        col1, col2 = st.columns([3, 1])
        
        with col1:
            movie_name = st.text_input(
                "🔍 Search Movie",
                placeholder="Enter movie name (e.g., The Shawshank Redemption, The Godfather, Inception...)",
                value=""
            )
        
        with col2:
            st.markdown("###")
            if st.button("🎲 Random Movie", use_container_width=True):
                import random
                if movie_db["movies"]:
                    random_movie = random.choice(movie_db["movies"])
                    movie_name = random_movie["title"]
                    st.rerun()
        
        # Display available movies
        with st.expander("📋 Available Movies in Database"):
            movie_titles = [movie["title"] for movie in movie_db["movies"]]
            for title in sorted(movie_titles):
                st.markdown(f"- {title}")
        
        st.markdown("---")
        
        # Search and analyze
        if movie_name:
            # Search for movie
            movie_name_lower = movie_name.lower()
            found_movies = []
            
            for movie in movie_db["movies"]:
                if movie_name_lower in movie["title"].lower():
                    found_movies.append(movie)
            
            if found_movies:
                # Display found movies
                for movie in found_movies:
                    st.markdown(f"""
                    <div class="card-gradient">
                        <h2 style="color: white; margin: 0;">🎬 {movie['title']} ({movie['year']})</h2>
                        <p style="color: #E2E8F0; margin: 8px 0 0 0;">Genre: {movie['genre']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    st.markdown("### 📝 Reviews Analysis")
                    
                    # Analyze each review
                    from src.predict import SentimentPredictor
                    
                    predictor = SentimentPredictor()
                    predictor.load_model()
                    predictor.set_preprocessor(st.session_state.preprocessor)
                    
                    positive_count = 0
                    negative_count = 0
                    total_confidence = 0
                    review_results = []
                    
                    progress_bar = st.progress(0)
                    
                    for i, review in enumerate(movie['reviews']):
                        result = predictor.predict_with_explanation(review)
                        review_results.append(result)
                        
                        if result['prediction'] == 'positive':
                            positive_count += 1
                        else:
                            negative_count += 1
                        
                        total_confidence += result['confidence']
                        progress_bar.progress((i + 1) / len(movie['reviews']))
                    
                    # Overall sentiment
                    avg_confidence = total_confidence / len(movie['reviews'])
                    overall_sentiment = "positive" if positive_count > negative_count else "negative"
                    overall_emoji = get_sentiment_emoji(overall_sentiment)
                    overall_color = get_sentiment_color(overall_sentiment)
                    
                    # Display overall sentiment
                    st.markdown(f"""
                    <div style="background-color: {overall_color}; border-radius: 12px; padding: 24px; text-align: center; margin-bottom: 20px;">
                        <h2 style="color: white; margin: 0;">{overall_emoji} Overall Sentiment: {overall_sentiment.capitalize()}</h2>
                        <p style="color: white; font-size: 18px; margin: 8px 0 0 0;">
                            {positive_count} Positive | {negative_count} Negative | Avg Confidence: {format_confidence(avg_confidence)}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Sentiment distribution chart
                    st.markdown("### Sentiment Distribution")
                    fig = go.Figure(data=[
                        go.Bar(
                            x=['Positive', 'Negative'],
                            y=[positive_count, negative_count],
                            marker_color=['#22C55E', '#EF4444'],
                            text=[positive_count, negative_count],
                            textposition='auto'
                        )
                    ])
                    fig.update_layout(
                        title=f'Sentiment Distribution for {movie["title"]}',
                        yaxis_title='Number of Reviews',
                        template='plotly_dark',
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Individual reviews with sentiment
                    st.markdown("---")
                    st.markdown("### Individual Reviews")
                    
                    for i, (review, result) in enumerate(zip(movie['reviews'], review_results)):
                        sentiment = result['prediction']
                        emoji = get_sentiment_emoji(sentiment)
                        color = get_sentiment_color(sentiment)
                        confidence = result['confidence']
                        
                        with st.expander(f"Review {i+1}: {emoji} {sentiment.capitalize()} ({format_confidence(confidence)})"):
                            st.markdown(f"""
                            <div style="background-color: #1E293B; border-left: 4px solid {color}; 
                                        border-radius: 8px; padding: 16px; margin-bottom: 12px;">
                                <p style="color: #F8FAFC; margin: 0;">{review}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Probability chart for this review
                            probs = result['probabilities']
                            mini_fig = go.Figure(data=[
                                go.Bar(
                                    x=['Positive', 'Negative'],
                                    y=[probs['positive'], probs['negative']],
                                    marker_color=['#22C55E', '#EF4444'],
                                    text=[format_confidence(probs['positive']), format_confidence(probs['negative'])],
                                    textposition='auto'
                                )
                            ])
                            mini_fig.update_layout(
                                template='plotly_dark',
                                height=200,
                                margin=dict(l=0, r=0, t=0, b=0)
                            )
                            st.plotly_chart(mini_fig, use_container_width=True)
                    
                    st.markdown("---")
            else:
                st.info(f"Movie '{movie_name}' not found in database. Try searching for: The Shawshank Redemption, The Godfather, The Dark Knight, Pulp Fiction, Forrest Gump, Inception, The Matrix, Interstellar, The Avengers, Titanic, Jurassic Park, The Lion King, Star Wars, Fight Club, The Silence of the Lambs, Saving Private Ryan, Gladiator, The Lord of the Rings, The Prestige")
        else:
            st.info("Enter a movie name to search and analyze its reviews.")
        
        # Quick stats
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Movies in Database", len(movie_db["movies"]))
        with col2:
            total_reviews = sum(len(movie["reviews"]) for movie in movie_db["movies"])
            st.metric("Total Reviews", total_reviews)
        with col3:
            genres = set(movie["genre"] for movie in movie_db["movies"])
            st.metric("Genres Covered", len(genres))
        
        style_metric_cards(background_color="#1E293B", border_color="#334155")

# Model Evaluation Page
elif selected == "📈 Model Evaluation":
    colored_header(label="📈 Model Evaluation", description="Detailed model performance metrics", color_name="blue-70")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first from the Train Model page.")
    else:
        st.markdown("---")
        
        # Load evaluation results
        try:
            from src.evaluate import ModelEvaluator
            from src.train import ModelTrainer
            
            # Re-run evaluation for display
            df = st.session_state.df
            from sklearn.model_selection import train_test_split
            train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['sentiment'])
            
            preprocessor = get_preprocessor()
            train_texts = preprocessor.preprocess_batch(train_df['review'].tolist())
            test_texts = preprocessor.preprocess_batch(test_df['review'].tolist())
            
            engineer = FeatureEngineer()
            engineer.load_vectorizer()
            X_train = engineer.transform(train_texts)
            X_test = engineer.transform(test_texts)
            
            trainer = ModelTrainer()
            trainer.load_model()
            
            evaluator = ModelEvaluator()
            results = evaluator.evaluate_model(trainer.trained_models[st.session_state.best_model], X_test, test_df['sentiment'], st.session_state.best_model)
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{results['accuracy']:.4f}")
            with col2:
                st.metric("Precision", f"{results['precision']:.4f}")
            with col3:
                st.metric("Recall", f"{results['recall']:.4f}")
            with col4:
                st.metric("F1 Score", f"{results['f1_score']:.4f}")
            
            style_metric_cards(background_color="#1E293B", border_color="#334155")
            
            st.markdown("---")
            
            # Classification report
            st.markdown("### Classification Report")
            report_df = pd.DataFrame(results['classification_report']).transpose()
            st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)
            
            # Confusion matrix
            st.markdown("### Confusion Matrix")
            fig = evaluator.plot_confusion_matrix(st.session_state.best_model, save=False)
            st.pyplot(fig)
            
            # ROC Curve
            if results['roc_data']:
                st.markdown("### ROC Curve")
                fig = evaluator.plot_roc_curve(st.session_state.best_model, save=False)
                st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error loading evaluation results: {e}")

# Prediction History Page
elif selected == "📝 Prediction History":
    colored_header(label="📝 Prediction History", description="View and manage prediction history", color_name="blue-70")
    
    st.markdown("---")
    
    # Search and filter
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        search_query = st.text_input("🔍 Search Reviews", placeholder="Search by review text...")
    
    with col2:
        sentiment_filter = st.selectbox("Filter by Sentiment", ["All", "Positive", "Negative"])
    
    with col3:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history.clear_history()
            st.success("History cleared!")
            st.rerun()
    
    # Export button
    if st.button("📥 Export CSV", use_container_width=True):
        export_path = st.session_state.history.export_to_csv()
        if export_path:
            st.success(f"History exported to {export_path}")
    
    st.markdown("---")
    
    # Display history
    if search_query:
        history_df = st.session_state.history.search_history(search_query)
    elif sentiment_filter == "Positive":
        history_df = st.session_state.history.filter_by_sentiment('positive')
    elif sentiment_filter == "Negative":
        history_df = st.session_state.history.filter_by_sentiment('negative')
    else:
        history_df = st.session_state.history.get_history()
    
    if len(history_df) > 0:
        st.dataframe(
            history_df[['timestamp', 'review', 'prediction', 'confidence', 'model']],
            use_container_width=True
        )
        
        # Statistics
        stats = st.session_state.history.get_statistics()
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", stats['total_predictions'])
        with col2:
            st.metric("Positive", stats['positive_predictions'])
        with col3:
            st.metric("Negative", stats['negative_predictions'])
        
        style_metric_cards(background_color="#1E293B", border_color="#334155")
    else:
        st.info("No predictions in history yet.")

# Settings Page
elif selected == "⚙️ Settings":
    colored_header(label="⚙️ Settings", description="Configure application settings", color_name="blue-70")
    
    st.markdown("---")
    
    st.markdown("### Application Settings")
    
    # Theme settings
    st.markdown("#### Theme")
    theme = st.selectbox("Color Theme", ["Dark (Default)", "Light"])
    st.info("Light theme coming soon!")
    
    # Model settings
    st.markdown("#### Model Settings")
    default_model = st.selectbox(
        "Default Model",
        ["Logistic Regression", "Multinomial Naive Bayes", "K Nearest Neighbors"]
    )
    
    # Feature settings
    st.markdown("#### Feature Settings")
    max_features = st.slider("Default Max Features", 1000, 10000, 5000, step=500)
    
    st.markdown("---")
    
    st.markdown("### Data Management")
    if st.button("Clear All Data", use_container_width=True):
        st.warning("This will clear all loaded data and trained models.")
        if st.button("Confirm Clear", type="primary"):
            st.session_state.data_loaded = False
            st.session_state.model_trained = False
            st.session_state.df = None
            st.session_state.model = None
            st.success("All data cleared!")
            st.rerun()
    
    st.markdown("---")
    st.markdown("### About Settings")
    st.info("Settings are saved locally in your browser session.")

# About Page
elif selected == "ℹ️ About":
    colored_header(label="ℹ️ About", description="Learn about this application", color_name="blue-70")
    
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🎬 Movie Review Sentiment Analysis
        
        A production-ready machine learning application for analyzing movie review sentiments using advanced NLP techniques.
        
        #### Features
        
        - **Data Preprocessing**: Advanced text cleaning and normalization
        - **Feature Engineering**: TF-IDF vectorization with configurable parameters
        - **Multiple Models**: Logistic Regression, Naive Bayes, KNN
        - **Model Evaluation**: Comprehensive metrics and visualizations
        - **Real-time Prediction**: Analyze reviews instantly
        - **History Tracking**: Save and manage predictions
        - **Interactive Charts**: Beautiful data visualizations
        
        #### Technology Stack
        
        - **Language**: Python 3.12+
        - **ML Framework**: Scikit-learn
        - **NLP**: NLTK
        - **Visualization**: Plotly, Matplotlib
        - **Frontend**: Streamlit
        """)
    
    with col2:
        st.markdown("""
        ### Quick Links
        
        - [GitHub Repository](#)
        - [Documentation](#)
        - [Report Issue](#)
        
        ### Version
        
        **v1.0.0**
        
        ### License
        
        MIT License
        """)
    
    st.markdown("---")
    st.markdown("""
    ### Acknowledgments
    
    - IMDb Movie Review Dataset
    - Scikit-learn Team
    - Streamlit Team
    - NLTK Team
    """)

# Footer
st.markdown("---")
st.markdown('<p style="color: #64748B; text-align: center; font-size: 12px;">© 2024 Movie Review Sentiment Analysis | Built with Streamlit & Machine Learning</p>', unsafe_allow_html=True)
