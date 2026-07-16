"""
Prediction Module
Handles making predictions on new text data.
"""

import numpy as np
from typing import Dict, Any, Tuple
import logging
import joblib
import os

from .logger import setup_logger

logger = setup_logger(__name__)


class SentimentPredictor:
    """Class to handle sentiment prediction operations."""
    
    def __init__(self, model_path: str = "models/sentiment_model.pkl"):
        """
        Initialize SentimentPredictor.
        
        Args:
            model_path: Path to the saved model
        """
        self.model_path = model_path
        self.model = None
        self.model_name = None
        self.vectorizer = None
        self.preprocessor = None
        logger.info("SentimentPredictor initialized")
    
    def load_model(self, model_path: str = None):
        """
        Load the trained model and vectorizer.
        
        Args:
            model_path: Path to the model file
            
        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        if model_path:
            self.model_path = model_path
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        # Load model
        model_data = joblib.load(self.model_path)
        self.model = model_data['model']
        self.model_name = model_data['model_name']
        
        # Load vectorizer
        vectorizer_path = "models/tfidf.pkl"
        if os.path.exists(vectorizer_path):
            self.vectorizer = joblib.load(vectorizer_path)
        
        logger.info(f"Model '{self.model_name}' loaded successfully")
    
    def set_preprocessor(self, preprocessor):
        """
        Set the text preprocessor.
        
        Args:
            preprocessor: Preprocessor instance
        """
        self.preprocessor = preprocessor
        logger.info("Preprocessor set")
    
    def predict_single(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if self.preprocessor is None:
            raise ValueError("Preprocessor not set. Call set_preprocessor() first.")
        
        logger.info("Processing prediction...")
        
        # Preprocess
        cleaned_text = self.preprocessor.preprocess(text)
        
        # Vectorize
        if self.vectorizer:
            features = self.vectorizer.transform([cleaned_text])
        else:
            raise ValueError("Vectorizer not loaded")
        
        # Predict
        prediction = self.model.predict(features)[0]
        
        # Get probability
        try:
            probabilities = self.model.predict_proba(features)[0]
            confidence = max(probabilities)
            prob_dict = {
                'positive': probabilities[1] if len(probabilities) > 1 else 0,
                'negative': probabilities[0] if len(probabilities) > 1 else 0
            }
        except:
            confidence = 0.5
            prob_dict = {'positive': 0.5, 'negative': 0.5}
        
        result = {
            'text': text,
            'prediction': prediction,
            'confidence': float(confidence),
            'probabilities': prob_dict,
            'model': self.model_name
        }
        
        logger.info(f"Prediction: {prediction} (confidence: {confidence:.4f})")
        return result
    
    def predict_batch(self, texts: list) -> list:
        """
        Predict sentiment for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if self.preprocessor is None:
            raise ValueError("Preprocessor not set. Call set_preprocessor() first.")
        
        logger.info(f"Processing batch prediction for {len(texts)} texts...")
        
        results = []
        for text in texts:
            result = self.predict_single(text)
            results.append(result)
        
        logger.info("Batch prediction completed")
        return results
    
    def get_explanation(self, text: str, prediction: str) -> str:
        """
        Generate a simple explanation for the prediction.
        
        Args:
            text: Input text
            prediction: Predicted sentiment
            
        Returns:
            Explanation string
        """
        if prediction == 'positive':
            return "The review contains mostly positive language and sentiment indicators."
        else:
            return "The review contains mostly negative language and sentiment indicators."
    
    def predict_with_explanation(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment with explanation.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with prediction and explanation
        """
        result = self.predict_single(text)
        result['explanation'] = self.get_explanation(text, result['prediction'])
        return result


def predict_sentiment(text: str, model_path: str = "models/sentiment_model.pkl") -> Dict[str, Any]:
    """
    Convenience function to predict sentiment for a single text.
    
    Args:
        text: Input text
        model_path: Path to the model
        
    Returns:
        Dictionary with prediction results
    """
    from .preprocessing import get_preprocessor
    
    predictor = SentimentPredictor(model_path)
    predictor.load_model()
    predictor.set_preprocessor(get_preprocessor())
    
    return predictor.predict_with_explanation(text)
