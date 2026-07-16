"""
Feature Engineering Module
Handles TF-IDF vectorization and feature extraction.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Tuple, Optional
import joblib
import os
import logging

from .logger import setup_logger

logger = setup_logger(__name__)


class FeatureEngineer:
    """Class to handle feature engineering operations."""
    
    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_df: float = 0.95
    ):
        """
        Initialize FeatureEngineer with TF-IDF parameters.
        
        Args:
            max_features: Maximum number of features
            ngram_range: Range of n-grams to consider
            min_df: Minimum document frequency
            max_df: Maximum document frequency
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer: Optional[TfidfVectorizer] = None
        logger.info(f"FeatureEngineer initialized with max_features={max_features}")
    
    def fit_transform(self, texts: list) -> Tuple:
        """
        Fit TF-IDF vectorizer and transform texts.
        
        Args:
            texts: List of preprocessed texts
            
        Returns:
            Tuple of (features, vectorizer)
        """
        logger.info("Fitting TF-IDF vectorizer...")
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words='english'
        )
        
        features = self.vectorizer.fit_transform(texts)
        logger.info(f"TF-IDF fitted with {features.shape[1]} features")
        
        return features, self.vectorizer
    
    def transform(self, texts: list) -> Tuple:
        """
        Transform texts using fitted vectorizer.
        
        Args:
            texts: List of preprocessed texts
            
        Returns:
            Transformed features
            
        Raises:
            ValueError: If vectorizer is not fitted
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit_transform() first.")
        
        logger.info("Transforming texts with fitted vectorizer...")
        features = self.vectorizer.transform(texts)
        return features
    
    def save_vectorizer(self, path: str = "models/tfidf.pkl"):
        """
        Save the fitted vectorizer to disk.
        
        Args:
            path: Path to save the vectorizer
            
        Raises:
            ValueError: If vectorizer is not fitted
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Cannot save.")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.vectorizer, path)
        logger.info(f"Vectorizer saved to {path}")
    
    def load_vectorizer(self, path: str = "models/tfidf.pkl"):
        """
        Load a fitted vectorizer from disk.
        
        Args:
            path: Path to load the vectorizer from
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Vectorizer file not found at {path}")
        
        self.vectorizer = joblib.load(path)
        logger.info(f"Vectorizer loaded from {path}")
    
    def get_feature_names(self) -> list:
        """
        Get feature names from the vectorizer.
        
        Returns:
            List of feature names
            
        Raises:
            ValueError: If vectorizer is not fitted
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted.")
        
        return self.vectorizer.get_feature_names_out().tolist()
    
    def get_feature_importance(self, features, top_n: int = 20) -> list:
        """
        Get top features by importance (mean TF-IDF score).
        
        Args:
            features: TF-IDF feature matrix
            top_n: Number of top features to return
            
        Returns:
            List of (feature_name, importance) tuples
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted.")
        
        feature_names = self.get_feature_names()
        mean_scores = features.mean(axis=0).A1
        
        importance = list(zip(feature_names, mean_scores))
        importance.sort(key=lambda x: x[1], reverse=True)
        
        return importance[:top_n]


def create_features(
    train_texts: list,
    test_texts: list,
    max_features: int = 5000
) -> Tuple:
    """
    Convenience function to create features for train and test sets.
    
    Args:
        train_texts: Training texts
        test_texts: Test texts
        max_features: Maximum number of features
        
    Returns:
        Tuple of (train_features, test_features, vectorizer)
    """
    engineer = FeatureEngineer(max_features=max_features)
    train_features, vectorizer = engineer.fit_transform(train_texts)
    test_features = engineer.transform(test_texts)
    
    return train_features, test_features, vectorizer
