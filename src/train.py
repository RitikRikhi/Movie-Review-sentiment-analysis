"""
Model Training Module
Handles training multiple ML models and selecting the best one.
"""

import time
import os
import joblib
from typing import Dict, Any, Tuple
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

from .logger import setup_logger

logger = setup_logger(__name__)


class ModelTrainer:
    """Class to handle model training operations."""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize ModelTrainer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}
        self.training_times = {}
        logger.info("ModelTrainer initialized")
    
    def define_models(self) -> Dict[str, Any]:
        """
        Define the models to train.
        
        Returns:
            Dictionary of model instances
        """
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                n_jobs=-1
            ),
            'Multinomial Naive Bayes': MultinomialNB(),
            'K Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5,
                n_jobs=-1
            )
        }
        
        logger.info(f"Defined {len(self.models)} models for training")
        return self.models
    
    def train_model(
        self,
        model_name: str,
        X_train,
        y_train
    ) -> Tuple[Any, float]:
        """
        Train a single model.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Tuple of (trained_model, training_time)
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not defined")
        
        model = self.models[model_name]
        logger.info(f"Training {model_name}...")
        
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        self.trained_models[model_name] = model
        self.training_times[model_name] = training_time
        
        logger.info(f"{model_name} trained in {training_time:.2f} seconds")
        return model, training_time
    
    def train_all_models(
        self,
        X_train,
        y_train
    ) -> Dict[str, Any]:
        """
        Train all defined models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Dictionary of trained models
        """
        if not self.models:
            self.define_models()
        
        logger.info(f"Training {len(self.models)} models...")
        
        for model_name in self.models.keys():
            self.train_model(model_name, X_train, y_train)
        
        logger.info("All models trained successfully")
        return self.trained_models
    
    def cross_validate(
        self,
        model_name: str,
        X_train,
        y_train,
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Perform cross-validation on a model.
        
        Args:
            model_name: Name of the model
            X_train: Training features
            y_train: Training labels
            cv: Number of cross-validation folds
            
        Returns:
            Dictionary of CV scores
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained")
        
        model = self.trained_models[model_name]
        logger.info(f"Performing {cv}-fold cross-validation on {model_name}...")
        
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1
        )
        
        cv_results = {
            'mean_accuracy': scores.mean(),
            'std_accuracy': scores.std(),
            'scores': scores.tolist()
        }
        
        logger.info(f"CV Mean Accuracy: {cv_results['mean_accuracy']:.4f} (+/- {cv_results['std_accuracy']:.4f})")
        return cv_results
    
    def save_model(
        self,
        model_name: str,
        path: str = "models/sentiment_model.pkl"
    ):
        """
        Save a trained model to disk.
        
        Args:
            model_name: Name of the model to save
            path: Path to save the model
            
        Raises:
            ValueError: If model is not trained
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        model_data = {
            'model': self.trained_models[model_name],
            'model_name': model_name,
            'training_time': self.training_times[model_name]
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Model '{model_name}' saved to {path}")
    
    def load_model(self, path: str = "models/sentiment_model.pkl") -> Tuple[Any, str, float]:
        """
        Load a trained model from disk.
        
        Args:
            path: Path to load the model from
            
        Returns:
            Tuple of (model, model_name, training_time)
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at {path}")
        
        model_data = joblib.load(path)
        model = model_data['model']
        model_name = model_data['model_name']
        training_time = model_data['training_time']
        
        self.trained_models[model_name] = model
        logger.info(f"Model '{model_name}' loaded from {path}")
        
        return model, model_name, training_time
    
    def get_best_model(
        self,
        X_test,
        y_test
    ) -> Tuple[Any, str, float]:
        """
        Get the best performing model based on test accuracy.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Tuple of (best_model, model_name, accuracy)
        """
        if not self.trained_models:
            raise ValueError("No models trained")
        
        best_model = None
        best_name = None
        best_score = 0
        
        logger.info("Evaluating models to find best performer...")
        
        for name, model in self.trained_models.items():
            score = model.score(X_test, y_test)
            logger.info(f"{name}: {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_model = model
                best_name = name
        
        logger.info(f"Best model: {best_name} with accuracy {best_score:.4f}")
        return best_model, best_name, best_score


def train_models(X_train, y_train, X_test, y_test) -> Tuple[Any, str, Dict]:
    """
    Convenience function to train all models and get the best one.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Tuple of (best_model, best_model_name, training_results)
    """
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train)
    
    best_model, best_name, best_score = trainer.get_best_model(X_test, y_test)
    
    training_results = {
        'trained_models': trainer.trained_models,
        'training_times': trainer.training_times,
        'best_model': best_name,
        'best_accuracy': best_score
    }
    
    return best_model, best_name, training_results
