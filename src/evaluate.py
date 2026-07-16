"""
Model Evaluation Module
Handles comprehensive model evaluation and metrics calculation.
"""

import time
import numpy as np
from typing import Dict, Any, Tuple
import logging
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
import matplotlib.pyplot as plt
import seaborn as sns

from .logger import setup_logger

logger = setup_logger(__name__)


class ModelEvaluator:
    """Class to handle model evaluation operations."""
    
    def __init__(self):
        """Initialize ModelEvaluator."""
        self.evaluation_results = {}
        logger.info("ModelEvaluator initialized")
    
    def evaluate_model(
        self,
        model,
        X_test,
        y_test,
        model_name: str
    ) -> Dict[str, Any]:
        """
        Evaluate a single model with comprehensive metrics.
        
        Args:
            model: Trained model instance
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Prediction time
        start_time = time.time()
        y_pred = model.predict(X_test)
        prediction_time = time.time() - start_time
        
        # Get probabilities if available
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except:
            y_proba = None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, pos_label='positive')
        recall = recall_score(y_test, y_pred, pos_label='positive')
        f1 = f1_score(y_test, y_pred, pos_label='positive')
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # ROC curve if probabilities available
        roc_data = None
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(
                (y_test == 'positive').astype(int),
                y_proba
            )
            roc_auc = auc(fpr, tpr)
            roc_data = {
                'fpr': fpr,
                'tpr': tpr,
                'auc': roc_auc
            }
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'prediction_time': prediction_time,
            'roc_data': roc_data,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        self.evaluation_results[model_name] = results
        logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        return results
    
    def evaluate_all_models(
        self,
        models: Dict[str, Any],
        X_test,
        y_test
    ) -> Dict[str, Dict[str, Any]]:
        """
        Evaluate all trained models.
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation results for all models
        """
        logger.info(f"Evaluating {len(models)} models...")
        
        for model_name, model in models.items():
            self.evaluate_model(model, X_test, y_test, model_name)
        
        logger.info("All models evaluated")
        return self.evaluation_results
    
    def get_comparison_table(self) -> Dict[str, Dict[str, float]]:
        """
        Create a comparison table of all evaluated models.
        
        Returns:
            Dictionary with model comparison metrics
        """
        comparison = {}
        
        for model_name, results in self.evaluation_results.items():
            comparison[model_name] = {
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1 Score': results['f1_score'],
                'Prediction Time (s)': results['prediction_time']
            }
            
            if results['roc_data']:
                comparison[model_name]['ROC AUC'] = results['roc_data']['auc']
        
        return comparison
    
    def get_best_model_by_metric(self, metric: str = 'accuracy') -> Tuple[str, float]:
        """
        Get the best model based on a specific metric.
        
        Args:
            metric: Metric to compare ('accuracy', 'precision', 'recall', 'f1_score')
            
        Returns:
            Tuple of (model_name, metric_value)
        """
        if not self.evaluation_results:
            raise ValueError("No evaluation results available")
        
        best_model = None
        best_value = 0
        
        for model_name, results in self.evaluation_results.items():
            value = results.get(metric, 0)
            if value > best_value:
                best_value = value
                best_model = model_name
        
        return best_model, best_value
    
    def plot_confusion_matrix(
        self,
        model_name: str,
        save_path: str = None
    ) -> plt.Figure:
        """
        Plot confusion matrix for a model.
        
        Args:
            model_name: Name of the model
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        if model_name not in self.evaluation_results:
            raise ValueError(f"No evaluation results for {model_name}")
        
        cm = self.evaluation_results[model_name]['confusion_matrix']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=ax,
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive']
        )
        ax.set_title(f'Confusion Matrix - {model_name}')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_roc_curve(
        self,
        model_name: str,
        save_path: str = None
    ) -> plt.Figure:
        """
        Plot ROC curve for a model.
        
        Args:
            model_name: Name of the model
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        if model_name not in self.evaluation_results:
            raise ValueError(f"No evaluation results for {model_name}")
        
        roc_data = self.evaluation_results[model_name]['roc_data']
        
        if roc_data is None:
            raise ValueError(f"ROC data not available for {model_name}")
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(
            roc_data['fpr'],
            roc_data['tpr'],
            label=f'ROC (AUC = {roc_data["auc"]:.4f})'
        )
        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - {model_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        return fig


def evaluate_model(model, X_test, y_test, model_name: str) -> Dict[str, Any]:
    """
    Convenience function to evaluate a single model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model
        
    Returns:
        Dictionary of evaluation metrics
    """
    evaluator = ModelEvaluator()
    return evaluator.evaluate_model(model, X_test, y_test, model_name)
