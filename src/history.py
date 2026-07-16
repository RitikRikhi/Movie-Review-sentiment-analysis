"""
Prediction History Module
Handles storing and managing prediction history.
"""

import pandas as pd
import os
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging

from .logger import setup_logger

logger = setup_logger(__name__)


class PredictionHistory:
    """Class to handle prediction history operations."""
    
    def __init__(self, history_path: str = "outputs/prediction_history.csv"):
        """
        Initialize PredictionHistory.
        
        Args:
            history_path: Path to the history CSV file
        """
        self.history_path = history_path
        self.history_df: Optional[pd.DataFrame] = None
        self._load_history()
        logger.info(f"PredictionHistory initialized. Path: {history_path}")
    
    def _load_history(self):
        """Load history from CSV file if it exists."""
        if os.path.exists(self.history_path):
            try:
                self.history_df = pd.read_csv(self.history_path)
                logger.info(f"Loaded {len(self.history_df)} predictions from history")
            except Exception as e:
                logger.error(f"Error loading history: {e}")
                self.history_df = self._create_empty_dataframe()
        else:
            self.history_df = self._create_empty_dataframe()
    
    def _create_empty_dataframe(self) -> pd.DataFrame:
        """Create an empty history dataframe."""
        return pd.DataFrame(columns=[
            'timestamp',
            'review',
            'prediction',
            'confidence',
            'positive_probability',
            'negative_probability',
            'model'
        ])
    
    def _save_history(self):
        """Save history to CSV file."""
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
        self.history_df.to_csv(self.history_path, index=False)
        logger.info("History saved to disk")
    
    def add_prediction(self, prediction_data: Dict[str, Any]):
        """
        Add a prediction to history.
        
        Args:
            prediction_data: Dictionary with prediction results
        """
        new_entry = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'review': prediction_data.get('text', ''),
            'prediction': prediction_data.get('prediction', ''),
            'confidence': prediction_data.get('confidence', 0.0),
            'positive_probability': prediction_data.get('probabilities', {}).get('positive', 0.0),
            'negative_probability': prediction_data.get('probabilities', {}).get('negative', 0.0),
            'model': prediction_data.get('model', '')
        }
        
        self.history_df = pd.concat([
            self.history_df,
            pd.DataFrame([new_entry])
        ], ignore_index=True)
        
        self._save_history()
        logger.info("Prediction added to history")
    
    def get_history(self, limit: int = 100) -> pd.DataFrame:
        """
        Get prediction history.
        
        Args:
            limit: Maximum number of entries to return
            
        Returns:
            DataFrame with history
        """
        if self.history_df is None or len(self.history_df) == 0:
            return self._create_empty_dataframe()
        
        return self.history_df.tail(limit).iloc[::-1]
    
    def search_history(self, query: str) -> pd.DataFrame:
        """
        Search history by review text.
        
        Args:
            query: Search query
            
        Returns:
            DataFrame with matching entries
        """
        if self.history_df is None or len(self.history_df) == 0:
            return self._create_empty_dataframe()
        
        mask = self.history_df['review'].str.contains(
            query,
            case=False,
            na=False
        )
        return self.history_df[mask].iloc[::-1]
    
    def filter_by_sentiment(self, sentiment: str) -> pd.DataFrame:
        """
        Filter history by sentiment.
        
        Args:
            sentiment: Sentiment to filter by
            
        Returns:
            DataFrame with filtered entries
        """
        if self.history_df is None or len(self.history_df) == 0:
            return self._create_empty_dataframe()
        
        return self.history_df[
            self.history_df['prediction'] == sentiment
        ].iloc[::-1]
    
    def delete_prediction(self, index: int):
        """
        Delete a prediction by index.
        
        Args:
            index: Index of the prediction to delete
        """
        if self.history_df is None or len(self.history_df) == 0:
            return
        
        if index < len(self.history_df):
            self.history_df = self.history_df.drop(index).reset_index(drop=True)
            self._save_history()
            logger.info(f"Prediction at index {index} deleted")
    
    def clear_history(self):
        """Clear all prediction history."""
        self.history_df = self._create_empty_dataframe()
        self._save_history()
        logger.info("History cleared")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about prediction history.
        
        Returns:
            Dictionary with statistics
        """
        if self.history_df is None or len(self.history_df) == 0:
            return {
                'total_predictions': 0,
                'positive_predictions': 0,
                'negative_predictions': 0,
                'average_confidence': 0.0
            }
        
        return {
            'total_predictions': len(self.history_df),
            'positive_predictions': len(self.history_df[self.history_df['prediction'] == 'positive']),
            'negative_predictions': len(self.history_df[self.history_df['prediction'] == 'negative']),
            'average_confidence': self.history_df['confidence'].mean()
        }
    
    def export_to_csv(self, output_path: str = None) -> str:
        """
        Export history to CSV.
        
        Args:
            output_path: Path to save the CSV
            
        Returns:
            Path to the exported file
        """
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f"outputs/prediction_history_export_{timestamp}.csv"
        
        if self.history_df is not None and len(self.history_df) > 0:
            self.history_df.to_csv(output_path, index=False)
            logger.info(f"History exported to {output_path}")
            return output_path
        else:
            logger.warning("No history to export")
            return None
    
    def get_recent_predictions(self, n: int = 5) -> List[Dict[str, Any]]:
        """
        Get recent predictions.
        
        Args:
            n: Number of recent predictions to return
            
        Returns:
            List of recent prediction dictionaries
        """
        if self.history_df is None or len(self.history_df) == 0:
            return []
        
        recent = self.history_df.tail(n).iloc[::-1]
        return recent.to_dict('records')


def get_prediction_history() -> PredictionHistory:
    """
    Convenience function to get the prediction history instance.
    
    Returns:
        PredictionHistory instance
    """
    return PredictionHistory()
