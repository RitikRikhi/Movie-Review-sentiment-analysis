"""
Data Loader Module
Handles loading and initial processing of the IMDb movie review dataset.
"""

import pandas as pd
import os
from typing import Tuple, Optional
import logging

from .logger import setup_logger

logger = setup_logger(__name__)


class DataLoader:
    """Class to handle dataset loading operations."""
    
    def __init__(self, dataset_path: str = "dataset/imdb.csv"):
        """
        Initialize DataLoader.
        
        Args:
            dataset_path: Path to the dataset file
        """
        self.dataset_path = dataset_path
        self.data: Optional[pd.DataFrame] = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load the IMDb dataset from CSV file.
        
        Returns:
            DataFrame containing the dataset
            
        Raises:
            FileNotFoundError: If dataset file doesn't exist
            Exception: For other loading errors
        """
        try:
            if not os.path.exists(self.dataset_path):
                raise FileNotFoundError(
                    f"Dataset not found at {self.dataset_path}. "
                    "Please place imdb.csv in the dataset/ directory."
                )
            
            logger.info(f"Loading dataset from {self.dataset_path}")
            self.data = pd.read_csv(self.dataset_path)
            
            # Validate required columns
            required_columns = ['review', 'sentiment']
            if not all(col in self.data.columns for col in required_columns):
                raise ValueError(
                    f"Dataset must contain columns: {required_columns}. "
                    f"Found columns: {self.data.columns.tolist()}"
                )
            
            logger.info(f"Dataset loaded successfully with {len(self.data)} rows")
            return self.data
            
        except FileNotFoundError as e:
            logger.error(f"Dataset file not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    def get_data_info(self) -> dict:
        """
        Get information about the loaded dataset.
        
        Returns:
            Dictionary containing dataset information
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        info = {
            'total_rows': len(self.data),
            'total_columns': len(self.data.columns),
            'columns': self.data.columns.tolist(),
            'memory_usage': self.data.memory_usage(deep=True).sum() / 1024**2,  # MB
            'sentiment_distribution': self.data['sentiment'].value_counts().to_dict(),
            'missing_values': self.data.isnull().sum().to_dict()
        }
        
        return info
    
    def split_data(
        self,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into training and testing sets.
        
        Args:
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (train_df, test_df)
        """
        from sklearn.model_selection import train_test_split
        
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        logger.info(f"Splitting data with test_size={test_size}")
        train_df, test_df = train_test_split(
            self.data,
            test_size=test_size,
            random_state=random_state,
            stratify=self.data['sentiment']
        )
        
        logger.info(f"Train set: {len(train_df)} rows, Test set: {len(test_df)} rows")
        return train_df, test_df
    
    def save_sample_data(self, output_path: str = "dataset/sample_data.csv", n: int = 100):
        """
        Save a sample of the dataset for testing purposes.
        
        Args:
            output_path: Path to save the sample
            n: Number of rows to sample
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        sample = self.data.sample(n=min(n, len(self.data)), random_state=42)
        sample.to_csv(output_path, index=False)
        logger.info(f"Sample data saved to {output_path}")


def load_dataset(dataset_path: str = "dataset/imdb.csv") -> pd.DataFrame:
    """
    Convenience function to load the dataset.
    
    Args:
        dataset_path: Path to the dataset file
        
    Returns:
        DataFrame containing the dataset
    """
    loader = DataLoader(dataset_path)
    return loader.load_data()
