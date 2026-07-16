"""
Utility Functions Module
Contains helper functions used across the application.
"""

import os
import json
from typing import Any, Dict, List
import logging

from .logger import setup_logger

logger = setup_logger(__name__)


def ensure_directory(path: str):
    """
    Ensure a directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    """
    os.makedirs(path, exist_ok=True)


def save_json(data: Dict[str, Any], path: str):
    """
    Save data to JSON file.
    
    Args:
        data: Dictionary to save
        path: Path to save the file
    """
    ensure_directory(os.path.dirname(path))
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    logger.info(f"JSON data saved to {path}")


def load_json(path: str) -> Dict[str, Any]:
    """
    Load data from JSON file.
    
    Args:
        path: Path to the JSON file
        
    Returns:
        Dictionary with loaded data
        
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found at {path}")
    
    with open(path, 'r') as f:
        data = json.load(f)
    
    logger.info(f"JSON data loaded from {path}")
    return data


def truncate_text(text: str, max_length: int = 100) -> str:
    """
    Truncate text to a maximum length.
    
    Args:
        text: Input text
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def format_confidence(confidence: float) -> str:
    """
    Format confidence as percentage.
    
    Args:
        confidence: Confidence value (0-1)
        
    Returns:
        Formatted percentage string
    """
    return f"{confidence * 100:.2f}%"


def format_number(number: float, decimals: int = 2) -> str:
    """
    Format a number with specified decimal places.
    
    Args:
        number: Number to format
        decimals: Number of decimal places
        
    Returns:
        Formatted number string
    """
    return f"{number:.{decimals}f}"


def get_file_size(path: str) -> str:
    """
    Get human-readable file size.
    
    Args:
        path: Path to the file
        
    Returns:
        Human-readable size string
    """
    if not os.path.exists(path):
        return "File not found"
    
    size_bytes = os.path.getsize(path)
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.2f} TB"


def validate_sentiment(sentiment: str) -> bool:
    """
    Validate sentiment value.
    
    Args:
        sentiment: Sentiment to validate
        
    Returns:
        True if valid, False otherwise
    """
    return sentiment.lower() in ['positive', 'negative']


def get_sentiment_emoji(sentiment: str) -> str:
    """
    Get emoji for sentiment.
    
    Args:
        sentiment: Sentiment value
        
    Returns:
        Emoji string
    """
    if sentiment.lower() == 'positive':
        return "😊"
    elif sentiment.lower() == 'negative':
        return "😞"
    else:
        return "❓"


def get_sentiment_color(sentiment: str) -> str:
    """
    Get color for sentiment.
    
    Args:
        sentiment: Sentiment value
        
    Returns:
        Color hex code
    """
    if sentiment.lower() == 'positive':
        return "#22C55E"
    elif sentiment.lower() == 'negative':
        return "#EF4444"
    else:
        return "#6B7280"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers.
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if division fails
        
    Returns:
        Division result or default
    """
    try:
        return numerator / denominator if denominator != 0 else default
    except:
        return default


def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split a list into chunks.
    
    Args:
        items: List to chunk
        chunk_size: Size of each chunk
        
    Returns:
        List of chunks
    """
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def merge_dicts(*dicts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge multiple dictionaries.
    
    Args:
        *dicts: Dictionaries to merge
        
    Returns:
        Merged dictionary
    """
    result = {}
    for d in dicts:
        result.update(d)
    return result
