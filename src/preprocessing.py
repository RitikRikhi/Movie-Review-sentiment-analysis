"""
Text Preprocessing Module
Handles all text cleaning and preprocessing operations.
"""

import re
import string
from typing import List
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from bs4 import BeautifulSoup
import logging

from .logger import setup_logger

logger = setup_logger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    logger.info("Downloading required NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt_tab', quiet=True)


class TextPreprocessor:
    """Class to handle text preprocessing operations."""
    
    def __init__(self):
        """Initialize the TextPreprocessor with required NLTK resources."""
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        logger.info("TextPreprocessor initialized")
    
    def clean_text(self, text: str) -> str:
        """
        Apply all preprocessing steps to a single text.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Apply preprocessing steps
        text = self.to_lowercase(text)
        text = self.remove_html_tags(text)
        text = self.remove_urls(text)
        text = self.remove_emojis(text)
        text = self.remove_numbers(text)
        text = self.remove_punctuation(text)
        text = self.remove_special_characters(text)
        text = self.remove_extra_spaces(text)
        
        return text
    
    def to_lowercase(self, text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()
    
    def remove_html_tags(self, text: str) -> str:
        """Remove HTML tags from text."""
        soup = BeautifulSoup(text, 'html.parser')
        return soup.get_text()
    
    def remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        url_pattern = re.compile(r'http\S+|www\S+|https\S+')
        return url_pattern.sub('', text)
    
    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation from text."""
        return text.translate(str.maketrans('', '', string.punctuation))
    
    def remove_numbers(self, text: str) -> str:
        """Remove numbers from text."""
        return re.sub(r'\d+', '', text)
    
    def remove_emojis(self, text: str) -> str:
        """Remove emojis from text."""
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )
        return emoji_pattern.sub('', text)
    
    def remove_special_characters(self, text: str) -> str:
        """Remove special characters, keeping only letters and spaces."""
        return re.sub(r'[^a-zA-Z\s]', '', text)
    
    def remove_extra_spaces(self, text: str) -> str:
        """Remove extra whitespace."""
        return ' '.join(text.split())
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of tokens without stopwords
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens to their base form.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text: str) -> str:
        """
        Complete preprocessing pipeline.
        
        Args:
            text: Input text
            
        Returns:
            Preprocessed text string
        """
        # Clean text
        cleaned = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        tokens = self.lemmatize(tokens)
        
        # Join back to string
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of preprocessed texts
        """
        logger.info(f"Preprocessing batch of {len(texts)} texts")
        return [self.preprocess(text) for text in texts]


# Global preprocessor instance
_preprocessor = None


def get_preprocessor() -> TextPreprocessor:
    """
    Get or create the global preprocessor instance.
    
    Returns:
        TextPreprocessor instance
    """
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = TextPreprocessor()
    return _preprocessor


def preprocess_text(text: str) -> str:
    """
    Convenience function to preprocess a single text.
    
    Args:
        text: Input text
        
    Returns:
        Preprocessed text
    """
    preprocessor = get_preprocessor()
    return preprocessor.preprocess(text)


def preprocess_texts(texts: List[str]) -> List[str]:
    """
    Convenience function to preprocess multiple texts.
    
    Args:
        texts: List of input texts
        
    Returns:
        List of preprocessed texts
    """
    preprocessor = get_preprocessor()
    return preprocessor.preprocess_batch(texts)
