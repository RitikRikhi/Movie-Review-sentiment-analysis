"""
Visualization Module
Handles creating charts and visualizations for EDA and results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import os
import logging

from .logger import setup_logger

logger = setup_logger(__name__)

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 8)


class DataVisualizer:
    """Class to handle data visualization operations."""
    
    def __init__(self, output_dir: str = "outputs/charts"):
        """
        Initialize DataVisualizer.
        
        Args:
            output_dir: Directory to save charts
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"DataVisualizer initialized. Output dir: {output_dir}")
    
    def plot_sentiment_distribution(self, df: pd.DataFrame, save: bool = True) -> go.Figure:
        """
        Plot sentiment distribution.
        
        Args:
            df: DataFrame with sentiment column
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        sentiment_counts = df['sentiment'].value_counts()
        
        fig = go.Figure(data=[
            go.Bar(
                x=sentiment_counts.index,
                y=sentiment_counts.values,
                marker_color=['#EF4444', '#22C55E'],
                text=sentiment_counts.values,
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title='Sentiment Distribution',
            xaxis_title='Sentiment',
            yaxis_title='Count',
            template='plotly_dark',
            height=500
        )
        
        if save:
            fig.write_html(os.path.join(self.output_dir, 'sentiment_distribution.html'))
            logger.info("Sentiment distribution chart saved")
        
        return fig
    
    def plot_review_length_distribution(self, df: pd.DataFrame, save: bool = True) -> go.Figure:
        """
        Plot review length distribution.
        
        Args:
            df: DataFrame with review column
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        df['review_length'] = df['review'].str.len()
        
        fig = go.Figure()
        
        for sentiment in ['positive', 'negative']:
            data = df[df['sentiment'] == sentiment]['review_length']
            fig.add_trace(go.Histogram(
                x=data,
                name=sentiment.capitalize(),
                opacity=0.7,
                nbinsx=50
            ))
        
        fig.update_layout(
            title='Review Length Distribution by Sentiment',
            xaxis_title='Review Length (characters)',
            yaxis_title='Count',
            barmode='overlay',
            template='plotly_dark',
            height=500
        )
        
        if save:
            fig.write_html(os.path.join(self.output_dir, 'review_length_distribution.html'))
            logger.info("Review length distribution chart saved")
        
        return fig
    
    def plot_top_words(
        self,
        texts: List[str],
        n: int = 20,
        save: bool = True
    ) -> go.Figure:
        """
        Plot top frequent words.
        
        Args:
            texts: List of texts
            n: Number of top words to show
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        from collections import Counter
        
        # Tokenize and count
        all_words = ' '.join(texts).split()
        word_counts = Counter(all_words)
        top_words = word_counts.most_common(n)
        
        words, counts = zip(*top_words)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(counts),
                y=list(words),
                orientation='h',
                marker_color='#2563EB'
            )
        ])
        
        fig.update_layout(
            title=f'Top {n} Most Frequent Words',
            xaxis_title='Frequency',
            yaxis_title='Words',
            template='plotly_dark',
            height=600
        )
        
        if save:
            fig.write_html(os.path.join(self.output_dir, 'top_words.html'))
            logger.info("Top words chart saved")
        
        return fig
    
    def plot_sentiment_wordcloud(
        self,
        df: pd.DataFrame,
        sentiment: str,
        save: bool = True
    ) -> plt.Figure:
        """
        Generate word cloud for a specific sentiment.
        
        Args:
            df: DataFrame with review and sentiment columns
            sentiment: Sentiment to generate word cloud for
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        text = ' '.join(df[df['sentiment'] == sentiment]['review'].tolist())
        
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(text)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(f'Word Cloud - {sentiment.capitalize()} Reviews', fontsize=16)
        
        if save:
            plt.savefig(
                os.path.join(self.output_dir, f'wordcloud_{sentiment}.png'),
                dpi=300,
                bbox_inches='tight'
            )
            logger.info(f"Word cloud for {sentiment} saved")
        
        return fig
    
    def plot_model_comparison(
        self,
        comparison_data: Dict[str, Dict[str, float]],
        save: bool = True
    ) -> go.Figure:
        """
        Plot model comparison metrics.
        
        Args:
            comparison_data: Dictionary of model metrics
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        models = list(comparison_data.keys())
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        
        fig = go.Figure()
        
        for metric in metrics:
            values = [comparison_data[model][metric] for model in models]
            fig.add_trace(go.Bar(
                name=metric,
                x=models,
                y=values
            ))
        
        fig.update_layout(
            title='Model Comparison',
            xaxis_title='Models',
            yaxis_title='Score',
            barmode='group',
            template='plotly_dark',
            height=500
        )
        
        if save:
            fig.write_html(os.path.join(self.output_dir, 'model_comparison.html'))
            logger.info("Model comparison chart saved")
        
        return fig
    
    def plot_probability_distribution(
        self,
        probabilities: List[float],
        save: bool = True
    ) -> go.Figure:
        """
        Plot probability distribution.
        
        Args:
            probabilities: List of probability values
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        fig = go.Figure(data=[
            go.Histogram(
                x=probabilities,
                nbinsx=20,
                marker_color='#2563EB'
            )
        ])
        
        fig.update_layout(
            title='Prediction Probability Distribution',
            xaxis_title='Probability',
            yaxis_title='Count',
            template='plotly_dark',
            height=400
        )
        
        if save:
            fig.write_html(os.path.join(self.output_dir, 'probability_distribution.html'))
            logger.info("Probability distribution chart saved")
        
        return fig
    
    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        save: bool = True
    ) -> go.Figure:
        """
        Plot training history (if applicable).
        
        Args:
            history: Training history dictionary
            save: Whether to save the plot
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        for metric, values in history.items():
            fig.add_trace(go.Scatter(
                y=values,
                name=metric,
                mode='lines+markers'
            ))
        
        fig.update_layout(
            title='Training History',
            xaxis_title='Epoch',
            yaxis_title='Value',
            template='plotly_dark',
            height=500
        )
        
        if save:
            fig.write_html(os.path.join(self.output_dir, 'training_history.html'))
            logger.info("Training history chart saved")
        
        return fig


def create_sentiment_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Convenience function to create sentiment distribution plot.
    
    Args:
        df: DataFrame with sentiment column
        
    Returns:
        Plotly figure
    """
    visualizer = DataVisualizer()
    return visualizer.plot_sentiment_distribution(df)
