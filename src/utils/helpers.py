"""Helper utility functions for recommendation systems."""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns


def get_popular_items(
    rating_matrix: np.ndarray,
    n_items: int = 10
) -> List[Tuple[int, int]]:
    """
    Get most popular items by number of ratings.
    
    Args:
        rating_matrix: User-item rating matrix
        n_items: Number of items to return
    
    Returns:
        List of (item_idx, count) tuples
    """
    counts = np.sum(rating_matrix > 0, axis=0)
    sorted_indices = np.argsort(counts)[::-1]
    
    return [(idx, counts[idx]) for idx in sorted_indices[:n_items]]


def get_top_rated_items(
    rating_matrix: np.ndarray,
    min_ratings: int = 5,
    n_items: int = 10
) -> List[Tuple[int, float]]:
    """
    Get top rated items (by average rating).
    
    Args:
        rating_matrix: User-item rating matrix
        min_ratings: Minimum number of ratings required
        n_items: Number of items to return
    
    Returns:
        List of (item_idx, avg_rating) tuples
    """
    n_users, n_items_matrix = rating_matrix.shape
    averages = []
    
    for j in range(n_items_matrix):
        ratings = rating_matrix[rating_matrix[:, j] > 0, j]
        if len(ratings) >= min_ratings:
            averages.append((j, np.mean(ratings)))
    
    averages.sort(key=lambda x: x[1], reverse=True)
    return averages[:n_items]


def get_user_stats(
    rating_matrix: np.ndarray,
    user_idx: int
) -> Dict:
    """
    Get statistics for a specific user.
    
    Args:
        rating_matrix: User-item rating matrix
        user_idx: User index
    
    Returns:
        Dictionary with user statistics
    """
    ratings = rating_matrix[user_idx, :]
    rated_items = ratings[ratings > 0]
    
    return {
        'n_ratings': len(rated_items),
        'avg_rating': np.mean(rated_items) if len(rated_items) > 0 else 0,
        'min_rating': np.min(rated_items) if len(rated_items) > 0 else 0,
        'max_rating': np.max(rated_items) if len(rated_items) > 0 else 0,
        'std_rating': np.std(rated_items) if len(rated_items) > 0 else 0,
    }


def get_item_stats(
    rating_matrix: np.ndarray,
    item_idx: int
) -> Dict:
    """
    Get statistics for a specific item.
    
    Args:
        rating_matrix: User-item rating matrix
        item_idx: Item index
    
    Returns:
        Dictionary with item statistics
    """
    ratings = rating_matrix[:, item_idx]
    ratings = ratings[ratings > 0]
    
    return {
        'n_ratings': len(ratings),
        'avg_rating': np.mean(ratings) if len(ratings) > 0 else 0,
        'min_rating': np.min(ratings) if len(ratings) > 0 else 0,
        'max_rating': np.max(ratings) if len(ratings) > 0 else 0,
        'std_rating': np.std(ratings) if len(ratings) > 0 else 0,
    }


def plot_rating_distribution(
    rating_matrix: np.ndarray,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot the distribution of ratings.
    
    Args:
        rating_matrix: User-item rating matrix
        figsize: Figure size
    """
    ratings = rating_matrix[rating_matrix > 0].flatten()
    
    plt.figure(figsize=figsize)
    plt.hist(ratings, bins=5, edgecolor='black', alpha=0.7)
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.title('Rating Distribution')
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_user_activity(
    rating_matrix: np.ndarray,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot user activity distribution.
    
    Args:
        rating_matrix: User-item rating matrix
        figsize: Figure size
    """
    n_ratings_per_user = np.sum(rating_matrix > 0, axis=1)
    
    plt.figure(figsize=figsize)
    plt.hist(n_ratings_per_user, bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Number of Ratings')
    plt.ylabel('Number of Users')
    plt.title('User Activity Distribution')
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_item_popularity(
    rating_matrix: np.ndarray,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot item popularity distribution.
    
    Args:
        rating_matrix: User-item rating matrix
        figsize: Figure size
    """
    n_ratings_per_item = np.sum(rating_matrix > 0, axis=0)
    
    plt.figure(figsize=figsize)
    plt.hist(n_ratings_per_item, bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Number of Ratings')
    plt.ylabel('Number of Items')
    plt.title('Item Popularity Distribution')
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_sparsity_heatmap(
    rating_matrix: np.ndarray,
    figsize: Tuple[int, int] = (12, 10)
):
    """
    Plot heatmap of rating matrix sparsity.
    
    Args:
        rating_matrix: User-item rating matrix
        figsize: Figure size
    """
    binary_matrix = (rating_matrix > 0).astype(int)
    
    plt.figure(figsize=figsize)
    plt.imshow(binary_matrix, aspect='auto', cmap='YlOrRd')
    plt.xlabel('Item Index')
    plt.ylabel('User Index')
    plt.title('Rating Matrix Sparsity (Yellow=Empty, Red=Rated)')
    plt.colorbar(label='Has Rating')
    plt.show()


def create_sample_recommendations(
    recommendations: List[Tuple[int, float]],
    idx_to_item: Dict[int, any],
    items_df: Optional[pd.DataFrame] = None,
    n: int = 10
) -> pd.DataFrame:
    """
    Create a formatted DataFrame of recommendations.
    
    Args:
        recommendations: List of (item_idx, score) tuples
        idx_to_item: Mapping from index to item ID
        items_df: Optional DataFrame with item metadata
        n: Number of recommendations
    
    Returns:
        DataFrame with recommendations
    """
    data = []
    
    for item_idx, score in recommendations[:n]:
        item_id = idx_to_item.get(item_idx, item_idx)
        row = {
            'item_idx': item_idx,
            'item_id': item_id,
            'score': round(score, 3)
        }
        
        if items_df is not None:
            # Try to find item info
            id_col = items_df.columns[0]  # Assume first column is ID
            item_info = items_df[items_df[id_col] == item_id]
            if len(item_info) > 0:
                for col in items_df.columns[1:]:
                    row[col] = item_info[col].values[0]
        
        data.append(row)
    
    return pd.DataFrame(data)


def format_results_table(results: Dict[str, float]) -> str:
    """
    Format evaluation results as a table string.
    
    Args:
        results: Dictionary of metric results
    
    Returns:
        Formatted string
    """
    lines = ["=" * 50]
    lines.append("Evaluation Results")
    lines.append("=" * 50)
    
    for key, value in results.items():
        if isinstance(value, float):
            lines.append(f"{key:25s}: {value:.4f}")
        else:
            lines.append(f"{key:25s}: {value}")
    
    lines.append("=" * 50)
    
    return "\n".join(lines)


def calculate_sparsity_level(rating_matrix: np.ndarray) -> str:
    """
    Calculate and categorize sparsity level.
    
    Args:
        rating_matrix: User-item rating matrix
    
    Returns:
        Sparsity description
    """
    total = rating_matrix.size
    filled = np.count_nonzero(rating_matrix)
    sparsity = 1 - (filled / total)
    
    if sparsity < 0.5:
        return "Low"
    elif sparsity < 0.8:
        return "Medium"
    else:
        return "High"
