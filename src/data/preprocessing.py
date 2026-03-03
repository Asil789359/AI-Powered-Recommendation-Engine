"""Data preprocessing utilities for recommendation systems."""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


def normalize_ratings(
    rating_matrix: np.ndarray,
    method: str = 'mean'
) -> np.ndarray:
    """
    Normalize the rating matrix.
    
    Args:
        rating_matrix: User-item rating matrix
        method: Normalization method ('mean', 'minmax', 'zscore')
    
    Returns:
        Normalized rating matrix
    """
    if method == 'mean':
        # Subtract user mean (for users with ratings)
        normalized = rating_matrix.copy()
        for i in range(rating_matrix.shape[0]):
            user_ratings = rating_matrix[i, rating_matrix[i, :] > 0]
            if len(user_ratings) > 0:
                normalized[i, rating_matrix[i, :] > 0] = user_ratings - user_ratings.mean()
        return normalized
    
    elif method == 'minmax':
        # Min-max scaling to [0, 1]
        min_val = rating_matrix.min()
        max_val = rating_matrix.max()
        if max_val - min_val == 0:
            return rating_matrix
        return (rating_matrix - min_val) / (max_val - min_val)
    
    elif method == 'zscore':
        # Z-score normalization
        mean = rating_matrix.mean()
        std = rating_matrix.std()
        if std == 0:
            return rating_matrix
        return (rating_matrix - mean) / std
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def handle_missing_values(
    rating_matrix: np.ndarray,
    strategy: str = 'zero'
) -> np.ndarray:
    """
    Handle missing values in rating matrix.
    
    Args:
        rating_matrix: User-item rating matrix with 0 for missing
        strategy: Strategy for handling ('zero', 'mean', 'global_mean')
    
    Returns:
        Rating matrix with filled values
    """
    if strategy == 'zero':
        return rating_matrix
    
    elif strategy == 'mean':
        # Fill with user mean
        filled = rating_matrix.copy()
        for i in range(rating_matrix.shape[0]):
            user_ratings = rating_matrix[i, rating_matrix[i, :] > 0]
            if len(user_ratings) > 0:
                filled[i, filled[i, :] == 0] = user_ratings.mean()
        return filled
    
    elif strategy == 'global_mean':
        # Fill with global mean
        global_mean = rating_matrix[rating_matrix > 0].mean()
        filled = rating_matrix.copy()
        filled[filled == 0] = global_mean
        return filled
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def remove_duplicates(
    ratings_df: pd.DataFrame,
    user_col: str = 'user_id',
    item_col: str = 'item_id',
    keep: str = 'last'
) -> pd.DataFrame:
    """
    Remove duplicate user-item pairs.
    
    Args:
        ratings_df: DataFrame with ratings
        user_col: User column name
        item_col: Item column name
        keep: Which duplicate to keep ('first' or 'last')
    
    Returns:
        DataFrame with duplicates removed
    """
    return ratings_df.drop_duplicates(
        subset=[user_col, item_col],
        keep=keep
    )


def filter_users_items(
    ratings_df: pd.DataFrame,
    min_user_ratings: int = 5,
    min_item_ratings: int = 5,
    user_col: str = 'user_id',
    item_col: str = 'item_id'
) -> pd.DataFrame:
    """
    Filter users and items with minimum number of ratings.
    
    Args:
        ratings_df: DataFrame with ratings
        min_user_ratings: Minimum ratings per user
        min_item_ratings: Minimum ratings per item
        user_col: User column name
        item_col: Item column name
    
    Returns:
        Filtered DataFrame
    """
    # Filter users
    user_counts = ratings_df[user_col].value_counts()
    valid_users = user_counts[user_counts >= min_user_ratings].index
    filtered = ratings_df[ratings_df[user_col].isin(valid_users)]
    
    # Filter items
    item_counts = filtered[item_col].value_counts()
    valid_items = item_counts[item_counts >= min_item_ratings].index
    filtered = filtered[filtered[item_col].isin(valid_items)]
    
    return filtered


def compute_sparsity(rating_matrix: np.ndarray) -> float:
    """
    Compute sparsity of the rating matrix.
    
    Args:
        rating_matrix: User-item rating matrix
    
    Returns:
        Sparsity ratio (0 to 1)
    """
    n_ratings = np.count_nonzero(rating_matrix)
    total = rating_matrix.size
    return 1 - (n_ratings / total)
