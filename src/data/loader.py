"""Data loading and preprocessing utilities."""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split as sk_train_test_split


def load_data(
    ratings_df: pd.DataFrame,
    user_col: str = 'user_id',
    item_col: str = 'item_id',
    rating_col: str = 'rating'
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """
    Load and preprocess rating data for recommendation models.
    
    Args:
        ratings_df: DataFrame with user-item interactions
        user_col: Name of user column
        item_col: Name of item column
        rating_col: Name of rating column
    
    Returns:
        Tuple of (processed_df, user_ids, item_ids, mapping_dict)
    """
    # Create copies to avoid modifying original
    df = ratings_df.copy()
    
    # Rename columns to standard names
    df = df.rename(columns={
        user_col: 'user_id',
        item_col: 'item_id',
        rating_col: 'rating'
    })
    
    # Get unique users and items
    unique_users = df['user_id'].unique()
    unique_items = df['item_id'].unique()
    
    # Create mappings
    user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
    idx_to_user = {idx: user for user, idx in user_to_idx.items()}
    
    item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
    idx_to_item = {idx: item for item, idx in item_to_idx.items()}
    
    # Map IDs to indices
    df['user_idx'] = df['user_id'].map(user_to_idx)
    df['item_idx'] = df['item_id'].map(item_to_idx)
    
    # Create user-item rating matrix
    n_users = len(unique_users)
    n_items = len(unique_items)
    
    rating_matrix = np.zeros((n_users, n_items))
    for _, row in df.iterrows():
        rating_matrix[row['user_idx'], row['item_idx']] = row['rating']
    
    mappings = {
        'user_to_idx': user_to_idx,
        'idx_to_user': idx_to_user,
        'item_to_idx': item_to_idx,
        'idx_to_item': idx_to_item,
        'n_users': n_users,
        'n_items': n_items,
        'rating_matrix': rating_matrix
    }
    
    return df, unique_users, unique_items, mappings


def train_test_split(
    ratings_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split rating data into train and test sets.
    
    Args:
        ratings_df: DataFrame with user-item interactions
        test_size: Proportion of data for test set
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (train_df, test_df)
    """
    train_df, test_df = sk_train_test_split(
        ratings_df,
        test_size=test_size,
        random_state=random_state
    )
    
    return train_df, test_df


def create_user_item_matrix(
    ratings_df: pd.DataFrame,
    n_users: Optional[int] = None,
    n_items: Optional[int] = None
) -> np.ndarray:
    """
    Create a user-item rating matrix from ratings DataFrame.
    
    Args:
        ratings_df: DataFrame with user_idx, item_idx, rating columns
        n_users: Number of users (auto-detected if None)
        n_items: Number of items (auto-detected if None)
    
    Returns:
        User-item rating matrix (n_users x n_items)
    """
    if n_users is None:
        n_users = ratings_df['user_idx'].max() + 1
    if n_items is None:
        n_items = ratings_df['item_idx'].max() + 1
    
    matrix = np.zeros((n_users, n_items))
    
    for _, row in ratings_df.iterrows():
        matrix[int(row['user_idx']), int(row['item_idx'])] = row['rating']
    
    return matrix


def get_user_ratings(
    ratings_df: pd.DataFrame,
    user_idx: int
) -> dict:
    """
    Get all ratings for a specific user.
    
    Args:
        ratings_df: DataFrame with user_idx, item_idx, rating columns
        user_idx: User index
    
    Returns:
        Dictionary mapping item_idx to rating
    """
    user_data = ratings_df[ratings_df['user_idx'] == user_idx]
    return dict(zip(user_data['item_idx'], user_data['rating']))


def get_item_ratings(
    ratings_df: pd.DataFrame,
    item_idx: int
) -> dict:
    """
    Get all ratings for a specific item.
    
    Args:
        ratings_df: DataFrame with user_idx, item_idx, rating columns
        item_idx: Item index
    
    Returns:
        Dictionary mapping user_idx to rating
    """
    item_data = ratings_df[ratings_df['item_idx'] == item_idx]
    return dict(zip(item_data['user_idx'], item_data['rating']))
