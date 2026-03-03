"""Collaborative Filtering implementations for recommendation systems."""

import numpy as np
from typing import Tuple, Dict, Optional, List
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


class UserBasedCF:
    """
    User-Based Collaborative Filtering recommender.
    
    Finds similar users and recommends items they liked.
    """
    
    def __init__(self, n_neighbors: int = 10, min_common_items: int = 3):
        """
        Initialize User-Based CF.
        
        Args:
            n_neighbors: Number of similar users to consider
            min_common_items: Minimum common items for similarity computation
        """
        self.n_neighbors = n_neighbors
        self.min_common_items = min_common_items
        self.rating_matrix = None
        self.user_similarity = None
        self.user_means = None
        self.item_means = None
        
    def fit(self, rating_matrix: np.ndarray) -> 'UserBasedCF':
        """
        Fit the model by computing user similarities.
        
        Args:
            rating_matrix: User-item rating matrix (n_users x n_items)
        
        Returns:
            self
        """
        self.rating_matrix = rating_matrix.copy()
        n_users, n_items = rating_matrix.shape
        
        # Compute user means (for normalization)
        self.user_means = np.zeros(n_users)
        for i in range(n_users):
            user_ratings = rating_matrix[i, rating_matrix[i, :] > 0]
            self.user_means[i] = user_ratings.mean() if len(user_ratings) > 0 else 0
        
        # Compute global item means
        self.item_means = np.zeros(n_items)
        for j in range(n_items):
            item_ratings = rating_matrix[rating_matrix[:, j] > 0, j]
            self.item_means[j] = item_ratings.mean() if len(item_ratings) > 0 else 0
        
        # Compute user similarity using cosine similarity on mean-centered ratings
        # Create masked matrix for similarity computation
        masked_matrix = rating_matrix.copy()
        for i in range(n_users):
            masked_matrix[i, rating_matrix[i, :] > 0] -= self.user_means[i]
        
        # Compute cosine similarity
        self.user_similarity = cosine_similarity(masked_matrix)
        
        # Zero out self-similarity
        np.fill_diagonal(self.user_similarity, 0)
        
        return self
    
    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating for a user-item pair.
        
        Args:
            user_idx: User index
            item_idx: Item index
        
        Returns:
            Predicted rating
        """
        if self.rating_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_users, n_items = self.rating_matrix.shape
        
        if user_idx >= n_users or item_idx >= n_items:
            return self.user_means[user_idx] if user_idx < n_users else self.item_means[item_idx]
        
        # Get users who rated this item
        item_ratings = self.rating_matrix[:, item_idx]
        rated_mask = item_ratings > 0
        
        if not rated_mask.any():
            return self.user_means[user_idx]
        
        # Get similarities to users who rated this item
        similarities = self.user_similarity[user_idx].copy()
        similarities[~rated_mask] = 0
        
        # Get top k similar users who rated this item
        top_neighbors = np.argsort(similarities)[::-1][:self.n_neighbors]
        top_similarities = similarities[top_neighbors]
        
        # Filter out users with no similarity or who didn't rate the item
        valid = (top_similarities > 0) & (rated_mask[top_neighbors])
        if not valid.any():
            return self.user_means[user_idx]
        
        top_neighbors = top_neighbors[valid]
        top_similarities = top_similarities[valid]
        
        # Weighted average of deviations
        numerator = 0
        denominator = 0
        
        for neighbor, sim in zip(top_neighbors, top_similarities):
            neighbor_rating = self.rating_matrix[neighbor, item_idx]
            deviation = neighbor_rating - self.user_means[neighbor]
            numerator += sim * deviation
            denominator += abs(sim)
        
        if denominator == 0:
            return self.user_means[user_idx]
        
        prediction = self.user_means[user_idx] + (numerator / denominator)
        
        # Clip to valid rating range
        return np.clip(prediction, 1.0, 5.0)
    
    def recommend(self, user_idx: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.
        
        Args:
            user_idx: User index
            n_recommendations: Number of recommendations
        
        Returns:
            List of (item_idx, predicted_rating) tuples
        """
        if self.rating_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_items = self.rating_matrix.shape[1]
        
        # Get items not yet rated by the user
        user_ratings = self.rating_matrix[user_idx, :]
        unrated_items = np.where(user_ratings == 0)[0]
        
        # Predict ratings for unrated items
        predictions = []
        for item_idx in unrated_items:
            pred = self.predict(user_idx, item_idx)
            predictions.append((item_idx, pred))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n_recommendations]


class ItemBasedCF:
    """
    Item-Based Collaborative Filtering recommender.
    
    Finds similar items based on user ratings.
    """
    
    def __init__(self, n_neighbors: int = 10):
        """
        Initialize Item-Based CF.
        
        Args:
            n_neighbors: Number of similar items to consider
        """
        self.n_neighbors = n_neighbors
        self.rating_matrix = None
        self.item_similarity = None
        self.user_means = None
        
    def fit(self, rating_matrix: np.ndarray) -> 'ItemBasedCF':
        """
        Fit the model by computing item similarities.
        
        Args:
            rating_matrix: User-item rating matrix (n_users x n_items)
        
        Returns:
            self
        """
        self.rating_matrix = rating_matrix.copy()
        n_users, n_items = rating_matrix.shape
        
        # Compute user means
        self.user_means = np.zeros(n_users)
        for i in range(n_users):
            user_ratings = rating_matrix[i, rating_matrix[i, :] > 0]
            self.user_means[i] = user_ratings.mean() if len(user_ratings) > 0 else 0
        
        # Compute item similarity using cosine similarity
        # Transpose to get (items x users) matrix
        item_user_matrix = rating_matrix.T
        self.item_similarity = cosine_similarity(item_user_matrix)
        
        # Zero out self-similarity
        np.fill_diagonal(self.item_similarity, 0)
        
        return self
    
    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating for a user-item pair.
        
        Args:
            user_idx: User index
            item_idx: Item index
        
        Returns:
            Predicted rating
        """
        if self.rating_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_users, n_items = self.rating_matrix.shape
        
        if user_idx >= n_users or item_idx >= n_items:
            return 3.0  # Default rating
        
        # Get items rated by this user
        user_ratings = self.rating_matrix[user_idx, :]
        rated_items = np.where(user_ratings > 0)[0]
        
        if len(rated_items) == 0:
            return 3.0  # Default rating
        
        # Get similarities to all items
        similarities = self.item_similarity[item_idx, rated_items]
        
        # Weight by similarity
        numerator = np.sum(similarities * user_ratings[rated_items])
        denominator = np.sum(np.abs(similarities))
        
        if denominator == 0:
            return 3.0
        
        prediction = numerator / denominator
        return np.clip(prediction, 1.0, 5.0)
    
    def recommend(self, user_idx: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.
        
        Args:
            user_idx: User index
            n_recommendations: Number of recommendations
        
        Returns:
            List of (item_idx, predicted_rating) tuples
        """
        if self.rating_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_items = self.rating_matrix.shape[1]
        
        # Get items not yet rated by the user
        user_ratings = self.rating_matrix[user_idx, :]
        unrated_items = np.where(user_ratings == 0)[0]
        
        # Predict ratings for unrated items
        predictions = []
        for item_idx in unrated_items:
            pred = self.predict(user_idx, item_idx)
            predictions.append((item_idx, pred))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n_recommendations]


class MatrixFactorization:
    """
    Matrix Factorization using SVD-style approach.
    
    Learns latent factors for users and items.
    """
    
    def __init__(
        self,
        n_factors: int = 20,
        learning_rate: float = 0.01,
        regularization: float = 0.1,
        n_epochs: int = 100,
        verbose: bool = True
    ):
        """
        Initialize Matrix Factorization model.
        
        Args:
            n_factors: Number of latent factors
            learning_rate: Learning rate for gradient descent
            regularization: L2 regularization parameter
            n_epochs: Number of training epochs
            verbose: Whether to print training progress
        """
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs
        self.verbose = verbose
        
        self.user_factors = None
        self.item_factors = None
        self.user_bias = None
        self.item_bias = None
        self.global_mean = None
        
    def fit(self, rating_matrix: np.ndarray) -> 'MatrixFactorization':
        """
        Train the model using SGD.
        
        Args:
            rating_matrix: User-item rating matrix (n_users x n_items)
        
        Returns:
            self
        """
        n_users, n_items = rating_matrix.shape
        
        # Store global mean
        self.global_mean = rating_matrix[rating_matrix > 0].mean()
        
        # Initialize factors randomly
        np.random.seed(42)
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (n_items, self.n_factors))
        
        # Initialize biases
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        
        # Get all non-zero ratings
        ratings = []
        for i in range(n_users):
            for j in range(n_items):
                if rating_matrix[i, j] > 0:
                    ratings.append((i, j, rating_matrix[i, j]))
        
        # SGD training
        for epoch in range(self.n_epochs):
            np.random.shuffle(ratings)
            total_loss = 0
            
            for i, j, r in ratings:
                # Predict
                pred = self.global_mean + self.user_bias[i] + self.item_bias[j]
                pred += np.dot(self.user_factors[i], self.item_factors[j])
                
                # Compute error
                error = r - pred
                total_loss += error ** 2
                
                # Update biases
                self.user_bias[i] += self.learning_rate * (error - self.regularization * self.user_bias[i])
                self.item_bias[j] += self.learning_rate * (error - self.regularization * self.item_bias[j])
                
                # Update factors
                user_factor_old = self.user_factors[i].copy()
                self.user_factors[i] += self.learning_rate * (error * self.item_factors[j] - self.regularization * self.user_factors[i])
                self.item_factors[j] += self.learning_rate * (error * user_factor_old - self.regularization * self.item_factors[j])
            
            if self.verbose and (epoch + 1) % 10 == 0:
                rmse = np.sqrt(total_loss / len(ratings))
                print(f"Epoch {epoch + 1}/{self.n_epochs}, RMSE: {rmse:.4f}")
        
        return self
    
    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating for a user-item pair.
        
        Args:
            user_idx: User index
            item_idx: Item index
        
        Returns:
            Predicted rating
        """
        if self.user_factors is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_users, n_items = self.user_factors.shape[0], self.item_factors.shape[0]
        
        if user_idx >= n_users or item_idx >= n_items:
            return self.global_mean
        
        # Predict
        prediction = self.global_mean
        prediction += self.user_bias[user_idx]
        prediction += self.item_bias[item_idx]
        prediction += np.dot(self.user_factors[user_idx], self.item_factors[item_idx])
        
        return np.clip(prediction, 1.0, 5.0)
    
    def recommend(self, user_idx: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.
        
        Args:
            user_idx: User index
            n_recommendations: Number of recommendations
        
        Returns:
            List of (item_idx, predicted_rating) tuples
        """
        if self.user_factors is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_items = self.item_factors.shape[0]
        
        # Predict ratings for all items
        predictions = []
        for item_idx in range(n_items):
            pred = self.predict(user_idx, item_idx)
            predictions.append((item_idx, pred))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n_recommendations]
    
    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Get user embedding vector."""
        return self.user_factors[user_idx]
    
    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Get item embedding vector."""
        return self.item_factors[item_idx]
