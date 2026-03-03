"""Embedding-based recommendation system."""

import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD


class EmbeddingRecommender:
    """
    Embedding-based recommender using learned item and user embeddings.
    
    Uses matrix factorization to learn latent representations.
    """
    
    def __init__(
        self,
        embedding_dim: int = 32,
        learning_rate: float = 0.05,
        regularization: float = 0.01,
        n_epochs: int = 50,
        verbose: bool = False
    ):
        """
        Initialize Embedding Recommender.
        
        Args:
            embedding_dim: Dimension of embeddings
            learning_rate: Learning rate for training
            regularization: L2 regularization strength
            n_epochs: Number of training epochs
            verbose: Print training progress
        """
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs
        self.verbose = verbose
        
        self.user_embeddings = None
        self.item_embeddings = None
        self.user_bias = None
        self.item_bias = None
        self.global_mean = None
        
    def fit(self, rating_matrix: np.ndarray) -> 'EmbeddingRecommender':
        """
        Learn embeddings from rating matrix.
        
        Args:
            rating_matrix: User-item rating matrix
        
        Returns:
            self
        """
        n_users, n_items = rating_matrix.shape
        
        # Compute global mean
        self.global_mean = rating_matrix[rating_matrix > 0].mean()
        
        # Initialize embeddings with small random values
        np.random.seed(42)
        scale = 0.1 / np.sqrt(self.embedding_dim)
        self.user_embeddings = np.random.normal(0, scale, (n_users, self.embedding_dim))
        self.item_embeddings = np.random.normal(0, scale, (n_items, self.embedding_dim))
        
        # Initialize biases
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        
        # Get training data (non-zero ratings)
        train_data = []
        for i in range(n_users):
            for j in range(n_items):
                if rating_matrix[i, j] > 0:
                    train_data.append((i, j, rating_matrix[i, j]))
        
        # Training with Adam-style updates
        for epoch in range(self.n_epochs):
            np.random.shuffle(train_data)
            total_error = 0
            
            for i, j, r in train_data:
                # Compute prediction
                pred = self.global_mean + self.user_bias[i] + self.item_bias[j]
                pred += np.dot(self.user_embeddings[i], self.item_embeddings[j])
                
                # Compute error
                error = r - pred
                total_error += error ** 2
                
                # Update biases
                self.user_bias[i] += self.learning_rate * (error - self.regularization * self.user_bias[i])
                self.item_bias[j] += self.learning_rate * (error - self.regularization * self.item_bias[j])
                
                # Update embeddings
                user_emb = self.user_embeddings[i].copy()
                self.user_embeddings[i] += self.learning_rate * (error * self.item_embeddings[j] - self.regularization * self.user_embeddings[i])
                self.item_embeddings[j] += self.learning_rate * (error * user_emb - self.regularization * self.item_embeddings[j])
            
            if self.verbose and (epoch + 1) % 10 == 0:
                rmse = np.sqrt(total_error / len(train_data))
                print(f"Epoch {epoch + 1}/{self.n_epochs}, RMSE: {rmse:.4f}")
        
        return self
    
    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating for user-item pair.
        
        Args:
            user_idx: User index
            item_idx: Item index
        
        Returns:
            Predicted rating
        """
        if self.user_embeddings is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_users, n_items = self.user_embeddings.shape[0], self.item_embeddings.shape[0]
        
        if user_idx >= n_users or item_idx >= n_items:
            return self.global_mean
        
        # Compute prediction
        pred = self.global_mean + self.user_bias[user_idx] + self.item_bias[item_idx]
        pred += np.dot(self.user_embeddings[user_idx], self.item_embeddings[item_idx])
        
        return np.clip(pred, 1.0, 5.0)
    
    def recommend(
        self,
        user_idx: int,
        n_recommendations: int = 10,
        exclude_rated: bool = True,
        rating_matrix: Optional[np.ndarray] = None
    ) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.
        
        Args:
            user_idx: User index
            n_recommendations: Number of recommendations
            exclude_rated: Whether to exclude already rated items
            rating_matrix: Original rating matrix (needed if exclude_rated=True)
        
        Returns:
            List of (item_idx, score) tuples
        """
        if self.user_embeddings is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_items = self.item_embeddings.shape[0]
        
        # Get items to score
        if exclude_rated and rating_matrix is not None:
            rated_items = set(np.where(rating_matrix[user_idx] > 0)[0])
            items_to_score = [i for i in range(n_items) if i not in rated_items]
        else:
            items_to_score = list(range(n_items))
        
        # Score all items
        scores = []
        for item_idx in items_to_score:
            score = self.predict(user_idx, item_idx)
            scores.append((item_idx, score))
        
        # Sort by score
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:n_recommendations]
    
    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """
        Get user's embedding vector.
        
        Args:
            user_idx: User index
        
        Returns:
            Embedding vector
        """
        return self.user_embeddings[user_idx]
    
    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """
        Get item's embedding vector.
        
        Args:
            item_idx: Item index
        
        Returns:
            Embedding vector
        """
        return self.item_embeddings[item_idx]
    
    def find_similar_items(
        self,
        item_idx: int,
        n_similar: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Find most similar items based on embeddings.
        
        Args:
            item_idx: Item index
            n_similar: Number of similar items to find
        
        Returns:
            List of (item_idx, similarity) tuples
        """
        if self.item_embeddings is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get target item embedding
        target_embedding = self.item_embeddings[item_idx]
        
        # Compute cosine similarity with all items
        similarities = np.dot(self.item_embeddings, target_embedding)
        similarities /= (np.linalg.norm(self.item_embeddings, axis=1) * np.linalg.norm(target_embedding) + 1e-8)
        
        # Exclude self and get top similar
        similarities[item_idx] = -np.inf
        
        top_indices = np.argsort(similarities)[::-1][:n_similar]
        
        return [(idx, similarities[idx]) for idx in top_indices]
    
    def get_user_similar_users(
        self,
        user_idx: int,
        n_similar: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Find most similar users based on embeddings.
        
        Args:
            user_idx: User index
            n_similar: Number of similar users to find
        
        Returns:
            List of (user_idx, similarity) tuples
        """
        if self.user_embeddings is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get target user embedding
        target_embedding = self.user_embeddings[user_idx]
        
        # Compute cosine similarity with all users
        similarities = np.dot(self.user_embeddings, target_embedding)
        similarities /= (np.linalg.norm(self.user_embeddings, axis=1) * np.linalg.norm(target_embedding) + 1e-8)
        
        # Exclude self
        similarities[user_idx] = -np.inf
        
        top_indices = np.argsort(similarities)[::-1][:n_similar]
        
        return [(idx, similarities[idx]) for idx in top_indices]


class SVDEmbeddings:
    """
    SVD-based embeddings using TruncatedSVD.
    
    Creates item embeddings from rating matrix decomposition.
    """
    
    def __init__(self, n_components: int = 20):
        """
        Initialize SVD Embeddings.
        
        Args:
            n_components: Number of latent factors
        """
        self.n_components = n_components
        self.svd = None
        self.user_embeddings = None
        self.item_embeddings = None
        self.scaler = StandardScaler()
        
    def fit(self, rating_matrix: np.ndarray) -> 'SVDEmbeddings':
        """
        Fit SVD model and create embeddings.
        
        Args:
            rating_matrix: User-item rating matrix
        
        Returns:
            self
        """
        n_users, n_items = rating_matrix.shape
        
        # Handle missing values by replacing with user means
        filled_matrix = rating_matrix.copy()
        for i in range(n_users):
            user_ratings = rating_matrix[i, rating_matrix[i, :] > 0]
            if len(user_ratings) > 0:
                filled_matrix[i, filled_matrix[i, :] == 0] = user_ratings.mean()
            else:
                filled_matrix[i, filled_matrix[i, :] == 0] = rating_matrix[rating_matrix > 0].mean()
        
        # Standardize
        self.scaler.fit(filled_matrix)
        scaled_matrix = self.scaler.transform(filled_matrix)
        
        # Apply SVD
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)
        self.user_embeddings = self.svd.fit_transform(scaled_matrix)
        self.item_embeddings = self.svd.components_.T
        
        return self
    
    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Get user embedding."""
        return self.user_embeddings[user_idx]
    
    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Get item embedding."""
        return self.item_embeddings[item_idx]
    
    def find_similar_items(
        self,
        item_idx: int,
        n_similar: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Find similar items using embedding cosine similarity.
        
        Args:
            item_idx: Item index
            n_similar: Number of similar items
        
        Returns:
            List of (item_idx, similarity) tuples
        """
        target = self.item_embeddings[item_idx]
        similarities = np.dot(self.item_embeddings, target)
        similarities /= (np.linalg.norm(self.item_embeddings, axis=1) * np.linalg.norm(target) + 1e-8)
        
        similarities[item_idx] = -np.inf
        top_indices = np.argsort(similarities)[::-1][:n_similar]
        
        return [(idx, similarities[idx]) for idx in top_indices]
