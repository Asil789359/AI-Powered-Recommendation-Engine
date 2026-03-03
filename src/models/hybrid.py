"""Hybrid recommendation model combining multiple approaches."""

import numpy as np
from typing import Tuple, List, Optional
from src.models.collaborative_filtering import UserBasedCF, ItemBasedCF, MatrixFactorization
from src.models.embeddings import EmbeddingRecommender


class HybridRecommender:
    """
    Hybrid recommender combining collaborative filtering and embedding-based methods.
    
    Uses weighted combination of multiple recommendation approaches.
    """
    
    def __init__(
        self,
        n_factors: int = 20,
        cf_weight: float = 0.4,
        mf_weight: float = 0.3,
        emb_weight: float = 0.3,
        learning_rate: float = 0.01,
        regularization: float = 0.1,
        n_epochs: int = 100,
        verbose: bool = True
    ):
        """
        Initialize Hybrid Recommender.
        
        Args:
            n_factors: Number of latent factors for matrix factorization
            cf_weight: Weight for user-based CF predictions
            mf_weight: Weight for matrix factorization predictions
            emb_weight: Weight for embedding-based predictions
            learning_rate: Learning rate for MF training
            regularization: Regularization for MF training
            n_epochs: Number of training epochs
            verbose: Print training progress
        """
        self.n_factors = n_factors
        self.cf_weight = cf_weight
        self.mf_weight = mf_weight
        self.emb_weight = emb_weight
        
        # Initialize component models
        self.user_cf = UserBasedCF(n_neighbors=10)
        self.item_cf = ItemBasedCF(n_neighbors=10)
        self.mf = MatrixFactorization(
            n_factors=n_factors,
            learning_rate=learning_rate,
            regularization=regularization,
            n_epochs=n_epochs,
            verbose=verbose
        )
        self.emb = EmbeddingRecommender(
            embedding_dim=n_factors,
            learning_rate=learning_rate,
            regularization=regularization,
            n_epochs=n_epochs,
            verbose=False
        )
        
        self.rating_matrix = None
        self.is_fitted = False
        
    def fit(self, rating_matrix: np.ndarray) -> 'HybridRecommender':
        """
        Train all component models.
        
        Args:
            rating_matrix: User-item rating matrix
        
        Returns:
            self
        """
        self.rating_matrix = rating_matrix.copy()
        
        if self.verbose:
            print("Training User-Based CF...")
        self.user_cf.fit(rating_matrix)
        
        if self.verbose:
            print("Training Item-Based CF...")
        self.item_cf.fit(rating_matrix)
        
        if self.verbose:
            print("Training Matrix Factorization...")
        self.mf.fit(rating_matrix)
        
        if self.verbose:
            print("Training Embedding Model...")
        self.emb.fit(rating_matrix)
        
        self.is_fitted = True
        
        if self.verbose:
            print("Hybrid model training complete!")
        
        return self
    
    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating using weighted combination.
        
        Args:
            user_idx: User index
            item_idx: Item index
        
        Returns:
            Predicted rating
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get predictions from each model
        cf_pred = self.user_cf.predict(user_idx, item_idx)
        mf_pred = self.mf.predict(user_idx, item_idx)
        emb_pred = self.emb.predict(user_idx, item_idx)
        
        # Weighted combination
        prediction = (self.cf_weight * cf_pred + 
                     self.mf_weight * mf_pred + 
                     self.emb_weight * emb_pred)
        
        return np.clip(prediction, 1.0, 5.0)
    
    def recommend(
        self,
        user_idx: int,
        n_recommendations: int = 10,
        exclude_rated: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.
        
        Args:
            user_idx: User index
            n_recommendations: Number of recommendations
            exclude_rated: Whether to exclude already rated items
        
        Returns:
            List of (item_idx, predicted_rating) tuples
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_items = self.rating_matrix.shape[1]
        
        # Get items to score
        if exclude_rated:
            rated_items = set(np.where(self.rating_matrix[user_idx] > 0)[0])
            items_to_score = [i for i in range(n_items) if i not in rated_items]
        else:
            items_to_score = list(range(n_items))
        
        # Score items using hybrid prediction
        scores = []
        for item_idx in items_to_score:
            score = self.predict(user_idx, item_idx)
            scores.append((item_idx, score))
        
        # Sort by score
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:n_recommendations]
    
    def get_component_predictions(
        self,
        user_idx: int,
        item_idx: int
    ) -> dict:
        """
        Get predictions from each component model.
        
        Args:
            user_idx: User index
            item_idx: Item index
        
        Returns:
            Dictionary with predictions from each model
        """
        return {
            'user_cf': self.user_cf.predict(user_idx, item_idx),
            'item_cf': self.item_cf.predict(user_idx, item_idx),
            'matrix_factorization': self.mf.predict(user_idx, item_idx),
            'embeddings': self.emb.predict(user_idx, item_idx),
            'hybrid': self.predict(user_idx, item_idx)
        }
    
    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Get user embedding from embedding model."""
        return self.emb.get_user_embedding(user_idx)
    
    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Get item embedding from embedding model."""
        return self.emb.get_item_embedding(item_idx)


class WeightedHybridRecommender(HybridRecommender):
    """
    Weighted hybrid that learns optimal weights from data.
    
    Extends base HybridRecommender with learned weights.
    """
    
    def __init__(self, *args, **kwargs):
        """Initialize weighted hybrid recommender."""
        super().__init__(*args, **kwargs)
        self.learned_weights = None
        
    def fit_with_weights(
        self,
        rating_matrix: np.ndarray,
        validation_matrix: Optional[np.ndarray] = None
    ) -> 'WeightedHybridRecommender':
        """
        Fit model and optimize weights using validation data.
        
        Args:
            rating_matrix: Training rating matrix
            validation_matrix: Validation rating matrix for weight optimization
        
        Returns:
            self
        """
        # First fit all components
        self.fit(rating_matrix)
        
        # If validation matrix provided, optimize weights
        if validation_matrix is not None:
            self._optimize_weights(rating_matrix, validation_matrix)
        
        return self
    
    def _optimize_weights(
        self,
        train_matrix: np.ndarray,
        val_matrix: np.ndarray,
        n_iterations: int = 50
    ):
        """Optimize combination weights to minimize RMSE on validation set."""
        from src.evaluation.metrics import rmse
        
        best_weights = [self.cf_weight, self.mf_weight, self.emb_weight]
        best_error = float('inf')
        
        for _ in range(n_iterations):
            # Random weight adjustments
            weights = np.random.dirichlet([1, 1, 1])
            
            # Temporarily set weights
            old_weights = [self.cf_weight, self.mf_weight, self.emb_weight]
            self.cf_weight, self.mf_weight, self.emb_weight = weights
            
            # Evaluate on validation set
            errors = []
            for i in range(val_matrix.shape[0]):
                for j in range(val_matrix.shape[1]):
                    if val_matrix[i, j] > 0:
                        pred = self.predict(i, j)
                        errors.append((val_matrix[i, j] - pred) ** 2)
            
            if errors:
                error = np.sqrt(np.mean(errors))
                
                if error < best_error:
                    best_error = error
                    best_weights = weights.copy()
        
        # Set best weights
        self.cf_weight, self.mf_weight, self.emb_weight = best_weights
        self.learned_weights = best_weights
        
        if self.verbose:
            print(f"Optimized weights: CF={best_weights[0]:.3f}, MF={best_weights[1]:.3f}, Emb={best_weights[2]:.3f}")
