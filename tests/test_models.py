"""Unit tests for recommendation engine models."""

import numpy as np
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.synthetic import generate_movies_data
from src.data.loader import load_data
from src.models.collaborative_filtering import UserBasedCF, ItemBasedCF, MatrixFactorization
from src.models.embeddings import EmbeddingRecommender
from src.models.hybrid import HybridRecommender
from src.evaluation.metrics import rmse, mae, precision_at_k, recall_at_k


class TestDataGeneration:
    """Test synthetic data generation."""
    
    def test_generate_movies_data(self):
        """Test movie data generation."""
        ratings_df, metadata = generate_movies_data(
            n_users=50,
            n_movies=20,
            n_interactions=500,
            seed=42
        )
        
        assert len(ratings_df) > 0
        assert 'user_id' in ratings_df.columns
        assert 'movie_id' in ratings_df.columns
        assert 'rating' in ratings_df.columns
        assert metadata['n_users'] == 50
        assert metadata['n_movies'] == 20
    
    def test_rating_range(self):
        """Test that ratings are in valid range."""
        ratings_df, _ = generate_movies_data(seed=42)
        
        assert ratings_df['rating'].min() >= 1.0
        assert ratings_df['rating'].max() <= 5.0


class TestDataLoader:
    """Test data loading utilities."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample rating data."""
        ratings_df, _ = generate_movies_data(
            n_users=20,
            n_movies=10,
            n_interactions=100,
            seed=42
        )
        ratings_df = ratings_df.rename(columns={'movie_id': 'item_id'})
        return ratings_df
    
    def test_load_data(self, sample_data):
        """Test data loading."""
        df, users, items, mappings = load_data(sample_data)
        
        assert 'user_idx' in df.columns
        assert 'item_idx' in df.columns
        assert mappings['n_users'] > 0
        assert mappings['n_items'] > 0
        assert mappings['rating_matrix'].shape[0] == mappings['n_users']
        assert mappings['rating_matrix'].shape[1] == mappings['n_items']


class TestCollaborativeFiltering:
    """Test collaborative filtering models."""
    
    @pytest.fixture
    def rating_matrix(self):
        """Create a simple rating matrix."""
        # Create a simple 10x10 rating matrix
        np.random.seed(42)
        matrix = np.random.uniform(1, 5, (10, 10))
        # Make it sparse (add zeros)
        mask = np.random.random((10, 10)) > 0.3
        matrix = matrix * mask
        return matrix
    
    def test_user_cf_fit(self, rating_matrix):
        """Test UserBasedCF fitting."""
        model = UserBasedCF(n_neighbors=5)
        model.fit(rating_matrix)
        
        assert model.rating_matrix is not None
        assert model.user_similarity is not None
    
    def test_user_cf_predict(self, rating_matrix):
        """Test UserBasedCF prediction."""
        model = UserBasedCF(n_neighbors=5)
        model.fit(rating_matrix)
        
        prediction = model.predict(0, 0)
        
        assert 1.0 <= prediction <= 5.0
    
    def test_user_cf_recommend(self, rating_matrix):
        """Test UserBasedCF recommendations."""
        model = UserBasedCF(n_neighbors=5)
        model.fit(rating_matrix)
        
        recommendations = model.recommend(0, n_recommendations=5)
        
        assert len(recommendations) <= 5
        assert all(isinstance(r, tuple) for r in recommendations)
    
    def test_item_cf_fit(self, rating_matrix):
        """Test ItemBasedCF fitting."""
        model = ItemBasedCF(n_neighbors=5)
        model.fit(rating_matrix)
        
        assert model.rating_matrix is not None
        assert model.item_similarity is not None
    
    def test_item_cf_predict(self, rating_matrix):
        """Test ItemBasedCF prediction."""
        model = ItemBasedCF(n_neighbors=5)
        model.fit(rating_matrix)
        
        prediction = model.predict(0, 0)
        
        assert 1.0 <= prediction <= 5.0
    
    def test_matrix_factorization_fit(self, rating_matrix):
        """Test MatrixFactorization fitting."""
        model = MatrixFactorization(n_factors=5, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        assert model.user_factors is not None
        assert model.item_factors is not None
    
    def test_matrix_factorization_predict(self, rating_matrix):
        """Test MatrixFactorization prediction."""
        model = MatrixFactorization(n_factors=5, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        prediction = model.predict(0, 0)
        
        assert 1.0 <= prediction <= 5.0
    
    def test_matrix_factorization_embeddings(self, rating_matrix):
        """Test MatrixFactorization embeddings."""
        model = MatrixFactorization(n_factors=5, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        user_emb = model.get_user_embedding(0)
        item_emb = model.get_item_embedding(0)
        
        assert user_emb.shape[0] == 5
        assert item_emb.shape[0] == 5


class TestEmbeddings:
    """Test embedding-based models."""
    
    @pytest.fixture
    def rating_matrix(self):
        """Create a simple rating matrix."""
        np.random.seed(42)
        matrix = np.random.uniform(1, 5, (10, 10))
        mask = np.random.random((10, 10)) > 0.3
        matrix = matrix * mask
        return matrix
    
    def test_embedding_fit(self, rating_matrix):
        """Test EmbeddingRecommender fitting."""
        model = EmbeddingRecommender(embedding_dim=10, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        assert model.user_embeddings is not None
        assert model.item_embeddings is not None
    
    def test_embedding_predict(self, rating_matrix):
        """Test EmbeddingRecommender prediction."""
        model = EmbeddingRecommender(embedding_dim=10, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        prediction = model.predict(0, 0)
        
        assert 1.0 <= prediction <= 5.0
    
    def test_embedding_recommend(self, rating_matrix):
        """Test EmbeddingRecommender recommendations."""
        model = EmbeddingRecommender(embedding_dim=10, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        recommendations = model.recommend(0, n_recommendations=5, rating_matrix=rating_matrix)
        
        assert len(recommendations) <= 5
    
    def test_find_similar_items(self, rating_matrix):
        """Test finding similar items."""
        model = EmbeddingRecommender(embedding_dim=10, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        similar = model.find_similar_items(0, n_similar=3)
        
        assert len(similar) <= 3
        assert all(isinstance(s, tuple) for s in similar)


class TestHybrid:
    """Test hybrid recommendation model."""
    
    @pytest.fixture
    def rating_matrix(self):
        """Create a simple rating matrix."""
        np.random.seed(42)
        matrix = np.random.uniform(1, 5, (10, 10))
        mask = np.random.random((10, 10)) > 0.3
        matrix = matrix * mask
        return matrix
    
    def test_hybrid_fit(self, rating_matrix):
        """Test HybridRecommender fitting."""
        model = HybridRecommender(n_factors=5, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        assert model.is_fitted
    
    def test_hybrid_predict(self, rating_matrix):
        """Test HybridRecommender prediction."""
        model = HybridRecommender(n_factors=5, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        prediction = model.predict(0, 0)
        
        assert 1.0 <= prediction <= 5.0
    
    def test_hybrid_recommend(self, rating_matrix):
        """Test HybridRecommender recommendations."""
        model = HybridRecommender(n_factors=5, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        recommendations = model.recommend(0, n_recommendations=5)
        
        assert len(recommendations) <= 5
    
    def test_component_predictions(self, rating_matrix):
        """Test getting component predictions."""
        model = HybridRecommender(n_factors=5, n_epochs=10, verbose=False)
        model.fit(rating_matrix)
        
        predictions = model.get_component_predictions(0, 0)
        
        assert 'user_cf' in predictions
        assert 'matrix_factorization' in predictions
        assert 'embeddings' in predictions
        assert 'hybrid' in predictions


class TestMetrics:
    """Test evaluation metrics."""
    
    def test_rmse(self):
        """Test RMSE calculation."""
        y_true = np.array([3, 4, 5, 2, 3])
        y_pred = np.array([3.1, 3.9, 4.8, 2.2, 3.2])
        
        result = rmse(y_true, y_pred)
        
        assert result >= 0
        assert result < 1
    
    def test_mae(self):
        """Test MAE calculation."""
        y_true = np.array([3, 4, 5, 2, 3])
        y_pred = np.array([3.1, 3.9, 4.8, 2.2, 3.2])
        
        result = mae(y_true, y_pred)
        
        assert result >= 0
        assert result < 1
    
    def test_precision_at_k(self):
        """Test Precision@K calculation."""
        recommendations = [[1, 2, 3, 4, 5], [1, 2, 3]]
        relevant_items = [{1, 2, 6}, {1, 2, 3, 4}]
        
        result = precision_at_k(recommendations, relevant_items, k=5)
        
        assert 0 <= result <= 1
    
    def test_recall_at_k(self):
        """Test Recall@K calculation."""
        recommendations = [[1, 2, 3, 4, 5], [1, 2, 3]]
        relevant_items = [{1, 2, 6}, {1, 2, 3, 4}]
        
        result = recall_at_k(recommendations, relevant_items, k=5)
        
        assert 0 <= result <= 1
    
    def test_empty_recommendations(self):
        """Test metrics with empty recommendations."""
        recommendations = [[], []]
        relevant_items = [{1, 2}, {1, 2, 3}]
        
        precision = precision_at_k(recommendations, relevant_items, k=5)
        recall = recall_at_k(recommendations, relevant_items, k=5)
        
        assert precision == 0
        assert recall == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
