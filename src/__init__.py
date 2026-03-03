"""
AI-Powered Recommendation Engine

A flexible recommender system supporting movies/music, e-commerce products,
and courses/books using collaborative filtering, embeddings, and evaluation metrics.
"""

__version__ = "1.0.0"

from src.data.synthetic import generate_movies_data, generate_ecommerce_data, generate_courses_data
from src.data.loader import load_data, train_test_split
from src.models.collaborative_filtering import UserBasedCF, ItemBasedCF, MatrixFactorization
from src.models.embeddings import EmbeddingRecommender
from src.models.hybrid import HybridRecommender
from src.evaluation.evaluator import Evaluator

__all__ = [
    "generate_movies_data",
    "generate_ecommerce_data", 
    "generate_courses_data",
    "load_data",
    "train_test_split",
    "UserBasedCF",
    "ItemBasedCF",
    "MatrixFactorization",
    "EmbeddingRecommender",
    "HybridRecommender",
    "Evaluator",
]
