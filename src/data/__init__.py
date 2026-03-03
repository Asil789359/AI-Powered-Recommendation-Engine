"""Data module for loading and generating datasets."""

from src.data.synthetic import generate_movies_data, generate_ecommerce_data, generate_courses_data
from src.data.loader import load_data, train_test_split

__all__ = [
    "generate_movies_data",
    "generate_ecommerce_data",
    "generate_courses_data",
    "load_data",
    "train_test_split",
]
