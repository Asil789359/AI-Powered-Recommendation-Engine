"""Synthetic data generation for recommendation systems."""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List


def generate_movies_data(
    n_users: int = 100,
    n_movies: int = 50,
    n_interactions: int = 2000,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict]:
    """
    Generate synthetic movie rating data.
    
    Args:
        n_users: Number of unique users
        n_movies: Number of unique movies
        n_interactions: Number of user-movie interactions
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (ratings DataFrame, metadata dict)
    """
    np.random.seed(seed)
    
    # Movie genres
    genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Sci-Fi', 'Romance', 'Thriller', 'Animation']
    
    # Generate movie metadata
    movies = []
    base_titles = [
        "The Great Adventure", "Love in Paris", "Dark Night", "Space Odyssey",
        "Funny Business", "Mystery River", "Hero's Journey", "Lost World",
        "The Last Stand", "Ocean's Depth", "Mountain High", "City Lights",
        "Desert Storm", "Arctic Expedition", "Tropical Paradise", "Haunted House",
        "Secret Agent", "Royal Wedding", "Wild West", "Future World"
    ]
    
    for i in range(n_movies):
        title = f"{base_titles[i % len(base_titles)]} {i // len(base_titles) + 1}" if i >= len(base_titles) else base_titles[i]
        movies.append({
            'movie_id': i,
            'title': title,
            'genre': np.random.choice(genres),
            'year': np.random.randint(1990, 2024)
        })
    
    movies_df = pd.DataFrame(movies)
    
    # Generate user-movie interactions
    interactions = []
    for _ in range(n_interactions):
        user_id = np.random.randint(0, n_users)
        movie_id = np.random.randint(0, n_movies)
        
        # Rating influenced by user preference patterns (simulate realistic ratings)
        base_rating = np.random.normal(3.5, 1.0)
        rating = np.clip(base_rating, 1.0, 5.0)
        
        interactions.append({
            'user_id': user_id,
            'movie_id': movie_id,
            'rating': round(rating, 1),
            'timestamp': np.random.randint(1600000000, 1700000000)
        })
    
    # Remove duplicates (keep last interaction)
    ratings_df = pd.DataFrame(interactions)
    ratings_df = ratings_df.drop_duplicates(subset=['user_id', 'movie_id'], keep='last')
    
    metadata = {
        'domain': 'movies',
        'item_name': 'movie',
        'n_users': n_users,
        'n_items': n_movies,
        'items_df': movies_df
    }
    
    return ratings_df, metadata


def generate_ecommerce_data(
    n_users: int = 100,
    n_products: int = 50,
    n_interactions: int = 2000,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict]:
    """
    Generate synthetic e-commerce product rating data.
    
    Args:
        n_users: Number of unique users
        n_products: Number of unique products
        n_interactions: Number of user-product interactions
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (ratings DataFrame, metadata dict)
    """
    np.random.seed(seed)
    
    # Product categories
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books', 'Toys', 'Beauty', 'Food']
    
    # Generate product metadata
    products = []
    base_names = [
        "Wireless Headphones", "Smart Watch", "Laptop Stand", "USB Cable", "Phone Case",
        "Running Shoes", "Yoga Mat", "Coffee Maker", "Blender", "Desk Lamp",
        "Bookshelf", "Plant Pot", "Backpack", "Sunglasses", "Watch Band",
        "Water Bottle", "Mouse Pad", "Keyboard", "Monitor", "Speaker"
    ]
    
    for i in range(n_products):
        name = f"{base_names[i % len(base_names)]} {chr(65 + i // len(base_names))}" if i >= len(base_names) else base_names[i]
        products.append({
            'product_id': i,
            'name': name,
            'category': np.random.choice(categories),
            'price': round(np.random.uniform(10, 500), 2)
        })
    
    products_df = pd.DataFrame(products)
    
    # Generate user-product interactions
    interactions = []
    for _ in range(n_interactions):
        user_id = np.random.randint(0, n_users)
        product_id = np.random.randint(0, n_products)
        
        # Rating with slight positive bias for purchased items
        base_rating = np.random.normal(3.8, 0.9)
        rating = np.clip(base_rating, 1.0, 5.0)
        
        interactions.append({
            'user_id': user_id,
            'product_id': product_id,
            'rating': round(rating, 1),
            'timestamp': np.random.randint(1600000000, 1700000000)
        })
    
    # Remove duplicates
    ratings_df = pd.DataFrame(interactions)
    ratings_df = ratings_df.drop_duplicates(subset=['user_id', 'product_id'], keep='last')
    
    metadata = {
        'domain': 'ecommerce',
        'item_name': 'product',
        'n_users': n_users,
        'n_items': n_products,
        'items_df': products_df
    }
    
    return ratings_df, metadata


def generate_courses_data(
    n_users: int = 100,
    n_courses: int = 50,
    n_interactions: int = 2000,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict]:
    """
    Generate synthetic course/book rating data.
    
    Args:
        n_users: Number of unique users
        n_courses: Number of unique courses
        n_interactions: Number of user-course interactions
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (ratings DataFrame, metadata dict)
    """
    np.random.seed(seed)
    
    # Course categories
    categories = ['Programming', 'Data Science', 'Business', 'Design', 'Marketing', 
                  'Personal Development', 'Language', 'Music']
    
    # Generate course metadata
    courses = []
    base_titles = [
        "Python Fundamentals", "Machine Learning", "Web Development", "Data Analysis",
        "UX Design", "Digital Marketing", "Leadership", "Communication",
        "React JS", "Deep Learning", "SQL Database", "Cloud Computing",
        "Project Management", "Creative Writing", "Public Speaking", "Excel",
        "iOS Development", "Blockchain", "Cybersecurity", "AI Basics"
    ]
    
    for i in range(n_courses):
        title = f"{base_titles[i % len(base_titles)]} - Level {i // len(base_titles) + 1}" if i >= len(base_titles) else base_titles[i]
        courses.append({
            'course_id': i,
            'title': title,
            'category': np.random.choice(categories),
            'duration_hours': np.random.randint(1, 50),
            'level': np.random.choice(['Beginner', 'Intermediate', 'Advanced'])
        })
    
    courses_df = pd.DataFrame(courses)
    
    # Generate user-course interactions
    interactions = []
    for _ in range(n_interactions):
        user_id = np.random.randint(0, n_users)
        course_id = np.random.randint(0, n_courses)
        
        # Higher ratings for courses (people tend to rate courses they enrolled in)
        base_rating = np.random.normal(4.0, 0.8)
        rating = np.clip(base_rating, 1.0, 5.0)
        
        interactions.append({
            'user_id': user_id,
            'course_id': course_id,
            'rating': round(rating, 1),
            'timestamp': np.random.randint(1600000000, 1700000000)
        })
    
    # Remove duplicates
    ratings_df = pd.DataFrame(interactions)
    ratings_df = ratings_df.drop_duplicates(subset=['user_id', 'course_id'], keep='last')
    
    metadata = {
        'domain': 'courses',
        'item_name': 'course',
        'n_users': n_users,
        'n_items': n_courses,
        'items_df': courses_df
    }
    
    return ratings_df, metadata
