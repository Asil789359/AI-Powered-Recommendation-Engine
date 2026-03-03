"""
Course/Book Recommendations Demo

Demonstrates the recommendation engine for course and book recommendations.
"""

import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.synthetic import generate_courses_data
from src.data.loader import load_data, train_test_split
from src.models.collaborative_filtering import UserBasedCF, ItemBasedCF, MatrixFactorization
from src.models.embeddings import EmbeddingRecommender
from src.models.hybrid import HybridRecommender
from src.evaluation.evaluator import Evaluator
from src.utils.helpers import get_popular_items


def main():
    print("=" * 60)
    print("COURSE/BOOK RECOMMENDATIONS DEMO")
    print("=" * 60)
    
    # Generate synthetic data
    print("\n1. Generating synthetic course rating data...")
    ratings_df, metadata = generate_courses_data(
        n_users=100,
        n_courses=50,
        n_interactions=1500,
        seed=456
    )
    
    print(f"   - Generated {len(ratings_df)} ratings")
    print(f"   - {metadata['n_users']} unique users")
    print(f"   - {metadata['n_courses']} unique courses")
    print(f"   - Average rating: {ratings_df['rating'].mean():.2f}")
    
    # Display some courses
    courses_df = metadata['items_df']
    print(f"\n   Sample courses:")
    print(courses_df.head(10).to_string(index=False))
    
    # Split data
    print("\n2. Splitting data into train/test sets...")
    train_df, test_df = train_test_split(ratings_df, test_size=0.2, random_state=42)
    print(f"   - Training set: {len(train_df)} ratings")
    print(f"   - Test set: {len(test_df)} ratings")
    
    # Load data and create rating matrix
    print("\n3. Loading data and creating rating matrices...")
    # Rename columns to standard format
    train_df = train_df.rename(columns={'course_id': 'item_id'})
    test_df = test_df.rename(columns={'course_id': 'item_id'})
    
    train_data, users, items, mappings = load_data(train_df)
    rating_matrix = mappings['rating_matrix']
    
    print(f"   - User-item matrix shape: {rating_matrix.shape}")
    print(f"   - Sparsity: {1 - (np.count_nonzero(rating_matrix) / rating_matrix.size):.2%}")
    
    # Train and evaluate models
    print("\n4. Training and evaluating models...")
    print("-" * 60)
    
    models = []
    
    # User-Based CF
    print("\n[1] User-Based Collaborative Filtering")
    user_cf = UserBasedCF(n_neighbors=15, min_common_items=3)
    user_cf.fit(rating_matrix)
    
    evaluator = Evaluator(train_data, test_df, rating_matrix, mappings)
    user_cf_results = evaluator.full_evaluation(user_cf)
    print(user_cf_results.to_string())
    models.append(("User-Based CF", user_cf))
    
    # Item-Based CF
    print("\n[2] Item-Based Collaborative Filtering")
    item_cf = ItemBasedCF(n_neighbors=15)
    item_cf.fit(rating_matrix)
    
    item_cf_results = evaluator.full_evaluation(item_cf)
    print(item_cf_results.to_string())
    models.append(("Item-Based CF", item_cf))
    
    # Matrix Factorization
    print("\n[3] Matrix Factorization (SVD)")
    mf = MatrixFactorization(n_factors=20, learning_rate=0.01, regularization=0.1, n_epochs=50, verbose=False)
    mf.fit(rating_matrix)
    
    mf_results = evaluator.full_evaluation(mf)
    print(mf_results.to_string())
    models.append(("Matrix Factorization", mf))
    
    # Embedding Recommender
    print("\n[4] Embedding Recommender")
    emb = EmbeddingRecommender(embedding_dim=32, learning_rate=0.05, regularization=0.01, n_epochs=30, verbose=False)
    emb.fit(rating_matrix)
    
    emb_results = evaluator.full_evaluation(emb)
    print(emb_results.to_string())
    models.append(("Embedding", emb))
    
    # Hybrid Recommender
    print("\n[5] Hybrid Recommender")
    hybrid = HybridRecommender(
        n_factors=20,
        cf_weight=0.3,
        mf_weight=0.4,
        emb_weight=0.3,
        verbose=False
    )
    hybrid.fit(rating_matrix)
    
    hybrid_results = evaluator.full_evaluation(hybrid)
    print(hybrid_results.to_string())
    models.append(("Hybrid", hybrid))
    
    # Compare all models
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    all_results = []
    for name, model in models:
        result = evaluator.full_evaluation(model)
        result.index = [name]
        all_results.append(result)
    
    comparison = pd.concat(all_results)
    print(comparison.to_string())
    
    # Make recommendations for a sample user
    print("\n" + "=" * 60)
    print("SAMPLE RECOMMENDATIONS")
    print("=" * 60)
    
    # Pick a user with some ratings
    sample_user_idx = 7
    
    print(f"\nRecommendations for user {sample_user_idx}:")
    print("-" * 40)
    
    # Get user's rated courses
    user_ratings = rating_matrix[sample_user_idx, :]
    rated_items = np.where(user_ratings > 0)[0]
    print(f"User has rated {len(rated_items)} courses")
    
    # Show user's enrolled courses
    print("\nUser's enrolled courses:")
    for item_idx in rated_items[:5]:
        item_id = mappings['idx_to_item'].get(item_idx, item_idx)
        course_info = courses_df[courses_df['course_id'] == item_id]
        if len(course_info) > 0:
            title = course_info['title'].values[0]
            category = course_info['category'].values[0]
            level = course_info['level'].values[0]
            duration = course_info['duration_hours'].values[0]
            rating = user_ratings[item_idx]
            print(f"   - {title:<35} [{level}] {duration}h Rating: {rating:.1f}")
    
    # Get recommendations from hybrid model
    recs = hybrid.recommend(sample_user_idx, n_recommendations=10, exclude_rated=True)
    
    print(f"\nTop 10 Course Recommendations:")
    for i, (item_idx, score) in enumerate(recs, 1):
        item_id = mappings['idx_to_item'].get(item_idx, item_idx)
        course_info = courses_df[courses_df['course_id'] == item_id]
        if len(course_info) > 0:
            title = course_info['title'].values[0]
            category = course_info['category'].values[0]
            level = course_info['level'].values[0]
            duration = course_info['duration_hours'].values[0]
            print(f"   {i:2d}. {title:<35} [{level}] {duration}h (Score: {score:.2f})")
    
    # Category-based analysis
    print("\n" + "=" * 60)
    print("CATEGORY ANALYSIS")
    print("=" * 60)
    
    # Popular courses by category
    popular = get_popular_items(rating_matrix, n_items=20)
    
    print(f"\nMost popular courses:")
    for i, (item_idx, count) in enumerate(popular[:10], 1):
        item_id = mappings['idx_to_item'].get(item_idx, item_idx)
        course_info = courses_df[courses_df['course_id'] == item_id]
        if len(course_info) > 0:
            title = course_info['title'].values[0]
            category = course_info['category'].values[0]
            print(f"   {i:2d}. {title:<35} [{category}] ({count} ratings)")
    
    # Level-based analysis
    print("\n" + "=" * 60)
    print("LEVEL DISTRIBUTION")
    print("=" * 60)
    
    level_counts = courses_df['level'].value_counts()
    print("\nCourses by level:")
    for level, count in level_counts.items():
        print(f"   {level}: {count} courses")
    
    # Duration analysis
    print("\n" + "=" * 60)
    print("DURATION ANALYSIS")
    print("=" * 60)
    
    print(f"\nCourse duration statistics:")
    print(f"   Average: {courses_df['duration_hours'].mean():.1f} hours")
    print(f"   Min: {courses_df['duration_hours'].min()} hours")
    print(f"   Max: {courses_df['duration_hours'].max()} hours")
    
    # Find similar courses
    print("\n" + "=" * 60)
    print("COURSE SIMILARITY")
    print("=" * 60)
    
    # Get a popular course
    target_item_idx = popular[0][0]
    target_item_id = mappings['idx_to_item'].get(target_item_idx, target_item_idx)
    course_info = courses_df[courses_df['course_id'] == target_item_id]
    
    if len(course_info) > 0:
        target_title = course_info['title'].values[0]
        target_category = course_info['category'].values[0]
        print(f"\nCourses similar to '{target_title}':")
        
        similar = emb.find_similar_items(target_item_idx, n_similar=5)
        for i, (sim_idx, sim_score) in enumerate(similar, 1):
            sim_id = mappings['idx_to_item'].get(sim_idx, sim_idx)
            sim_info = courses_df[courses_df['course_id'] == sim_id]
            if len(sim_info) > 0:
                sim_title = sim_info['title'].values[0]
                sim_category = sim_info['category'].values[0]
                sim_level = sim_info['level'].values[0]
                print(f"   {i}. {sim_title:<35} [{sim_level}] (Similarity: {sim_score:.3f})")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
