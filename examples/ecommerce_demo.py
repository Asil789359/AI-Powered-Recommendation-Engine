"""
E-commerce Recommendations Demo

Demonstrates the recommendation engine for product recommendations.
"""

import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.synthetic import generate_ecommerce_data
from src.data.loader import load_data, train_test_split
from src.models.collaborative_filtering import UserBasedCF, ItemBasedCF, MatrixFactorization
from src.models.embeddings import EmbeddingRecommender
from src.models.hybrid import HybridRecommender
from src.evaluation.evaluator import Evaluator
from src.utils.helpers import get_top_rated_items


def main():
    print("=" * 60)
    print("E-COMMERCE PRODUCT RECOMMENDATIONS DEMO")
    print("=" * 60)
    
    # Generate synthetic data
    print("\n1. Generating synthetic e-commerce rating data...")
    ratings_df, metadata = generate_ecommerce_data(
        n_users=100,
        n_products=50,
        n_interactions=1500,
        seed=123
    )
    
    print(f"   - Generated {len(ratings_df)} ratings")
    print(f"   - {metadata['n_users']} unique users")
    print(f"   - {metadata['n_products']} unique products")
    print(f"   - Average rating: {ratings_df['rating'].mean():.2f}")
    
    # Display some products
    products_df = metadata['items_df']
    print(f"\n   Sample products:")
    print(products_df.head(10).to_string(index=False))
    
    # Split data
    print("\n2. Splitting data into train/test sets...")
    train_df, test_df = train_test_split(ratings_df, test_size=0.2, random_state=42)
    print(f"   - Training set: {len(train_df)} ratings")
    print(f"   - Test set: {len(test_df)} ratings")
    
    # Load data and create rating matrix
    print("\n3. Loading data and creating rating matrices...")
    # Rename columns to standard format
    train_df = train_df.rename(columns={'product_id': 'item_id'})
    test_df = test_df.rename(columns={'product_id': 'item_id'})
    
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
    
    # Matrix Factorization
    print("\n[2] Matrix Factorization (SVD)")
    mf = MatrixFactorization(n_factors=20, learning_rate=0.01, regularization=0.1, n_epochs=50, verbose=False)
    mf.fit(rating_matrix)
    
    mf_results = evaluator.full_evaluation(mf)
    print(mf_results.to_string())
    models.append(("Matrix Factorization", mf))
    
    # Embedding Recommender
    print("\n[3] Embedding Recommender")
    emb = EmbeddingRecommender(embedding_dim=32, learning_rate=0.05, regularization=0.01, n_epochs=30, verbose=False)
    emb.fit(rating_matrix)
    
    emb_results = evaluator.full_evaluation(emb)
    print(emb_results.to_string())
    models.append(("Embedding", emb))
    
    # Hybrid Recommender
    print("\n[4] Hybrid Recommender")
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
    sample_user_idx = 10
    
    print(f"\nRecommendations for user {sample_user_idx}:")
    print("-" * 40)
    
    # Get user's rated products
    user_ratings = rating_matrix[sample_user_idx, :]
    rated_items = np.where(user_ratings > 0)[0]
    print(f"User has rated {len(rated_items)} products")
    
    # Show what user has already bought
    print("\nUser's rated products:")
    for item_idx in rated_items[:5]:
        item_id = mappings['idx_to_item'].get(item_idx, item_idx)
        prod_info = products_df[products_df['product_id'] == item_id]
        if len(prod_info) > 0:
            name = prod_info['name'].values[0]
            category = prod_info['category'].values[0]
            rating = user_ratings[item_idx]
            print(f"   - {name:<30} [{category}] Rating: {rating:.1f}")
    
    # Get recommendations from hybrid model
    recs = hybrid.recommend(sample_user_idx, n_recommendations=10, exclude_rated=True)
    
    print(f"\nTop 10 Product Recommendations:")
    for i, (item_idx, score) in enumerate(recs, 1):
        item_id = mappings['idx_to_item'].get(item_idx, item_idx)
        prod_info = products_df[products_df['product_id'] == item_id]
        if len(prod_info) > 0:
            name = prod_info['name'].values[0]
            category = prod_info['category'].values[0]
            price = prod_info['price'].values[0]
            print(f"   {i:2d}. {name:<30} ${price:6.2f} [{category}] (Score: {score:.2f})")
    
    # Category-based analysis
    print("\n" + "=" * 60)
    print("CATEGORY ANALYSIS")
    print("=" * 60)
    
    # Get top rated products
    top_rated = get_top_rated_items(rating_matrix, min_ratings=3, n_items=10)
    
    print(f"\nTop 10 Rated Products:")
    for i, (item_idx, avg_rating) in enumerate(top_rated, 1):
        item_id = mappings['idx_to_item'].get(item_idx, item_idx)
        prod_info = products_df[products_df['product_id'] == item_id]
        if len(prod_info) > 0:
            name = prod_info['name'].values[0]
            category = prod_info['category'].values[0]
            print(f"   {i:2d}. {name:<30} Avg: {avg_rating:.2f} [{category}]")
    
    # User similarity analysis
    print("\n" + "=" * 60)
    print("USER SIMILARITY ANALYSIS")
    print("=" * 60)
    
    # Find similar users
    similar_users = emb.get_user_similar_users(sample_user_idx, n_similar=5)
    
    print(f"\nUsers similar to user {sample_user_idx}:")
    for i, (user_idx, similarity) in enumerate(similar_users, 1):
        print(f"   {i}. User {user_idx} (Similarity: {similarity:.3f})")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
