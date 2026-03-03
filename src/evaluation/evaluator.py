"""Model evaluation framework for recommendation systems."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from src.evaluation.metrics import (
    rmse, mae, precision_at_k, recall_at_k, f1_score_at_k, 
    coverage, map_at_k, ndcg_at_k
)


class Evaluator:
    """
    Comprehensive evaluator for recommendation models.
    
    Provides methods for evaluating models on various metrics.
    """
    
    def __init__(
        self,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        rating_matrix: np.ndarray,
        mappings: dict
    ):
        """
        Initialize evaluator.
        
        Args:
            train_data: Training data DataFrame
            test_data: Test data DataFrame
            rating_matrix: User-item rating matrix
            mappings: Dictionary with user/item mappings
        """
        self.train_data = train_data
        self.test_data = test_data
        self.rating_matrix = rating_matrix
        self.mappings = mappings
        self.n_users = mappings['n_users']
        self.n_items = mappings['n_items']
        
        # Create test matrix
        self.test_matrix = np.zeros((self.n_users, self.n_items))
        for _, row in test_data.iterrows():
            if row['user_idx'] < self.n_users and row['item_idx'] < self.n_items:
                self.test_matrix[int(row['user_idx']), int(row['item_idx'])] = row['rating']
    
    def evaluate_rating(self, model) -> Dict[str, float]:
        """
        Evaluate model on rating prediction metrics.
        
        Args:
            model: Fitted recommendation model
        
        Returns:
            Dictionary with RMSE and MAE
        """
        y_true = []
        y_pred = []
        
        for _, row in self.test_data.iterrows():
            user_idx = int(row['user_idx'])
            item_idx = int(row['item_idx'])
            true_rating = row['rating']
            
            if user_idx < self.n_users and item_idx < self.n_items:
                pred = model.predict(user_idx, item_idx)
                y_true.append(true_rating)
                y_pred.append(pred)
        
        return {
            'rmse': rmse(np.array(y_true), np.array(y_pred)),
            'mae': mae(np.array(y_true), np.array(y_pred))
        }
    
    def evaluate_ranking(
        self,
        model,
        k_values: List[int] = [5, 10, 20]
    ) -> Dict[str, float]:
        """
        Evaluate model on ranking metrics.
        
        Args:
            model: Fitted recommendation model
            k_values: List of K values for metrics
        
        Returns:
            Dictionary with ranking metrics at each K
        """
        results = {}
        
        # Get recommendations for each user
        all_recommendations = []
        all_relevant_items = []
        
        for user_idx in range(self.n_users):
            # Get test items for this user (relevant items)
            relevant = set(np.where(self.test_matrix[user_idx] > 0)[0])
            
            if len(relevant) == 0:
                continue
            
            # Get recommendations (excluding already rated items in training)
            recs = model.recommend(
                user_idx, 
                n_recommendations=max(k_values),
                exclude_rated=True,
                rating_matrix=self.rating_matrix
            )
            rec_items = [item for item, _ in recs]
            
            all_recommendations.append(rec_items)
            all_relevant_items.append(relevant)
        
        # Calculate metrics at each K
        for k in k_values:
            results[f'precision@{k}'] = precision_at_k(
                all_recommendations, all_relevant_items, k
            )
            results[f'recall@{k}'] = recall_at_k(
                all_recommendations, all_relevant_items, k
            )
            results[f'f1@{k}'] = f1_score_at_k(
                all_recommendations, all_relevant_items, k
            )
            results[f'map@{k}'] = map_at_k(
                all_recommendations, all_relevant_items, k
            )
        
        return results
    
    def evaluate_coverage(self, model, k: int = 10) -> Dict[str, float]:
        """
        Evaluate catalog coverage.
        
        Args:
            model: Fitted recommendation model
            k: Number of recommendations per user
        
        Returns:
            Dictionary with coverage metrics
        """
        all_items = set(range(self.n_items))
        recommendations = []
        
        for user_idx in range(self.n_users):
            recs = model.recommend(user_idx, n_recommendations=k)
            rec_items = [item for item, _ in recs]
            recommendations.append(rec_items)
        
        return {
            f'coverage@{k}': coverage(recommendations, all_items)
        }
    
    def full_evaluation(
        self,
        model,
        k_values: List[int] = [5, 10, 20]
    ) -> pd.DataFrame:
        """
        Run complete evaluation suite.
        
        Args:
            model: Fitted recommendation model
            k_values: List of K values for ranking metrics
        
        Returns:
            DataFrame with all metrics
        """
        results = {}
        
        # Rating metrics
        rating_metrics = self.evaluate_rating(model)
        results.update(rating_metrics)
        
        # Ranking metrics
        ranking_metrics = self.evaluate_ranking(model, k_values)
        results.update(ranking_metrics)
        
        # Coverage metrics
        coverage_metrics = self.evaluate_coverage(model, k=k_values[-1])
        results.update(coverage_metrics)
        
        # Convert to DataFrame
        return pd.DataFrame([results], index=[model.__class__.__name__])
    
    def compare_models(
        self,
        models: List[Tuple[str, object]],
        k_values: List[int] = [5, 10, 20]
    ) -> pd.DataFrame:
        """
        Compare multiple models.
        
        Args:
            models: List of (name, model) tuples
            k_values: List of K values for ranking metrics
        
        Returns:
            DataFrame comparing all models
        """
        results = []
        
        for name, model in models:
            print(f"Evaluating {name}...")
            metrics = self.full_evaluation(model, k_values)
            metrics.index = [name]
            results.append(metrics)
        
        return pd.concat(results)
    
    def get_user_recommendations(
        self,
        model,
        user_id: int,
        n_recommendations: int = 10,
        exclude_rated: bool = True
    ) -> List[Dict]:
        """
        Get recommendations for a specific user.
        
        Args:
            model: Fitted recommendation model
            user_id: User ID
            n_recommendations: Number of recommendations
            exclude_rated: Whether to exclude rated items
        
        Returns:
            List of recommendation dictionaries
        """
        # Convert user_id to user_idx
        user_to_idx = self.mappings['user_to_idx']
        idx_to_item = self.mappings['idx_to_item']
        
        if user_id not in user_to_idx:
            return []
        
        user_idx = user_to_idx[user_id]
        
        # Get recommendations
        recs = model.recommend(
            user_idx,
            n_recommendations=n_recommendations,
            exclude_rated=exclude_rated,
            rating_matrix=self.rating_matrix
        )
        
        # Convert to list of dicts
        recommendations = []
        for item_idx, score in recs:
            item_id = idx_to_item.get(item_idx, item_idx)
            recommendations.append({
                'item_id': item_id,
                'item_idx': item_idx,
                'score': score
            })
        
        return recommendations


class CrossValidator:
    """
    K-Fold cross-validation for recommendation models.
    """
    
    def __init__(
        self,
        ratings_df: pd.DataFrame,
        n_folds: int = 5,
        test_size: float = 0.2
    ):
        """
        Initialize cross-validator.
        
        Args:
            ratings_df: Ratings DataFrame
            n_folds: Number of folds
            test_size: Test set proportion per fold
        """
        self.ratings_df = ratings_df
        self.n_folds = n_folds
        self.test_size = test_size
    
    def run(
        self,
        model_class,
        model_params: dict,
        k_values: List[int] = [5, 10]
    ) -> pd.DataFrame:
        """
        Run cross-validation.
        
        Args:
            model_class: Model class to evaluate
            model_params: Parameters for model initialization
            k_values: K values for ranking metrics
        
        Returns:
            DataFrame with results from each fold
        """
        from sklearn.model_selection import KFold
        
        results = []
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(self.ratings_df)):
            print(f"\n=== Fold {fold + 1}/{self.n_folds} ===")
            
            # Split data
            train_df = self.ratings_df.iloc[train_idx]
            test_df = self.ratings_df.iloc[test_idx]
            
            # Load data
            from src.data.loader import load_data
            _, _, _, mappings = load_data(train_df)
            
            # Create rating matrix
            rating_matrix = mappings['rating_matrix']
            
            # Train model
            model = model_class(**model_params)
            model.fit(rating_matrix)
            
            # Evaluate
            evaluator = Evaluator(train_df, test_df, rating_matrix, mappings)
            fold_results = evaluator.full_evaluation(model, k_values)
            fold_results['fold'] = fold + 1
            
            results.append(fold_results)
        
        return pd.concat(results, ignore_index=True)
