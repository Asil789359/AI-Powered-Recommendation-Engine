"""Evaluation metrics for recommendation systems."""

import numpy as np
from typing import List, Dict, Set, Optional


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Square Error.
    
    Args:
        y_true: True ratings
        y_pred: Predicted ratings
    
    Returns:
        RMSE value
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.
    
    Args:
        y_true: True ratings
        y_pred: Predicted ratings
    
    Returns:
        MAE value
    """
    return np.mean(np.abs(y_true - y_pred))


def precision_at_k(
    recommendations: List[List[int]],
    relevant_items: List[Set[int]],
    k: int = 10
) -> float:
    """
    Precision at K.
    
    Measures the fraction of recommended items that are relevant.
    
    Args:
        recommendations: List of recommended item lists (per user)
        relevant_items: List of sets of relevant items (per user)
        k: Number of recommendations to consider
    
    Returns:
        Precision@K
    """
    if len(recommendations) != len(relevant_items):
        raise ValueError("Number of users must match")
    
    if len(recommendations) == 0:
        return 0.0
    
    precisions = []
    for recs, rel in zip(recommendations, relevant_items):
        if len(recs) == 0:
            continue
        
        top_k = set(recs[:k])
        relevant_in_top_k = len(top_k & rel)
        precisions.append(relevant_in_top_k / k)
    
    return np.mean(precisions) if precisions else 0.0


def recall_at_k(
    recommendations: List[List[int]],
    relevant_items: List[Set[int]],
    k: int = 10
) -> float:
    """
    Recall at K.
    
    Measures the fraction of relevant items that were recommended.
    
    Args:
        recommendations: List of recommended item lists (per user)
        relevant_items: List of sets of relevant items (per user)
        k: Number of recommendations to consider
    
    Returns:
        Recall@K
    """
    if len(recommendations) != len(relevant_items):
        raise ValueError("Number of users must match")
    
    if len(recommendations) == 0:
        return 0.0
    
    recalls = []
    for recs, rel in zip(recommendations, relevant_items):
        if len(rel) == 0:
            continue
        
        top_k = set(recs[:k])
        relevant_in_top_k = len(top_k & rel)
        recalls.append(relevant_in_top_k / len(rel))
    
    return np.mean(recalls) if recalls else 0.0


def f1_score_at_k(
    recommendations: List[List[int]],
    relevant_items: List[Set[int]],
    k: int = 10
) -> float:
    """
    F1 Score at K.
    
    Harmonic mean of Precision@K and Recall@K.
    
    Args:
        recommendations: List of recommended item lists (per user)
        relevant_items: List of sets of relevant items (per user)
        k: Number of recommendations to consider
    
    Returns:
        F1@K
    """
    precision = precision_at_k(recommendations, relevant_items, k)
    recall = recall_at_k(recommendations, relevant_items, k)
    
    if precision + recall == 0:
        return 0.0
    
    return 2 * (precision * recall) / (precision + recall)


def ndcg_at_k(
    recommendations: List[List[int]],
    relevance_scores: List[List[float]],
    k: int = 10
) -> float:
    """
    Normalized Discounted Cumulative Gain at K.
    
    Args:
        recommendations: List of recommended item lists
        relevance_scores: List of relevance score lists
        k: Number of recommendations
    
    Returns:
        NDCG@K
    """
    ndcgs = []
    
    for recs, rels in zip(recommendations, relevance_scores):
        if len(recs) == 0 or len(rels) == 0:
            continue
        
        # Compute DCG
        dcg = 0.0
        for i, item in enumerate(recs[:k]):
            rel = rels[item] if item < len(rels) else 0.0
            dcg += rel / np.log2(i + 2)  # i+2 because i is 0-indexed
        
        # Compute IDCG
        ideal_rels = sorted(rels, reverse=True)[:k]
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))
        
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)
    
    return np.mean(ndcgs) if ndcgs else 0.0


def coverage(
    recommendations: List[List[int]],
    all_items: Set[int]
) -> float:
    """
    Catalog coverage.
    
    Percentage of items that are recommended to at least one user.
    
    Args:
        recommendations: List of recommended item lists
        all_items: Set of all available items
    
    Returns:
        Coverage ratio (0 to 1)
    """
    recommended_items = set()
    for recs in recommendations:
        recommended_items.update(recs)
    
    return len(recommended_items) / len(all_items) if len(all_items) > 0 else 0.0


def diversity(
    recommendations: List[List[int]],
    similarity_matrix: np.ndarray
) -> float:
    """
    Intra-list diversity.
    
    Measures diversity within a user's recommendation list.
    
    Args:
        recommendations: List of recommended item lists
        similarity_matrix: Item similarity matrix
    
    Returns:
        Average diversity score
    """
    diversities = []
    
    for recs in recommendations:
        if len(recs) <= 1:
            continue
        
        # Compute average dissimilarity
        total_dissimilarity = 0
        n_pairs = 0
        
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                sim = similarity_matrix[recs[i], recs[j]]
                total_dissimilarity += (1 - sim)
                n_pairs += 1
        
        if n_pairs > 0:
            diversities.append(total_dissimilarity / n_pairs)
    
    return np.mean(diversities) if diversities else 0.0


def map_at_k(
    recommendations: List[List[int]],
    relevant_items: List[Set[int]],
    k: int = 10
) -> float:
    """
    Mean Average Precision at K.
    
    Args:
        recommendations: List of recommended item lists
        relevant_items: List of sets of relevant items
        k: Number of recommendations
    
    Returns:
        MAP@K
    """
    aps = []
    
    for recs, rel in zip(recommendations, relevant_items):
        if len(rel) == 0:
            continue
        
        hits = 0
        sum_precision = 0.0
        
        for i, item in enumerate(recs[:k]):
            if item in rel:
                hits += 1
                sum_precision += hits / (i + 1)
        
        ap = sum_precision / min(len(rel), k) if len(rel) > 0 else 0.0
        aps.append(ap)
    
    return np.mean(aps) if aps else 0.0


def calculate_all_metrics(
    model,
    train_matrix: np.ndarray,
    test_matrix: np.ndarray,
    k: int = 10
) -> Dict[str, float]:
    """
    Calculate all evaluation metrics.
    
    Args:
        model: Fitted recommendation model
        train_matrix: Training user-item matrix
        test_matrix: Test user-item matrix
        k: Number of recommendations
    
    Returns:
        Dictionary of metric names and values
    """
    n_users, n_items = test_matrix.shape
    
    # Get predictions for test set
    y_true = []
    y_pred = []
    
    for i in range(n_users):
        for j in range(n_items):
            if test_matrix[i, j] > 0:
                pred = model.predict(i, j)
                y_true.append(test_matrix[i, j])
                y_pred.append(pred)
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calculate rating metrics
    metrics = {
        'rmse': rmse(y_true, y_pred),
        'mae': mae(y_true, y_pred),
    }
    
    # Calculate ranking metrics
    recommendations = []
    relevant_items = []
    
    for i in range(n_users):
        # Get test items for this user
        test_items = set(np.where(test_matrix[i] > 0)[0])
        
        if len(test_items) > 0:
            # Get recommendations
            recs = model.recommend(i, n_recommendations=k, exclude_rated=True)
            rec_items = [item for item, _ in recs]
            
            recommendations.append(rec_items)
            relevant_items.append(test_items)
    
    if len(recommendations) > 0:
        metrics['precision_at_k'] = precision_at_k(recommendations, relevant_items, k)
        metrics['recall_at_k'] = recall_at_k(recommendations, relevant_items, k)
        metrics['f1_at_k'] = f1_score_at_k(recommendations, relevant_items, k)
        metrics['map_at_k'] = map_at_k(recommendations, relevant_items, k)
    
    return metrics
