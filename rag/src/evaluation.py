"""
Evaluation module for the RAG pipeline
"""
import time
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from src import RetrievalResult
from src.storage import VectorDatabase
from src.retrieval import RetrievalService
import config


@dataclass
class EvaluationQuery:
    """Represents a query for evaluation with expected results"""
    query: str
    expected_document_ids: List[str]  # Document IDs that should be retrieved
    expected_chunks: Optional[List[str]] = None  # Specific chunk IDs if available
    relevance_scores: Optional[Dict[str, float]] = None  # Manual relevance scores


@dataclass
class EvaluationResult:
    """Results of an evaluation run"""
    query: str
    retrieved_results: List[RetrievalResult]
    precision: float
    recall: float
    f1_score: float
    ndcg: Optional[float] = None
    retrieval_time: float = 0.0
    

class RAGEvaluator:
    """
    Evaluator for RAG system performance
    """
    
    def __init__(self, retrieval_service: RetrievalService):
        """
        Initialize the evaluator
        
        Args:
            retrieval_service: Retrieval service to evaluate
        """
        self.retrieval_service = retrieval_service
    
    def evaluate_single_query(self, 
                             eval_query: EvaluationQuery,
                             top_k: int = None) -> EvaluationResult:
        """
        Evaluate a single query
        
        Args:
            eval_query: Query with expected results
            top_k: Number of results to retrieve
            
        Returns:
            EvaluationResult object
        """
        if top_k is None:
            top_k = config.DEFAULT_TOP_K
        
        # Measure retrieval time
        start_time = time.time()
        retrieved_results = self.retrieval_service.retrieve_relevant_chunks(
            eval_query.query, top_k
        )
        retrieval_time = time.time() - start_time
        
        # Calculate metrics
        precision, recall = self._calculate_precision_recall(
            eval_query.expected_document_ids,
            [result.chunk.document_id for result in retrieved_results]
        )
        
        f1_score = self._calculate_f1_score(precision, recall)
        
        # Calculate NDCG if relevance scores are available
        ndcg = None
        if eval_query.relevance_scores:
            ndcg = self._calculate_ndcg(retrieved_results, eval_query.relevance_scores)
        
        return EvaluationResult(
            query=eval_query.query,
            retrieved_results=retrieved_results,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            ndcg=ndcg,
            retrieval_time=retrieval_time
        )
    
    def evaluate_multiple_queries(self, 
                                 eval_queries: List[EvaluationQuery],
                                 top_k: int = None) -> Dict[str, Any]:
        """
        Evaluate multiple queries and return aggregate metrics
        
        Args:
            eval_queries: List of evaluation queries
            top_k: Number of results to retrieve per query
            
        Returns:
            Dictionary with aggregate metrics
        """
        if not eval_queries:
            return {"error": "No queries provided"}
        
        results = []
        for eval_query in eval_queries:
            result = self.evaluate_single_query(eval_query, top_k)
            results.append(result)
        
        # Calculate aggregate metrics
        avg_precision = sum(r.precision for r in results) / len(results)
        avg_recall = sum(r.recall for r in results) / len(results)
        avg_f1 = sum(r.f1_score for r in results) / len(results)
        avg_retrieval_time = sum(r.retrieval_time for r in results) / len(results)
        
        # Calculate NDCG if available
        ndcg_scores = [r.ndcg for r in results if r.ndcg is not None]
        avg_ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else None
        
        return {
            "total_queries": len(eval_queries),
            "average_precision": avg_precision,
            "average_recall": avg_recall,
            "average_f1_score": avg_f1,
            "average_ndcg": avg_ndcg,
            "average_retrieval_time": avg_retrieval_time,
            "individual_results": [
                {
                    "query": r.query,
                    "precision": r.precision,
                    "recall": r.recall,
                    "f1_score": r.f1_score,
                    "ndcg": r.ndcg,
                    "retrieval_time": r.retrieval_time,
                    "num_retrieved": len(r.retrieved_results)
                }
                for r in results
            ]
        }
    
    def benchmark_retrieval_speed(self, 
                                 queries: List[str], 
                                 top_k: int = None,
                                 iterations: int = 3) -> Dict[str, Any]:
        """
        Benchmark retrieval speed
        
        Args:
            queries: List of queries to benchmark
            top_k: Number of results to retrieve
            iterations: Number of iterations per query
            
        Returns:
            Dictionary with timing statistics
        """
        if top_k is None:
            top_k = config.DEFAULT_TOP_K
        
        all_times = []
        
        for query in queries:
            query_times = []
            
            for _ in range(iterations):
                start_time = time.time()
                self.retrieval_service.retrieve_relevant_chunks(query, top_k)
                query_time = time.time() - start_time
                query_times.append(query_time)
            
            all_times.extend(query_times)
        
        # Calculate statistics
        avg_time = sum(all_times) / len(all_times)
        min_time = min(all_times)
        max_time = max(all_times)
        
        # Calculate percentiles
        sorted_times = sorted(all_times)
        p50 = sorted_times[len(sorted_times) // 2]
        p95 = sorted_times[int(len(sorted_times) * 0.95)]
        p99 = sorted_times[int(len(sorted_times) * 0.99)]
        
        return {
            "total_queries": len(queries) * iterations,
            "average_time": avg_time,
            "min_time": min_time,
            "max_time": max_time,
            "p50_time": p50,
            "p95_time": p95,
            "p99_time": p99,
            "queries_per_second": 1.0 / avg_time if avg_time > 0 else float('inf')
        }
    
    def _calculate_precision_recall(self, 
                                   expected: List[str], 
                                   retrieved: List[str]) -> Tuple[float, float]:
        """
        Calculate precision and recall
        
        Args:
            expected: List of expected document IDs
            retrieved: List of retrieved document IDs
            
        Returns:
            Tuple of (precision, recall)
        """
        if not retrieved:
            return 0.0, 0.0
        
        if not expected:
            return 0.0, 1.0  # No expected results, so recall is perfect
        
        expected_set = set(expected)
        retrieved_set = set(retrieved)
        
        relevant_retrieved = expected_set.intersection(retrieved_set)
        
        precision = len(relevant_retrieved) / len(retrieved_set)
        recall = len(relevant_retrieved) / len(expected_set)
        
        return precision, recall
    
    def _calculate_f1_score(self, precision: float, recall: float) -> float:
        """
        Calculate F1 score from precision and recall
        
        Args:
            precision: Precision value
            recall: Recall value
            
        Returns:
            F1 score
        """
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def _calculate_ndcg(self, 
                       retrieved_results: List[RetrievalResult],
                       relevance_scores: Dict[str, float]) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain (NDCG)
        
        Args:
            retrieved_results: Retrieved results in order
            relevance_scores: Manual relevance scores for documents
            
        Returns:
            NDCG score
        """
        import math
        
        # Calculate DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for i, result in enumerate(retrieved_results):
            doc_id = result.chunk.document_id
            relevance = relevance_scores.get(doc_id, 0.0)
            
            if i == 0:
                dcg += relevance
            else:
                dcg += relevance / math.log2(i + 1)
        
        # Calculate IDCG (Ideal DCG)
        ideal_relevances = sorted(relevance_scores.values(), reverse=True)
        idcg = 0.0
        for i, relevance in enumerate(ideal_relevances[:len(retrieved_results)]):
            if i == 0:
                idcg += relevance
            else:
                idcg += relevance / math.log2(i + 1)
        
        # Calculate NDCG
        return dcg / idcg if idcg > 0 else 0.0


def create_sample_evaluation_queries() -> List[EvaluationQuery]:
    """
    Create sample evaluation queries for testing
    
    Returns:
        List of sample EvaluationQuery objects
    """
    return [
        EvaluationQuery(
            query="What is machine learning?",
            expected_document_ids=["ml_basics.txt", "ai_overview.txt"],
            relevance_scores={
                "ml_basics.txt": 1.0,
                "ai_overview.txt": 0.8,
                "python_tutorial.txt": 0.2
            }
        ),
        EvaluationQuery(
            query="How to implement neural networks?",
            expected_document_ids=["neural_networks.txt", "deep_learning.txt"],
            relevance_scores={
                "neural_networks.txt": 1.0,
                "deep_learning.txt": 0.9,
                "ml_basics.txt": 0.5
            }
        )
    ]


def run_simple_evaluation(retrieval_service: RetrievalService) -> Dict[str, Any]:
    """
    Run a simple evaluation with sample queries
    
    Args:
        retrieval_service: Retrieval service to evaluate
        
    Returns:
        Evaluation results
    """
    evaluator = RAGEvaluator(retrieval_service)
    sample_queries = create_sample_evaluation_queries()
    
    # Note: This will only work if you have documents with these names
    # In practice, you'd create evaluation queries based on your actual documents
    results = evaluator.evaluate_multiple_queries(sample_queries)
    
    return results