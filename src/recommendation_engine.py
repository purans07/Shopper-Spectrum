"""Sparse item collaborative filtering with exact support-aware neighbor ranking."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from src.data_loader import PROJECT_ROOT
from src.product_catalog import build_product_aliases, normalize_product_name, identify_non_merchandise

MODEL_DIR = PROJECT_ROOT / 'models/recommendation'
MODEL_VERSION = '1.0.0'
MAX_TOP_N = 20


@dataclass(frozen=True)
class RankingPolicy:
    """Ranking scores are similarity evidence, never purchase probabilities."""
    name: str = 'A_binary'
    weighting: str = 'binary'
    min_support: int = 1
    alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.weighting not in ('binary', 'log_frequency'):
            raise ValueError('Unknown interaction weighting.')
        if isinstance(self.min_support, bool) or not isinstance(self.min_support, int) or self.min_support < 1:
            raise ValueError('min_support must be a positive integer.')
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError('alpha must be finite and nonnegative.')


def sha256_file(path: Path) -> str:
    """SHA-256 content provenance/integrity (not authentication)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Strict portable JSON; nonfinite numbers fail rather than silently serialize."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + '\n')


def prepare_purchase_interactions(data: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """One customer/code row; invoice frequency ignores repeated lines and quantities."""
    codes = set(catalog.loc[catalog.RecommendationEligible, 'StockCode'])
    d = data.loc[data.StockCode.isin(codes) & ~identify_non_merchandise(data)]
    return d.groupby(['CustomerID', 'StockCode'], observed=True, sort=True).InvoiceNo.nunique().rename('InvoiceFrequency').reset_index()


def sparse_memory_bytes(matrix: sparse.csr_matrix) -> int:
    """Actual CSR payload including data, indices and row pointers."""
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def build_customer_product_matrix(interactions: pd.DataFrame, weighting: str = 'binary',
                                  product_codes: Iterable[str] | None = None) -> dict[str, Any]:
    """CSR with sorted customer/code alignment; no complete dense DataFrame."""
    if weighting not in ('binary', 'invoice_frequency', 'log_frequency'):
        raise ValueError('Unknown weighting.')
    if interactions.empty or interactions.duplicated(['CustomerID', 'StockCode']).any():
        raise ValueError('Expected unique nonempty customer/product interactions.')
    if not interactions.CustomerID.map(lambda x: isinstance(x, str) and bool(x.strip())).all() or not interactions.StockCode.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Identifiers must be nonblank strings.')
    frequency = interactions.InvoiceFrequency.to_numpy(dtype=np.float64)
    if not np.isfinite(frequency).all() or (frequency < 1).any() or not np.equal(frequency, np.floor(frequency)).all():
        raise ValueError('Invoice frequencies must be finite positive integers.')
    customers = sorted(interactions.CustomerID.unique())
    codes = sorted(interactions.StockCode.unique()) if product_codes is None else list(product_codes)
    if len(set(codes)) != len(codes) or not set(interactions.StockCode).issubset(codes):
        raise ValueError('Product alignment is incomplete or duplicated.')
    rows = pd.Index(customers).get_indexer(interactions.CustomerID)
    cols = pd.Index(codes).get_indexer(interactions.StockCode)
    values = np.ones(len(rows), dtype=np.int32) if weighting == 'binary' else frequency
    if weighting == 'log_frequency':
        values = np.log1p(values)
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(len(customers), len(codes)))
    matrix.sort_indices()
    dense_bytes = int(np.prod(matrix.shape)) * matrix.dtype.itemsize
    memory = sparse_memory_bytes(matrix)
    stats = {'Customers': len(customers), 'Products': len(codes), 'NonzeroInteractions': int(matrix.nnz),
             'Rows': int(matrix.shape[0]), 'Columns': int(matrix.shape[1]), 'Dtype': str(matrix.dtype),
             'Density': matrix.nnz / int(np.prod(matrix.shape)), 'Sparsity': 1 - matrix.nnz / int(np.prod(matrix.shape)),
             'DenseMemoryBytesSameDtype': dense_bytes, 'DenseFloat64Bytes': int(np.prod(matrix.shape)) * 8,
             'SparseMemoryBytes': memory, 'MemorySavingsPct': 100 * (1 - memory / dense_bytes)}
    return {'matrix': matrix, 'customers': customers, 'codes': codes, 'statistics': stats}


def build_item_customer_matrix(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """Transpose customer/products to product/customer vectors."""
    return matrix.T.tocsr()


def calculate_product_similarity(item_customers: sparse.csr_matrix, query_indices: Iterable[int] | None = None) -> sparse.csr_matrix:
    """Exact sparse normalized dot products; zero vectors have zero self-similarity.

    Pass a query batch for bounded memory on the real catalog. Full output is
    intended for tiny mathematical examples, not a dense catalog square.
    """
    if not sparse.issparse(item_customers):
        raise ValueError('Expected a SciPy sparse item/customer matrix.')
    if not np.isfinite(item_customers.data).all() or (item_customers.data < 0).any():
        raise ValueError('Interactions must be finite and nonnegative.')
    normalized = normalize(item_customers.astype(np.float64), axis=1, norm='l2', copy=True)
    q = normalized if query_indices is None else normalized[list(query_indices)]
    return (q @ normalized.T).tocsr()


def calculate_shared_customer_counts(binary: sparse.csr_matrix, query_indices: Iterable[int] | None = None) -> sparse.csr_matrix:
    """64-bit counts prevent the overflow of int8/uint8 purchases."""
    items = binary.astype(bool).astype(np.int64).T.tocsr()
    q = items if query_indices is None else items[list(query_indices)]
    return (q @ items.T).tocsr()


def rank_similar_products(query_index: int, cosine: np.ndarray, support: np.ndarray,
                         codes: list[str], normalized_names: list[str], policy: RankingPolicy,
                         top_n: int = 5) -> dict[str, np.ndarray]:
    """Scan all eligible candidates before ranking; no raw-cosine truncation.

    Order: score descending, support descending, cosine descending, code ascending.
    Prefer different normalized display names; retain duplicate-name alternatives
    only after distinct names are exhausted. Codes always remain separate items.
    """
    if not 1 <= top_n <= MAX_TOP_N:
        raise ValueError(f'top_n must be 1..{MAX_TOP_N}.')
    cosine = np.clip(np.asarray(cosine, dtype=np.float64), 0, 1)
    support = np.asarray(support, dtype=np.int64)
    valid = (cosine > 0) & (support >= policy.min_support)
    valid[query_index] = False
    indices = np.flatnonzero(valid)
    scores = cosine[indices] * support[indices] / (support[indices] + policy.alpha)
    ordered = indices[np.lexsort((np.asarray(codes)[indices], -cosine[indices], -support[indices], -scores))]
    unique, duplicate = [], []
    seen = {normalized_names[query_index]}
    for index in ordered:
        name = normalized_names[index]
        if name in seen:
            duplicate.append(index)
        else:
            unique.append(index)
            seen.add(name)
    chosen = np.asarray((unique + duplicate)[:top_n], dtype=np.int32)
    return {'indices': chosen, 'cosine': cosine[chosen], 'support': support[chosen],
            'scores': cosine[chosen] * support[chosen] / (support[chosen] + policy.alpha)}


def generate_neighbors_for_policies(binary_bundle: dict[str, Any], log_matrix: sparse.csr_matrix,
                                    catalog: pd.DataFrame, policies: list[RankingPolicy],
                                    query_indices: Iterable[int] | None = None,
                                    max_neighbors: int = MAX_TOP_N, batch_size: int = 128) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    """Compute exact bounded batches once and reuse them for all policy candidates."""
    codes = binary_bundle['codes']
    names = catalog.set_index('StockCode').loc[codes].NormalizedDescription.astype(str).tolist()
    binary = binary_bundle['matrix']
    counts = np.asarray(binary.astype(bool).sum(axis=0)).ravel().astype(np.int64)
    item_binary = binary.astype(bool).astype(np.int64).T.tocsr()
    log_norm = normalize(log_matrix.T.astype(np.float64).tocsr()) if any(p.weighting == 'log_frequency' for p in policies) else None
    queries = list(range(len(codes))) if query_indices is None else sorted(set(query_indices))
    output: dict[str, dict[int, dict[str, np.ndarray]]] = {p.name: {} for p in policies}
    for start in range(0, len(queries), batch_size):
        q = queries[start:start + batch_size]
        supports = (item_binary[q] @ item_binary.T).toarray()
        denominators = np.sqrt(counts[q, None] * counts[None, :])
        cosines = np.divide(supports, denominators, out=np.zeros_like(denominators), where=denominators > 0)
        log_cosines = (log_norm[q] @ log_norm.T).toarray() if log_norm is not None else None
        for row, query in enumerate(q):
            for policy in policies:
                cosine = log_cosines[row] if policy.weighting == 'log_frequency' else cosines[row]
                output[policy.name][query] = rank_similar_products(query, cosine, supports[row], codes, names, policy, max_neighbors)
    return output


def generate_product_neighbors(binary_bundle: dict[str, Any], log_matrix: sparse.csr_matrix,
                               catalog: pd.DataFrame, policy: RankingPolicy,
                               max_neighbors: int = MAX_TOP_N) -> dict[int, dict[str, np.ndarray]]:
    """Prepare exact ranked neighbors for every eligible item, including rare items."""
    return generate_neighbors_for_policies(binary_bundle, log_matrix, catalog, [policy], max_neighbors=max_neighbors)[policy.name]


def save_recommendation_artifacts(catalog: pd.DataFrame, bundle: dict[str, Any],
                                  neighbors: dict[int, dict[str, np.ndarray]], policy: RankingPolicy,
                                  metadata: dict[str, Any], model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """Save catalog/aliases/indices and compact neighbors; never customer identifiers."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    n = len(bundle['codes'])
    arrays = {'indices': np.full((n, MAX_TOP_N), -1, dtype=np.int32),
              'cosine': np.zeros((n, MAX_TOP_N), dtype=np.float64),
              'support': np.zeros((n, MAX_TOP_N), dtype=np.int64),
              'scores': np.zeros((n, MAX_TOP_N), dtype=np.float64)}
    for q in range(n):
        for field in arrays:
            arrays[field][q, :len(neighbors[q][field])] = neighbors[q][field]
    catalog.to_csv(model_dir / 'product_catalog.csv', index=False)
    write_json(model_dir / 'product_aliases.json', build_product_aliases(catalog))
    write_json(model_dir / 'product_index.json', {'index_to_stock_code': bundle['codes'],
                                                'stock_code_to_index': {c: i for i, c in enumerate(bundle['codes'])}})
    np.savez_compressed(model_dir / 'product_neighbors.npz', **arrays)
    config = {'model_version': MODEL_VERSION, 'max_top_n': MAX_TOP_N, 'ranking_policy': asdict(policy),
              'tie_breaking': ['ranking_score desc', 'shared_customers desc', 'cosine desc', 'StockCode asc'],
              'display_name_policy': 'Prefer distinct normalized names, then duplicate-name codes if necessary.',
              'fallback_policy': 'Optional distinct-customer popularity; separate output, null similarity/support/score.'}
    write_json(model_dir / 'recommendation_config.json', config)
    files = ['product_catalog.csv', 'product_aliases.json', 'product_index.json', 'product_neighbors.npz', 'recommendation_config.json']
    complete = {**metadata, 'model_name': 'Sparse item-based collaborative filtering', 'model_version': MODEL_VERSION,
                'algorithm': 'Exact batched normalized dot products / cosine similarity', 'interaction_weighting': policy.weighting,
                'ranking_policy': asdict(policy), 'matrix_statistics': bundle['statistics'],
                'versions': {'python': platform.python_version(), **{n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scipy', 'scikit-learn']}},
                'artifact_sha256': {f: sha256_file(model_dir / f) for f in files}}
    write_json(model_dir / 'recommendation_metadata.json', complete)
    return complete
