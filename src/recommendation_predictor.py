"""Read-only, cached recommendation inference for future application integration."""
from __future__ import annotations

from functools import lru_cache
import io
import json
from pathlib import Path
from typing import Any
import hashlib
import zipfile

import numpy as np
import pandas as pd

from src.product_catalog import build_product_aliases, resolve_product_query, search_products
from src.recommendation_engine import MODEL_DIR, MODEL_VERSION, MAX_TOP_N, RankingPolicy

FILES = ('recommendation_metadata.json', 'product_catalog.csv', 'product_aliases.json',
         'product_index.json', 'product_neighbors.npz', 'recommendation_config.json')


class RecommendationArtifactError(ValueError):
    """Missing, corrupt or inconsistent local recommender artifacts."""


def _json_bytes(data: bytes) -> Any:
    def invalid(value: str) -> None:
        raise ValueError(f'Invalid JSON number: {value}')
    return json.loads(data, parse_constant=invalid)


@lru_cache(maxsize=4)
def _load_bundle(directory: str, signature: tuple) -> dict[str, Any]:
    """Signature changes invalidate cache; hashes verified on each actual load."""
    folder = Path(directory)
    try:
        contents = {name: (folder / name).read_bytes() for name in FILES}
        metadata = _json_bytes(contents['recommendation_metadata.json'])
        for name in FILES[1:]:
            if hashlib.sha256(contents[name]).hexdigest() != metadata['artifact_sha256'][name]:
                raise ValueError(f'Checksum mismatch: {name}')
        config = _json_bytes(contents['recommendation_config.json'])
        if metadata['model_version'] != MODEL_VERSION or config['model_version'] != MODEL_VERSION:
            raise ValueError('Unsupported recommendation model version.')
        policy = RankingPolicy(**config['ranking_policy'])
        if config['ranking_policy'] != metadata['ranking_policy'] or config['max_top_n'] != MAX_TOP_N:
            raise ValueError('Configuration and metadata disagree.')
        catalog = pd.read_csv(io.BytesIO(contents['product_catalog.csv']), dtype={
            'StockCode': 'string', 'CanonicalDescription': 'string', 'NormalizedDescription': 'string',
            'DescriptionAliases': 'string', 'DisplayLabel': 'string', 'MerchandiseClassification': 'string'},
            keep_default_na=False, float_precision='round_trip')
        index = _json_bytes(contents['product_index.json'])
        codes = index['index_to_stock_code']
        if catalog.RecommendationEligible.dtype != bool:
            raise ValueError('Catalog eligibility must be boolean.')
        eligible = catalog.loc[catalog.RecommendationEligible, 'StockCode'].tolist()
        if catalog.StockCode.duplicated().any() or codes != sorted(eligible) or not codes:
            raise ValueError('Catalog/index alignment is invalid.')
        if index['stock_code_to_index'] != {c: i for i, c in enumerate(codes)}:
            raise ValueError('Reverse index is invalid.')
        aliases = _json_bytes(contents['product_aliases.json'])
        if aliases != build_product_aliases(catalog):
            raise ValueError('Catalog aliases do not align.')
        with np.load(io.BytesIO(contents['product_neighbors.npz']), allow_pickle=False) as loaded:
            arrays = {k: loaded[k].copy() for k in ['indices', 'cosine', 'support', 'scores']}
        shape = (len(codes), MAX_TOP_N)
        if any(a.shape != shape for a in arrays.values()):
            raise ValueError('Neighbor array dimensions are invalid.')
        indices, cosine, support, scores = [arrays[k] for k in ['indices', 'cosine', 'support', 'scores']]
        if indices.dtype.kind not in 'iu' or support.dtype.kind not in 'iu':
            raise ValueError('Neighbor indices/support must be integer arrays.')
        if (indices < -1).any() or (indices >= len(codes)).any():
            raise ValueError('Neighbor indices are outside the catalog.')
        mask = indices >= 0
        if not all(np.isfinite(arrays[k]).all() for k in ['cosine', 'scores']):
            raise ValueError('Nonfinite neighbor values.')
        if (cosine[mask] <= 0).any() or (cosine > 1 + 1e-12).any() or (support[mask] < policy.min_support).any():
            raise ValueError('Invalid cosine/support evidence.')
        if any((a[~mask] != 0).any() for a in [cosine, support, scores]):
            raise ValueError('Padding must contain zero evidence.')
        expected = cosine[mask] * support[mask] / (support[mask] + policy.alpha)
        if not np.allclose(scores[mask], expected, rtol=1e-12, atol=1e-14):
            raise ValueError('Neighbor ranking scores disagree with the policy.')
        counts = catalog.set_index('StockCode').loc[codes].PurchasingCustomers.to_numpy()
        if policy.weighting == 'binary':
            query_counts = np.broadcast_to(counts[:, None], indices.shape)[mask]
            candidate_counts = counts[indices[mask]]
            if not np.allclose(cosine[mask], support[mask] / np.sqrt(query_counts * candidate_counts), rtol=1e-12, atol=1e-14):
                raise ValueError('Binary cosine values do not match catalog/support alignment.')
        for q, row in enumerate(indices):
            selected = row[row >= 0]
            if q in selected or len(np.unique(selected)) != len(selected):
                raise ValueError('Self or duplicated product recommendations.')
            if (support[q, :len(selected)] > np.minimum(counts[q], counts[selected])).any():
                raise ValueError('Shared customer count exceeds purchasing support.')
            if not np.all(row[len(selected):] == -1):
                raise ValueError('Neighbor padding must be at the end.')
        if metadata['matrix_statistics']['Products'] != len(codes):
            raise ValueError('Metadata product count does not align.')
        popularity = catalog.loc[catalog.RecommendationEligible].sort_values(
            ['PurchasingCustomers', 'PurchaseInvoices', 'StockCode'], ascending=[False, False, True], kind='stable').StockCode.tolist()
        for array in arrays.values():
            array.setflags(write=False)
        return {'catalog': catalog, 'lookup': catalog.set_index('StockCode'), 'aliases': aliases,
                'codes': codes, 'code_index': index['stock_code_to_index'], 'neighbors': arrays,
                'metadata': metadata, 'config': config, 'popularity': popularity}
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile) as error:
        raise RecommendationArtifactError(f'Cannot load recommendation artifacts: {error}. Regenerate with python -m src.recommendation_workflow.') from error


def load_recommendation_artifacts(model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """No fitting. Warm calls only stat six files; changed contents reload/verify.

    The cache signature includes path, inode, size, mtime_ns and ctime_ns, so
    replacement, truncation or rewritten content refreshes even with preserved
    mtime. Checksums detect inconsistency, not malicious replacement of all files.
    Treat the returned bundle as read-only.
    """
    directory = Path(model_dir).resolve()
    try:
        stats = [(directory / f).stat() for f in FILES]
        signature = tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats)
    except OSError as error:
        raise RecommendationArtifactError('Recommendation artifacts are missing. Run python -m src.recommendation_workflow.') from error
    return _load_bundle(str(directory), signature)


def search_product_names(query: str, limit: int = 10, model_dir: Path = MODEL_DIR) -> list[dict[str, Any]]:
    """Return product names/codes, preserving ambiguity and excluded service labels."""
    bundle = load_recommendation_artifacts(model_dir)
    return search_products(query, bundle['catalog'], bundle['aliases'], limit)


def get_product_details(stock_code: str, model_dir: Path = MODEL_DIR) -> dict[str, Any] | None:
    """Return a catalog row for an exact string code; no numerical coercion."""
    bundle = load_recommendation_artifacts(model_dir)
    if not isinstance(stock_code, str) or stock_code.strip() not in bundle['lookup'].index:
        return None
    row = bundle['lookup'].loc[stock_code.strip()]
    return {'stock_code': stock_code.strip(), 'product_name': str(row.CanonicalDescription),
            'aliases': json.loads(row.DescriptionAliases), 'purchasing_customers': int(row.PurchasingCustomers),
            'purchase_invoices': int(row.PurchaseInvoices), 'eligible': bool(row.RecommendationEligible),
            'classification': str(row.MerchandiseClassification)}


def _recommend_resolved(query: str, resolved: dict[str, Any], bundle: dict[str, Any],
                        top_n: int, include_fallback: bool) -> dict[str, Any]:
    result = {'status': resolved['status'], 'query': query, 'matched_product': None,
              'recommendations': [], 'fallback_recommendations': [],
              'suggestions': resolved.get('suggestions', []), 'warnings': [resolved['message']]}
    if resolved['status'] != 'success':
        if resolved['status'] == 'excluded_product':
            result['matched_product'] = resolved['matches'][0]
        return result
    matched = resolved['matches'][0]
    result['matched_product'] = matched
    code = matched['stock_code']
    q = bundle['code_index'][code]
    a = bundle['neighbors']
    lookup = bundle['lookup']
    for position in range(top_n):
        index = int(a['indices'][q, position])
        if index < 0:
            break
        candidate = bundle['codes'][index]
        result['recommendations'].append({
            'rank': position + 1, 'stock_code': candidate, 'product_name': str(lookup.loc[candidate, 'CanonicalDescription']),
            'cosine_similarity': float(a['cosine'][q, position]), 'shared_customers': int(a['support'][q, position]),
            'ranking_score': float(a['scores'][q, position]), 'source': 'collaborative_filtering'})
    supported = len(result['recommendations'])
    result['status'] = 'success' if supported == top_n else ('partial_results' if supported else 'insufficient_data')
    result['warnings'] = []
    if resolved.get('match_type') == 'partial_name':
        result['warnings'].append('Unique partial name matched; verify the displayed product.')
    if int(lookup.loc[code, 'PurchasingCustomers']) < 3:
        result['warnings'].append('Rare product: overlap evidence may be unreliable.')
    if supported < top_n:
        result['warnings'].append(f'Only {supported} supported collaborative matches are available.')
        if include_fallback:
            exclude = {code, *[r['stock_code'] for r in result['recommendations']]}
            seen_names = {str(lookup.loc[c, 'NormalizedDescription']) for c in exclude}
            unique, duplicates = [], []
            for candidate in bundle['popularity']:
                if candidate in exclude:
                    continue
                name = str(lookup.loc[candidate, 'NormalizedDescription'])
                if name in seen_names:
                    duplicates.append(candidate)
                else:
                    unique.append(candidate)
                    seen_names.add(name)
            for candidate in (unique + duplicates)[:top_n - supported]:
                result['fallback_recommendations'].append({'rank': len(result['fallback_recommendations']) + 1,
                    'stock_code': candidate, 'product_name': str(lookup.loc[candidate, 'CanonicalDescription']),
                    'cosine_similarity': None, 'shared_customers': None, 'ranking_score': None,
                    'source': 'popularity_fallback', 'purchasing_customers': int(lookup.loc[candidate, 'PurchasingCustomers'])})
    validate_recommendation_output(result, top_n)
    return result


def validate_recommendation_output(result: dict[str, Any], top_n: int = 5) -> None:
    """Check identity uniqueness, query exclusion, finite evidence and source labels."""
    rows = result['recommendations'] + result['fallback_recommendations']
    codes = [r['stock_code'] for r in rows]
    query = (result.get('matched_product') or {}).get('stock_code')
    if len(codes) != len(set(codes)) or query in codes or len(rows) > top_n:
        raise ValueError('Invalid recommendation identities or result length.')
    for row in result['recommendations']:
        if row['source'] != 'collaborative_filtering' or not 0 < row['cosine_similarity'] <= 1 + 1e-12 or row['shared_customers'] < 1 or not np.isfinite(row['ranking_score']):
            raise ValueError('Invalid collaborative evidence.')
    for row in result['fallback_recommendations']:
        if row['source'] != 'popularity_fallback' or any(row[k] is not None for k in ['cosine_similarity', 'shared_customers', 'ranking_score']):
            raise ValueError('Fallback must not invent similarity evidence.')


def recommend_products(product_name: str, top_n: int = 5, *, include_fallback: bool = True,
                       model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """Name/code -> up to 20 exact precomputed neighbors; no fitting at inference."""
    empty = {'query': product_name if isinstance(product_name, str) else '', 'matched_product': None,
             'recommendations': [], 'fallback_recommendations': [], 'suggestions': [], 'warnings': []}
    if isinstance(top_n, bool) or not isinstance(top_n, int) or not 1 <= top_n <= MAX_TOP_N:
        return {**empty, 'status': 'invalid_input', 'warnings': [f'top_n must be an integer from 1 to {MAX_TOP_N}.']}
    if not isinstance(include_fallback, bool) or not isinstance(product_name, str) or not product_name.strip():
        return {**empty, 'status': 'invalid_input', 'warnings': ['Enter a nonempty product name/code and a boolean fallback option.']}
    try:
        bundle = load_recommendation_artifacts(model_dir)
    except RecommendationArtifactError as error:
        return {**empty, 'status': 'model_unavailable', 'warnings': [str(error)]}
    resolved = resolve_product_query(product_name, bundle['catalog'], bundle['aliases'])
    return _recommend_resolved(product_name, resolved, bundle, top_n, include_fallback)


def recommend_products_by_stock_code(stock_code: str, top_n: int = 5, **kwargs: Any) -> dict[str, Any]:
    """Exact string code only; invalid codes never become partial name matches."""
    if not isinstance(stock_code, str) or not stock_code.strip():
        return recommend_products('', top_n, **kwargs)
    result = recommend_products(stock_code, top_n, **kwargs)
    if result['status'] in ('invalid_input', 'model_unavailable'):
        return result
    matched = result.get('matched_product')
    if matched is None or matched['stock_code'].casefold() != stock_code.strip().casefold():
        return {**result, 'status': 'product_not_found', 'matched_product': None, 'recommendations': [],
                'fallback_recommendations': [], 'warnings': ['Unknown StockCode; select a valid code.']}
    return result
