"""Deterministic merchandise identities and search; text never trains similarity."""
from __future__ import annotations

from difflib import get_close_matches
import json
import unicodedata
from typing import Any

import pandas as pd

from src.data_preprocessing import validate_cleaned_data
from src.eda import NON_MERCHANDISE


def normalize_product_name(value: str) -> str:
    """Normalize Unicode, case and whitespace for lookup, preserving display text."""
    if not isinstance(value, str):
        return ''
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def validate_product_data(data: pd.DataFrame) -> None:
    """Require approved transaction types and nonempty descriptions/identifiers."""
    validate_cleaned_data(data)
    if data.empty or data.Description.isna().any() or data.Description.str.strip().eq('').any():
        raise ValueError('Product catalog needs nonempty purchases with valid descriptions.')
    if data.groupby('InvoiceNo').CustomerID.nunique().gt(1).any():
        raise ValueError('An invoice cannot belong to multiple customers.')


def identify_non_merchandise(data: pd.DataFrame) -> pd.Series:
    """Use the explicit Phase 3 code list; never reject arbitrary letters/text."""
    return data.StockCode.str.upper().isin(NON_MERCHANDISE)


def build_product_catalog(data: pd.DataFrame) -> pd.DataFrame:
    """Modal original description per code; ties use normalized then original text.

    Every observed valid description remains an alias. Distinct codes are never
    merged. Counts are from the supplied historical frame only.
    """
    validate_product_data(data)
    d = data.assign(LineValue=data.Quantity * data.UnitPrice)
    counts = d.groupby(['StockCode', 'Description'], observed=True).size().rename('Rows').reset_index()
    counts['Normalized'] = counts.Description.map(normalize_product_name)
    counts = counts.sort_values(['StockCode', 'Rows', 'Normalized', 'Description'],
                                ascending=[True, False, True, True], kind='stable')
    names = counts.drop_duplicates('StockCode').set_index('StockCode')
    catalog = d.groupby('StockCode', sort=True, observed=True).agg(
        PurchasingCustomers=('CustomerID', 'nunique'), PurchaseInvoices=('InvoiceNo', 'nunique'),
        TotalQuantity=('Quantity', 'sum'), GrossPurchaseValue=('LineValue', 'sum'), Rows=('StockCode', 'size'))
    catalog['CanonicalDescription'] = names.Description
    catalog['NormalizedDescription'] = names.Normalized
    catalog['DescriptionCount'] = counts.groupby('StockCode').size()
    catalog['NormalizedDescriptionCount'] = counts.groupby('StockCode').Normalized.nunique()
    aliases = counts.groupby('StockCode').Description.agg(lambda x: sorted(set(x)))
    catalog['DescriptionAliases'] = aliases.map(lambda x: json.dumps(x, ensure_ascii=False))
    catalog['MerchandiseClassification'] = [NON_MERCHANDISE.get(str(c).upper(), 'Merchandise') for c in catalog.index]
    catalog['RecommendationEligible'] = catalog.MerchandiseClassification.eq('Merchandise')
    catalog['DisplayLabel'] = catalog.CanonicalDescription + ' [' + catalog.index.astype(str) + ']'
    return catalog.reset_index()


def build_product_aliases(catalog: pd.DataFrame) -> dict[str, list[str]]:
    """Normalized alias -> sorted distinct codes, including excluded service codes."""
    aliases: dict[str, set[str]] = {}
    for row in catalog.itertuples(index=False):
        for name in json.loads(row.DescriptionAliases):
            aliases.setdefault(normalize_product_name(name), set()).add(str(row.StockCode))
    return {key: sorted(value) for key, value in sorted(aliases.items())}


def product_identity_analysis(data: pd.DataFrame, catalog: pd.DataFrame) -> dict[str, Any]:
    """Compute identity statistics before filtering and trace actual shared names."""
    raw = data.groupby('StockCode').Description.nunique()
    normalized = data.assign(Normalized=data.Description.map(normalize_product_name))
    norm_counts = normalized.groupby('StockCode').Normalized.nunique()
    name_codes = normalized.groupby('Normalized').StockCode.agg(lambda x: sorted(set(x)))
    shared = name_codes.loc[name_codes.map(len).gt(1)]
    requested = ['BATHROOM METAL SIGN', 'COLOURING PENCILS BROWN TUBE',
                 'HEART T-LIGHT HOLDER', 'SET OF 4 FAIRY CAKE PLACEMATS']
    return {'OriginalProducts': len(catalog), 'MultipleOriginalDescriptions': int(raw.gt(1).sum()),
            'MultipleNormalizedDescriptions': int(norm_counts.gt(1).sum()),
            'NormalizedNamesWithMultipleCodes': len(shared),
            'SingleCustomerProductsBeforeFiltering': int(catalog.PurchasingCustomers.eq(1).sum()),
            'NormalizationCollapsesCodes': norm_counts.index[raw.gt(norm_counts)].tolist(),
            'RequestedDuplicateNames': {n: name_codes.get(normalize_product_name(n), []) for n in requested},
            'SharedNames': shared.to_dict()}


def _details(catalog: pd.DataFrame, codes: list[str]) -> list[dict[str, Any]]:
    lookup = catalog.set_index('StockCode')
    return [{'stock_code': c, 'product_name': str(lookup.loc[c, 'CanonicalDescription']),
             'display_label': str(lookup.loc[c, 'DisplayLabel']),
             'eligible': bool(lookup.loc[c, 'RecommendationEligible'])} for c in codes]


def search_products(query: str, catalog: pd.DataFrame, aliases: dict[str, list[str]], limit: int = 10) -> list[dict[str, Any]]:
    """Exact code/name, substring search, then spelling suggestions; no auto substitution."""
    normalized = normalize_product_name(query)
    if not normalized:
        return []
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError('limit must be an integer from 1 to 100.')
    codes = catalog.StockCode.astype(str).tolist()
    direct = [c for c in codes if normalize_product_name(c) == normalized]
    exact = aliases.get(normalized, [])
    partial = sorted({c for name, items in aliases.items() if normalized in name for c in items})
    fuzzy = get_close_matches(normalized, list(aliases), n=5, cutoff=.55)
    ordered = list(dict.fromkeys(direct + exact + partial + [c for name in fuzzy for c in aliases[name]]))
    return _details(catalog, ordered[:limit])


def resolve_product_query(query: str, catalog: pd.DataFrame, aliases: dict[str, list[str]]) -> dict[str, Any]:
    """Resolve exact identities/unique partial names; ambiguous names require selection."""
    normalized = normalize_product_name(query)
    if not normalized:
        return {'status': 'invalid_input', 'message': 'Enter a product name or StockCode.', 'matches': [], 'suggestions': []}
    codes = [str(c) for c in catalog.StockCode if normalize_product_name(str(c)) == normalized]
    match_type = 'stock_code'
    if not codes:
        codes = aliases.get(normalized, [])
        match_type = 'exact_name_or_alias'
    if not codes:
        codes = sorted({c for n, items in aliases.items() if normalized in n for c in items})
        match_type = 'partial_name'
    if not codes:
        return {'status': 'product_not_found', 'message': 'Product not found. Select a suggestion or enter a specific code.',
                'matches': [], 'suggestions': search_products(query, catalog, aliases)}
    matches = _details(catalog, codes)
    if len(codes) > 1:
        return {'status': 'ambiguous_product', 'message': 'Several products match. Select a StockCode.',
                'matches': matches, 'suggestions': matches, 'match_type': match_type}
    return {'status': 'success' if matches[0]['eligible'] else 'excluded_product',
            'message': 'Matched product.' if matches[0]['eligible'] else 'This is a service or administrative entry.',
            'matches': matches, 'suggestions': [], 'match_type': match_type}
