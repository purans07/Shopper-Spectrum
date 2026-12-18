# Shopper Spectrum

## Customer Segmentation and Product Recommendations in E-Commerce

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B)](https://streamlit.io/)
[![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E)](https://scikit-learn.org/)

Shopper Spectrum is a local e-commerce analytics project by **Puran Singh**. It turns historical invoice-line data into customer segments and related-product suggestions using RFM analysis, K-Means clustering and item-based collaborative filtering.

> This repository candidate is source-safe but data-incomplete. The original transaction data and serialized model artifacts are intentionally excluded because redistribution rights were not verified.

## Screenshots

![Dashboard](screenshots/01_dashboard.png)
![Recommendations](screenshots/05_recommendation_results.png)
![Business analytics](screenshots/06_business_analytics.png)

## Business problem

Retail transaction exports contain volume but do not directly reveal which customers contribute most recorded value or which products are related by observed purchase behavior. The project creates two complementary views for analysis and demonstration.

## Features

- Sequential transaction cleaning and EDA
- Customer-level Recency, Frequency and Monetary features
- Pipeline E with log1p Frequency/Monetary, StandardScaler and K-Means K=4
- Four interpretable segment labels: High-Value, Regular, Occasional and At-Risk
- Sparse binary customer-product matrix
- Item-based cosine similarity with shared-customer support shrinkage
- Six-page Streamlit application
- Automated tests and documented evaluation

## Architecture

```mermaid
flowchart LR
    A[Authorized retail CSV] --> B[Cleaning and EDA]
    B --> C[RFM features]
    C --> D[Transform and scale]
    D --> E[K-Means segmentation]
    B --> F[Product catalog]
    F --> G[Binary CSR matrix]
    G --> H[Cosine similarity]
    H --> I[Support-adjusted ranking]
    E --> J[Streamlit application]
    I --> J
```

## Verified private-project context

The approved private evidence package contains 541,909 original rows, 397,884 cleaned rows, 4,338 segmented customers and 3,660 eligible products. Pipeline E/K=4 produced a 0.380495 silhouette score. The recommender evaluation recorded 8.09% Precision@5, 3.29% Recall@5, 0.08951 NDCG@5 and 33.19% catalog coverage. These figures describe the verified private project; they do not grant permission to redistribute its data or artifacts.

## Repository layout

```text
app.py                 Streamlit entry point
src/                   Data, modeling and recommendation modules
ui/                    Components and six application views
tests/                 Public-safe test source
assets/                Logo, favicon and styles
screenshots/           Selected public-safe captures
DATA_REQUIREMENTS.md   Excluded-data and regeneration notes
```

## Installation and data requirements

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

See [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md) and [the Streamlit deployment note](docs/streamlit_deployment.md). The public candidate contains reviewed inference artifacts and aggregate reports, while the original dataset and customer-level exports remain excluded.

## Testing

The private project’s verified suite recorded 229 passing tests. Tests in this candidate are retained as source references, but full execution requires the excluded authorized data and generated artifacts.

## Limitations and future work

The data is historical, cancellations are not fully reconciled, cold-start products remain, and customer-level exploratory visuals are withheld from the public deployment. Future work could add hybrid recommendations, incremental updates, monitoring, churn modeling and customer lifetime-value analysis.

## Author

**Puran Singh**  
M.Sc. Information Technology  
Mohanlal Sukhadia University, Udaipur  
[GitHub profile](https://github.com/purans07)

No license is declared because dataset and artifact redistribution permissions remain unverified.
