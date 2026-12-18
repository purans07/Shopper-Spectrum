"""Read-only Phase 6 report reconstruction for subsequent notebook execution."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from src.data_loader import PROJECT_ROOT
from src.rfm import load_rfm_features,FEATURE_ORDER
from src.segmentation_predictor import load_segmentation_bundle
from src.customer_segmentation import verify_approved_configuration


def load_existing_segmentation_result() -> dict[str, Any]:
    """Validate approved model and all assignments; never retrain or save anything."""
    rfm=load_rfm_features()
    verify_approved_configuration(rfm)
    bundle=load_segmentation_bundle()
    segmented=pd.read_csv(PROJECT_ROOT/'data/processed/customer_segments.csv',dtype={
        'CustomerID':'string','Recency':'int64','Frequency':'int64','Monetary':'float64',
        'ClusterID':'int64','Segment':'string'},float_precision='round_trip')
    pd.testing.assert_frame_equal(segmented.iloc[:,:4],rfm,check_exact=True)
    np.testing.assert_array_equal(bundle['model'].predict(rfm[FEATURE_ORDER]),segmented.ClusterID)
    assert segmented.Segment.tolist()==[bundle['mapping'][int(c)]['segment'] for c in segmented.ClusterID]
    folder=PROJECT_ROOT/'reports/tables/segmentation'
    tables={}
    for path in folder.glob('*.csv'):
        if path.stem=='prediction_examples':
            table=pd.read_csv(path,float_precision='round_trip')
        else:
            table=pd.read_csv(path,index_col=0,dtype={'CustomerID':'string'},float_precision='round_trip')
        tables[path.stem]=table
    summary=json.loads((PROJECT_ROOT/'reports/segmentation_summary.json').read_text())
    profiles=tables['cluster_profiles']
    return {'model':bundle['model'],'segmented':segmented,'profiles':profiles,'tables':tables,
            'summary':summary,'metadata':bundle['metadata']}
