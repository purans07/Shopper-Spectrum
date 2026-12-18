# Feature transformation, scaling and cluster selection — Phase 5

## Scope and mathematical methodology

A feature matrix has customers as rows and Recency/Frequency/Monetary as columns. CustomerID is a separate identifier, never a numerical distance input. Unsupervised learning has no known target y. A conventional supervised train/test split is not automatically required for this descriptive analysis, but full-data internal metrics do not establish future generalization. Later deployment needs stable input contracts and evaluation on future cohorts; subsampling checks sensitivity rather than forecasting accuracy.

For n values, mean is Σx/n; population standard deviation is sqrt(Σ(x−mean)²/n). Median is the middle ordered value; IQR = Q3−Q1. **StandardScaler:** z=(x−mean)/population SD. It centers each feature near zero and gives unit population SD (ddof=0), but is sensitive to extremes. Negative scaled values mean below the fitted center, not invalid negative purchase amounts.

**RobustScaler:** z=(x−median)/IQR using defaults quantile_range=(25,75), with_centering=True, with_scaling=True, unit_variance=False. Median becomes approximately zero and IQR approximately one. Its parameter estimates resist extreme observations better, but large scaled outliers still exist: it does not make K-Means robust.

**Transformation:** log1p(x)=ln(1+x), inverted by expm1. Unlike ordinary log(0), log1p(0)=0 is valid. It compresses large values and changes relative distances, not just units. Linear positive scaling does not ordinarily change skewness. The unscaled/transformed/scaled statistics are compared separately; no customers are removed, capped or arbitrarily weighted.

**Euclidean distance:** d(a,b)=sqrt(Σ_j(a_j−b_j)²). A raw difference of 10,000 in Monetary contributes 100,000,000 squared units, compared with only 100 from a ten-day Recency difference. The saved distance examples use actual customer records and show each feature's squared contribution before and after scaling.

**K-Means:** find K centroids minimizing inertia W=Σ_i ||x_i−centroid(label_i)||². Centroids are means in the transformed fitting space. Inertia normally falls with K; minimum inertia alone would favor more clusters. The elbow method looks for diminishing improvement within one representation. Inverse-transformed logarithmic centroids are not arithmetic customer spending means: profiles here aggregate original customer member records directly.

**Silhouette:** s(i)=(b(i)−a(i))/max(a(i),b(i)), where a is mean distance to other same-cluster observations and b is the lowest mean distance to another cluster. Near 1 means separated, near 0 overlap, negative potentially poor assignment. Singleton silhouette follows scikit-learn's convention. K=1 has undefined silhouette and is stored as null. Primary scores use all customers, not a sample.

**Davies–Bouldin:** mean over clusters of max_j[(S_i+S_j)/distance(c_i,c_j)], with within-cluster scatter S; lower is generally better. **Calinski–Harabasz:** [between-cluster dispersion/(K−1)]/[within-cluster dispersion/(n−K)]; higher is generally better. These internal metrics depend on representation, not labelled accuracy. They may disagree and are not combined into an arbitrary weighted score.

**Adjusted Rand Index:** chance-adjusted agreement of pairwise co-membership; 1 means identical partitions up to arbitrary label permutation, around 0 chance agreement, potentially negative worse agreement. It needs no business ground truth. Always align shared CustomerID values before scenario comparison; never compare cluster numbers directly.

Six pipelines: A raw+StandardScaler; B raw+RobustScaler; C log1p all+StandardScaler; D log1p all+RobustScaler; E raw Recency, log1p Frequency/Monetary+StandardScaler; F the same selective transform+RobustScaler. Named reversible FunctionTransformer functions and pandas outputs preserve Recency/Frequency/Monetary order. ColumnTransformer is unnecessary here; selective transforms explicitly retain order. Every primary matrix is 4,338×3. Single-new-customer transformations reuse fitted preprocessing rather than fitting on one row. Inverse checks recover original values at rtol=1e-10, atol=1e-8.

Primary K-Means uses k-means++, random_state=42, n_init=20, max_iter=300, tol=0.0001, algorithm=lloyd. All six pipelines evaluate K=1–10 for inertia and K=2–10 for metrics. Actual cluster counts, sizes, percentages, size ratios, warning text and iteration-limit indicators are recorded. No primary warning or iteration-limit case occurred. A <1% cluster is a diagnostic flag, not an automatic universal rejection.

Memory/performance: one float64 Euclidean distance matrix per representation (~144 MiB for 4,338 customers) is reused across ten K values and released before the next pipeline. Numeric threads are limited to one; there is no nested parallel grid. Shortlisted metrics and all sensitivity scores are full-data. Five candidates each have ten seeds 0–9, 45 pairwise initialization ARIs, and ten seeded 80% subsamples. Subsamples refit both preprocessing and K-Means, then predict all original customers as a common comparison set. Sorted size ranks expose size variability without assuming cluster IDs align.

Sensitivity reuses Phase 4's fixed reference 2023-12-09: A approved data, B exclude invoices 581483/541431, C exact eight-field deduplication. Each refits preprocessing and experimental K-Means. Scenario B loses customer 12346 entirely; shared-ID ARI compares 4,337 aligned customers. No missing history is replaced by zero. Both alternatives remain gross purchases, not corrected net revenue. The original RFM file is unchanged.

Caching stores only numeric reports, not fitted models/scalers. The cache validates input hashes, configuration/seeds, Python/NumPy/pandas/SciPy/scikit-learn versions, relevant source hashes, required report completeness and every report hash. Corruption or a mismatch causes recomputation. The interrupted cache was validated before edits. A recorded audit confirmed fitting, scoring, stability and scenario computation ASTs stayed unchanged; only recommendation/cache/write guards and chart presentation changed, so valid numerical experiments were preserved. `--force` explicitly recomputes all experiments.


## Evidence and recommendation

All-log preprocessing reduces Recency skewness from 1.246 to −0.467, Frequency from 12.067 to 1.209 and Monetary from 19.325 to 0.394. Selective log preprocessing retains raw Recency skewness while compressing Frequency/Monetary. More symmetric is not automatically more useful: logging Recency compresses differences between longer inactive periods.

A/B retain raw heavy tails. B/K=2 scores 0.977609 but isolates eight customers (0.184%); their mean Monetary is 172,508.53, versus 1,739.34 for the other 4,330. Its minimum subsampling ARI is 0.496760. That is an extreme-observation detector, not a convincing broad business segmentation. Customer 16446 and 14646 enter that tiny group, whereas the very frequent 12748 remains in the large group; the special-customer table exposes this scale effect.

Within C/D, the initial inertia drop is about 50%, then about 25% at K=3 and 19% at K=4, supporting a coarse two-group interpretation but no mathematically unique elbow. For A/B, early gains around K=2–4 are contaminated by extreme-isolation behavior. For E/F, K=3–4 are plausible diminishing-return candidates. E's improvement falls from 37.44% at K=3 to 24.58% at K=4 and 14.84% at K=5. F falls from 41.32% to 22.30% to 14.24%. No automated knee finder or claim of an unambiguous elbow is used, and raw inertia magnitudes are not compared across representations.

Per-pipeline silhouette maxima are A2, B2, C2, D2, E3 and F3. C/D also prefer K=2 by DB and CH; E/F prefer K=3 by DB and CH. For raw A, DB is lowest at K=7 and CH highest at K=10, while silhouette favors K=2. Raw B's DB favors K=2 but CH K=10. Disagreement reflects trade-offs and representation/outlier effects, not clustering accuracy.

**Best-supported broad statistical option: C/K=2.** Silhouette 0.434157, DB 0.891614, CH 4364.506286, initialization mean ARI 1.000000, subsample mean 0.984653. Sizes 2685/1653. It offers strong, stable coarse separation and more symmetric distributions, but only two broad descriptive patterns.

**Best-supported K=4 and business-objective recommendation: E/K=4.** Silhouette 0.380495, DB 0.857473, CH 4354.638507; sizes 939/1448/558/1393 (12.86–33.38%). Initialization mean ARI 0.990317; subsample mean 0.973107, minimum 0.897738; policy ARIs 0.991045 and 0.979514. It independently passes the declared diagnostics. Raw member profiles distinguish long-inactive low-frequency, moderate-frequency, high-frequency/spend, and lower-frequency recent-history patterns, without assigning business labels. The two lower-frequency groups differ markedly in Recency: means 258.83 versus 57.70 days. Groups with medians 4 and 12 invoices add useful purchasing-depth detail. These are descriptive observations, not finalized segment identities.

E4 has better DB than C2 and similar CH, but these are different geometries and are only supporting diagnostics. Within E, E3 has higher silhouette and slightly higher stability; E4 intentionally trades some separation/stability for four-way detail backed by actual profiles and diminishing inertia gains. Four clusters are not forced merely by four example labels. Overlap remains: cluster-level silhouettes and negative-customer percentages must be reviewed in Phase 6.

**Alternative F/K=3:** silhouette 0.421507, DB 0.807115, CH 4579.962268, large groups and subsample mean ARI 0.986287. It has strong three-way separation and stability, but combines some detail visible in E4. **Alternative E/K=3:** simpler within the same selective-standard geometry, with silhouette 0.415620 and subsample mean ARI 0.987615.

The practical guardrails (<1% diagnostic, initialization mean≥.90, subsample mean≥.85, worst alternative ARI≥.85) are declared heuristics, not universal statistical thresholds. Recommendation logic safely handles an empty shortlist, no K4, unstable K4, and a single remaining candidate. K4 business selection also needs raw member-profile distinctions and diminishing within-space inertia improvement after four. No weighted overall score is used. Missing profile/elbow evidence falls back to the parsimonious option. The final configuration remains pending Phase 6 confirmation.


## Best silhouette result per pipeline

| Pipeline | K | Silhouette | DaviesBouldin | CalinskiHarabasz | MinPct | MaxPct |
| --- | --- | --- | --- | --- | --- | --- |
| A | 2 | 0.895817 | 0.744702 | 1,925.091366 | 0.599355 | 99.400645 |
| B | 2 | 0.977609 | 0.363764 | 6,854.526008 | 0.184417 | 99.815583 |
| C | 2 | 0.434157 | 0.891614 | 4,364.506286 | 38.105118 | 61.894882 |
| D | 2 | 0.430377 | 0.894477 | 4,339.052079 | 39.349931 | 60.650069 |
| E | 3 | 0.415620 | 0.824718 | 4,394.383411 | 22.591056 | 46.864915 |
| F | 3 | 0.421507 | 0.807115 | 4,579.962268 | 22.821577 | 45.758414 |

## All five shortlisted stability results

| Pipeline | K | InitializationMeanARI | InitializationMedianARI | InitializationMinARI | InitializationSDARI | SubsamplingMeanARI | SubsamplingMedianARI | SubsamplingMinARI | SubsamplingSDARI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 2 | 0.986600 | 1.000000 | 0.933002 | 0.026799 | 0.909477 | 0.933002 | 0.496760 | 0.140798 |
| C | 2 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.984653 | 0.987089 | 0.957865 | 0.013956 |
| E | 3 | 0.999418 | 0.999229 | 0.997689 | 0.000673 | 0.987615 | 0.989016 | 0.974225 | 0.007058 |
| F | 3 | 0.997157 | 0.997172 | 0.991784 | 0.001983 | 0.986287 | 0.989451 | 0.964888 | 0.009550 |
| E | 4 | 0.990317 | 0.991994 | 0.980366 | 0.006594 | 0.973107 | 0.983388 | 0.897738 | 0.029572 |

## All shortlisted scenario comparisons

| Pipeline | K | Scenario | Customers | SharedCustomerARI | Silhouette | DaviesBouldin | CalinskiHarabasz | ClusterSizes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 2 | A Primary | 4338 | 1.000000 | 0.977609 | 0.363764 | 6,854.526008 | [4330, 8] |
| B | 2 | B Exclude extreme invoices | 4337 | 0.856520 | 0.979610 | 0.347448 | 6,324.616202 | [4331, 6] |
| B | 2 | C Exact deduplication | 4338 | 1.000000 | 0.977624 | 0.363872 | 6,859.067030 | [4330, 8] |
| C | 2 | A Primary | 4338 | 1.000000 | 0.434157 | 0.891614 | 4,364.506286 | [2685, 1653] |
| C | 2 | B Exclude extreme invoices | 4337 | 0.999075 | 0.434231 | 0.890622 | 4,374.155888 | [2686, 1651] |
| C | 2 | C Exact deduplication | 4338 | 0.997226 | 0.434049 | 0.892035 | 4,361.390308 | [1652, 2686] |
| E | 3 | A Primary | 4338 | 1.000000 | 0.415620 | 0.824718 | 4,394.383411 | [2033, 1325, 980] |
| E | 3 | B Exclude extreme invoices | 4337 | 0.998700 | 0.415834 | 0.825025 | 4,414.190614 | [1324, 2032, 981] |
| E | 3 | C Exact deduplication | 4338 | 0.995460 | 0.415651 | 0.825067 | 4,393.736067 | [2037, 981, 1320] |
| F | 3 | A Primary | 4338 | 1.000000 | 0.421507 | 0.807115 | 4,579.962268 | [1985, 990, 1363] |
| F | 3 | B Exclude extreme invoices | 4337 | 0.997314 | 0.421665 | 0.806297 | 4,598.604250 | [1986, 1362, 989] |
| F | 3 | C Exact deduplication | 4338 | 0.996228 | 0.421699 | 0.806925 | 4,580.685926 | [1988, 989, 1361] |
| E | 4 | A Primary | 4338 | 1.000000 | 0.380495 | 0.857473 | 4,354.638507 | [939, 1448, 558, 1393] |
| E | 4 | B Exclude extreme invoices | 4337 | 0.991045 | 0.380514 | 0.855853 | 4,380.288014 | [940, 1455, 1383, 559] |
| E | 4 | C Exact deduplication | 4338 | 0.979514 | 0.379421 | 0.859949 | 4,352.845068 | [1377, 573, 938, 1450] |

## Actual member profiles in original units

| Cluster | Recency_mean | Recency_median | Frequency_mean | Frequency_median | Monetary_mean | Monetary_median | Customers | MeanSilhouette | NegativeSilhouettePct | Pipeline | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 92.219169 | 50.000000 | 4.166975 | 2.000000 | 1,739.339421 | 671.865000 | 4330 | 0.978614 | 0.000000 | B | 2 |
| 1 | 5.625000 | 1.500000 | 61.125000 | 50.500000 | 172,508.526250 | 156,148.780000 | 8 | 0.433265 | 12.500000 | B | 2 |
| 0 | 133.174302 | 95.000000 | 1.677467 | 1.000000 | 500.213707 | 364.720000 | 2685 | 0.486085 | 0.000000 | C | 2 |
| 1 | 25.275862 | 16.000000 | 8.486388 | 6.000000 | 4,578.544526 | 2,085.080000 | 1653 | 0.349811 | 3.750756 | C | 2 |
| 0 | 54.297590 | 45.000000 | 2.043778 | 2.000000 | 614.474660 | 508.810000 | 2033 | 0.410435 | 0.000000 | E | 3 |
| 1 | 29.704151 | 17.000000 | 9.821132 | 7.000000 | 5,488.099909 | 2,575.000000 | 1325 | 0.414652 | 0.905660 | E | 3 |
| 2 | 254.703061 | 252.000000 | 1.391837 | 1.000000 | 398.416879 | 291.760000 | 980 | 0.427686 | 0.714286 | E | 3 |
| 0 | 53.857935 | 45.000000 | 2.023678 | 2.000000 | 580.422742 | 497.560000 | 1985 | 0.422570 | 0.000000 | F | 3 |
| 1 | 254.136364 | 249.000000 | 1.427273 | 1.000000 | 405.876112 | 298.055000 | 990 | 0.437059 | 1.010101 | F | 3 |
| 2 | 29.971387 | 17.000000 | 9.612619 | 7.000000 | 5,397.983426 | 2,531.580000 | 1363 | 0.408661 | 0.953778 | F | 3 |
| 0 | 258.831736 | 255.000000 | 1.372737 | 1.000000 | 387.189915 | 298.000000 | 939 | 0.417969 | 1.810437 | E | 4 |
| 1 | 45.128453 | 29.000000 | 4.267265 | 4.000000 | 1,668.411887 | 1,339.430000 | 1448 | 0.345042 | 0.414365 | E | 4 |
| 2 | 18.985663 | 9.000000 | 16.034050 | 12.000000 | 10,007.540986 | 4,628.520000 | 558 | 0.380801 | 0.358423 | E | 4 |
| 3 | 57.696339 | 50.000000 | 1.519742 | 1.000000 | 393.229211 | 348.600000 | 1393 | 0.391964 | 0.071788 | E | 4 |

## Representative raw/scaled customer distances

| CustomerA | CustomerB | Representation | EuclideanDistance | RecencySquaredContribution | FrequencySquaredContribution | MonetarySquaredContribution | MonetaryDistanceSharePct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12346 | 12347 | Raw | 72,874.316065 | 104,329.000000 | 36.000000 | 5,310,561,576.960001 | 99.998035 |
| 12346 | 12347 | A | 8.762147 | 10.432746 | 0.607641 | 65.734830 | 85.619855 |
| 12346 | 12347 | B | 53.891197 | 6.703845 | 2.250000 | 2,895.307253 | 99.691700 |
| 12346 | 12347 | C | 4.568112 | 11.484029 | 4.119436 | 5.264186 | 25.226537 |
| 12346 | 12347 | D | 3.106562 | 5.126086 | 1.592289 | 2.932354 | 30.384792 |
| 12346 | 12347 | E | 4.451558 | 10.432746 | 4.119436 | 5.264186 | 26.564836 |
| 12346 | 12347 | F | 3.350894 | 6.703845 | 1.592289 | 2.932354 | 26.115308 |
| 12347 | 14646 | Raw | 275,896.027896 | 1.000000 | 4,356.000000 | 76,118,613,851.840408 | 99.999994 |
| 12347 | 14646 | A | 31.870533 | 0.000100 | 73.524559 | 942.206224 | 92.761404 |
| 12347 | 14646 | B | 204.381902 | 0.000064 | 272.250000 | 41,499.711764 | 99.348247 |
| 12347 | 14646 | C | 4.659912 | 0.085896 | 10.608157 | 11.020723 | 50.752182 |
| 12347 | 14646 | D | 3.205883 | 0.038341 | 4.100380 | 6.138967 | 59.731008 |
| 12347 | 14646 | E | 4.650697 | 0.000100 | 10.608157 | 11.020723 | 50.953502 |
| 12347 | 14646 | F | 3.199908 | 0.000064 | 4.100380 | 6.138967 | 59.954294 |

## Visualizations

1. `01_original_rfm_distributions.png`
2. `02_log_transformation_comparison.png`
3. `03_scaler_comparison.png`
4. `04_scaled_feature_boxplots.png`
5. `05_elbow_curves.png`
6. `06_silhouette_comparison.png`
7. `07_davies_bouldin_comparison.png`
8. `08_calinski_harabasz_comparison.png`
9. `09_cluster_size_comparison.png`
10. `10_candidate_silhouette_plots.png`
11. `11_cluster_stability.png`
12. `12_sensitivity_comparison.png`

## Limitations

There are no ground-truth customer labels, so no clustering accuracy is claimed. Internal scores, stability and subsampling do not establish future predictive performance. Results depend on gross-spend policies, transformations, initialization and a finite observation window. Cancellations remain unreconciled; duplicates/extremes/service entries remain in the approved primary data. No currency, causal claim, final segment labels, production pipeline or customer segmentation CSV is introduced. Native arm64 execution is unverified; the existing working x86_64 environment is preserved.

## Reproduce using the existing environment

```bash
source .venv/bin/activate
python -m src.cluster_evaluation
python -m pytest -q
python -m pip check
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=shopper-spectrum --ExecutePreprocessor.timeout=1200 notebooks/01_shopper_spectrum.ipynb
```

The CLI validates/reuses the report cache, regenerates the twelve figures, and saves no fitted estimator. Add `--force` to deliberately recompute all experiments. Notebook and CLI call the same functions. Reports are under `reports/tables/cluster_selection/`; runtime versions and parameters are recorded in `cluster_selection_summary.json`. `recommended_cluster_config.json` records the recommendation, alternatives, diagnostics and raw member-profile evidence. No production artifacts exist. Customer-ID diagnostics remain local; aggregate report CSVs can be reviewed in Git.

During continuation, existing numeric results were preserved. Empty/unstable K4 recommendation handling and cache completeness/corruption checks were added. An identical-output guard in the RFM saver preserves the source CSV during execution of old Phase 4 notebook cells. Raw-range tick labels and the stability legend were corrected after visual inspection. No prior cleaning/feature rule changed.
