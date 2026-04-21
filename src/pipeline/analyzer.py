"""
Statistical Analysis Module
===========================

This module performs statistical analysis on cleaned field sample data,
including descriptive statistics, group-by analysis, and correlation studies.

Functions:
    calculate_statistics: Calculate descriptive statistics for elements
    group_statistics: Calculate statistics grouped by category
    correlation_analysis: Compute correlation matrix for elements
    identify_significant_correlations: Find statistically significant relationships

Example:
    >>> from pipeline.analyzer import calculate_statistics, correlation_analysis
    >>> stats = calculate_statistics(df, elements=["Au_ppb", "Cu_ppm"])
    >>> correlations = correlation_analysis(df)
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from scipy import stats as scipy_stats
from itertools import combinations


# Default element columns for analysis
DEFAULT_ELEMENTS = ["Au_ppb", "Cu_ppm", "Pb_ppm", "Zn_ppm", "As_ppm", "Fe_pct"]


def calculate_statistics(
    df: pd.DataFrame,
    elements: Optional[List[str]] = None,
    percentiles: Optional[List[float]] = None
) -> pd.DataFrame:
    """
    Calculate comprehensive descriptive statistics for element columns.

    Computes:
    - Count, mean, std, min, max
    - Percentiles (default: 25%, 50%, 75%, 90%, 95%)
    - Skewness and kurtosis
    - Coefficient of variation

    Args:
        df: Input DataFrame with element data
        elements: List of element columns to analyze (default: DEFAULT_ELEMENTS)
        percentiles: List of percentiles to calculate (default: [25, 50, 75, 90, 95])

    Returns:
        pd.DataFrame: Statistics table with elements as columns

    Example:
        >>> stats = calculate_statistics(df, elements=["Au_ppb", "Cu_ppm"])
        >>> print(stats.loc["mean"])  # Print mean for each element
    """
    elements = elements or DEFAULT_ELEMENTS
    percentiles = percentiles or [25, 50, 75, 90, 95]

    available_elements = [element for element in elements if element in df.columns]
    results: Dict[str, Dict[str, float]] = {}

    for element in available_elements:
        series = pd.to_numeric(df[element], errors="coerce").dropna()
        if series.empty:
            continue

        stats_dict: Dict[str, float] = {
            "count": float(series.count()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "skew": float(scipy_stats.skew(series, bias=False)),
            "kurtosis": float(scipy_stats.kurtosis(series, bias=False)),
        }
        for percentile in percentiles:
            stats_dict[f"p{int(percentile)}"] = float(np.percentile(series, percentile))

        mean_value = stats_dict["mean"]
        stats_dict["cv_pct"] = float((stats_dict["std"] / mean_value) * 100) if mean_value else np.nan
        results[element] = stats_dict

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results)


def group_statistics(
    df: pd.DataFrame,
    group_by: str,
    elements: Optional[List[str]] = None,
    agg_functions: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculate statistics grouped by a categorical column.

    Args:
        df: Input DataFrame
        group_by: Column name to group by (e.g., "sample_type", "collector")
        elements: Element columns to analyze (default: DEFAULT_ELEMENTS)
        agg_functions: Aggregation functions to apply
                      (default: ["count", "mean", "std", "min", "max"])

    Returns:
        pd.DataFrame: Multi-level DataFrame with groups as rows,
                     elements and statistics as columns

    Example:
        >>> grouped = group_statistics(df, group_by="sample_type")
        >>> print(grouped.loc["soil"])  # Stats for soil samples
    """
    elements = elements or DEFAULT_ELEMENTS
    agg_functions = agg_functions or ["count", "mean", "std", "min", "max"]
    available_elements = [element for element in elements if element in df.columns]

    if group_by not in df.columns or not available_elements:
        return pd.DataFrame()

    return df.groupby(group_by)[available_elements].agg(agg_functions)


def correlation_analysis(
    df: pd.DataFrame,
    elements: Optional[List[str]] = None,
    method: str = "pearson"
) -> pd.DataFrame:
    """
    Compute correlation matrix between element columns.

    Args:
        df: Input DataFrame
        elements: Element columns to include (default: DEFAULT_ELEMENTS)
        method: Correlation method - "pearson", "spearman", or "kendall"

    Returns:
        pd.DataFrame: Correlation matrix

    Example:
        >>> corr_matrix = correlation_analysis(df, method="spearman")
        >>> print(corr_matrix.loc["Au_ppb", "Cu_ppm"])  # Au-Cu correlation
    """
    elements = elements or DEFAULT_ELEMENTS
    available_elements = [element for element in elements if element in df.columns]
    if not available_elements:
        return pd.DataFrame()
    return df[available_elements].corr(method=method)


def identify_significant_correlations(
    df: pd.DataFrame,
    elements: Optional[List[str]] = None,
    threshold: float = 0.5,
    p_value_threshold: float = 0.05
) -> List[Dict[str, Any]]:
    """
    Identify statistically significant correlations between elements.

    Args:
        df: Input DataFrame
        elements: Element columns to analyze (default: DEFAULT_ELEMENTS)
        threshold: Minimum absolute correlation to report (default: 0.5)
        p_value_threshold: Maximum p-value for significance (default: 0.05)

    Returns:
        List of dictionaries containing:
            - element_1: First element name
            - element_2: Second element name
            - correlation: Correlation coefficient
            - p_value: Statistical p-value
            - significant: Whether p-value < threshold

    Example:
        >>> significant = identify_significant_correlations(df, threshold=0.6)
        >>> for corr in significant:
        ...     print(f"{corr['element_1']} - {corr['element_2']}: r={corr['correlation']:.3f}")
    """
    elements = elements or DEFAULT_ELEMENTS
    available_elements = [element for element in elements if element in df.columns]
    results: List[Dict[str, Any]] = []

    for element_1, element_2 in combinations(available_elements, 2):
        pair = df[[element_1, element_2]].dropna()
        if len(pair) < 2:
            continue
        correlation, p_value = scipy_stats.pearsonr(pair[element_1], pair[element_2])
        if abs(correlation) >= threshold:
            results.append(
                {
                    "element_1": element_1,
                    "element_2": element_2,
                    "correlation": float(correlation),
                    "p_value": float(p_value),
                    "significant": bool(p_value < p_value_threshold),
                }
            )

    results.sort(key=lambda item: abs(item["correlation"]), reverse=True)
    return results


def analyze_by_spatial_region(
    df: pd.DataFrame,
    n_regions: int = 4,
    elements: Optional[List[str]] = None
) -> Dict[str, pd.DataFrame]:
    """
    Divide samples into spatial regions and analyze each region.

    Divides the study area into a grid based on UTM coordinates
    and calculates statistics for each region.

    Args:
        df: Input DataFrame with utm_e and utm_n columns
        n_regions: Number of regions per axis (creates n_regions^2 grid cells)
        elements: Elements to analyze (default: DEFAULT_ELEMENTS)

    Returns:
        Dictionary with region IDs as keys and statistics DataFrames as values

    Example:
        >>> regional_stats = analyze_by_spatial_region(df, n_regions=3)
        >>> print(regional_stats["region_0_1"])  # Stats for region at row 0, col 1
    """
    elements = elements or DEFAULT_ELEMENTS
    if "utm_e" not in df.columns or "utm_n" not in df.columns:
        return {}

    regional_df = df.copy()
    regional_df["east_bin"] = pd.cut(regional_df["utm_e"], bins=n_regions, labels=False, include_lowest=True)
    regional_df["north_bin"] = pd.cut(regional_df["utm_n"], bins=n_regions, labels=False, include_lowest=True)

    results: Dict[str, pd.DataFrame] = {}
    grouped = regional_df.dropna(subset=["east_bin", "north_bin"]).groupby(["north_bin", "east_bin"])
    for (north_bin, east_bin), region_data in grouped:
        region_id = f"region_{int(north_bin)}_{int(east_bin)}"
        results[region_id] = calculate_statistics(region_data, elements=elements)
    return results


def generate_analysis_summary(
    df: pd.DataFrame,
    elements: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Generate a comprehensive analysis summary.

    Combines all analysis functions into a single summary report.

    Args:
        df: Input DataFrame
        elements: Elements to analyze (default: DEFAULT_ELEMENTS)

    Returns:
        Dictionary containing:
            - descriptive_stats: Full statistics DataFrame
            - correlations: Correlation matrix
            - significant_correlations: List of significant correlations
            - sample_type_stats: Statistics by sample type
            - collector_stats: Statistics by collector

    Example:
        >>> summary = generate_analysis_summary(df)
        >>> print(summary["descriptive_stats"])
    """
    elements = elements or DEFAULT_ELEMENTS
    return {
        "descriptive_stats": calculate_statistics(df, elements=elements),
        "correlations": correlation_analysis(df, elements=elements),
        "significant_correlations": identify_significant_correlations(df, elements=elements),
        "sample_type_stats": group_statistics(df, group_by="sample_type", elements=elements),
        "collector_stats": group_statistics(df, group_by="collector", elements=elements),
        "regional_stats": analyze_by_spatial_region(df, elements=elements),
    }
