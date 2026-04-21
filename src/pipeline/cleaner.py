"""
Data Cleaning and Preprocessing Module
======================================

This module handles data cleaning, missing value treatment,
outlier handling, and filtering based on quality criteria.

Functions:
    clean_data: Main cleaning function with configurable options
    handle_missing_values: Handle missing data with various strategies
    detect_outliers: Identify outliers using statistical methods
    filter_by_criteria: Filter data based on collector, elevation, etc.

Example:
    >>> from pipeline.cleaner import clean_data, filter_by_criteria
    >>> cleaned = clean_data(raw_df, strategy="median")
    >>> filtered = filter_by_criteria(cleaned, collector="A. Smith")
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict, Any, Literal


# Valid imputation strategies
IMPUTATION_STRATEGIES = ["mean", "median", "drop", "zero", "interpolate"]

# Element columns for cleaning
ELEMENT_COLUMNS = ["Au_ppb", "Cu_ppm", "Pb_ppm", "Zn_ppm", "As_ppm", "Fe_pct"]

STUDY_AREAS = [
    "Northern Zone",
    "Eastern Block",
    "Western Prospect",
    "Central Basin",
    "Southern Ridge",
]


def _normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Create the standard columns expected across the project."""
    normalized = df.copy()
    if "utm_e" not in normalized.columns and "utm_east" in normalized.columns:
        normalized["utm_e"] = normalized["utm_east"]
    if "utm_n" not in normalized.columns and "utm_north" in normalized.columns:
        normalized["utm_n"] = normalized["utm_north"]
    if "sample_type" not in normalized.columns and "rock_type" in normalized.columns:
        normalized["sample_type"] = normalized["rock_type"]
    if "sample_quality" not in normalized.columns and "qc_flag" in normalized.columns:
        normalized["sample_quality"] = normalized["qc_flag"]
    return normalized


def assign_study_area(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign deterministic study-area labels from sample coordinates.

    The real project CSV does not ship with a `study_area` column, so we derive
    one from coordinate quantiles to keep the named regions stable and reusable.
    """
    normalized = _normalize_schema(df)
    if "study_area" in normalized.columns:
        return normalized
    if "utm_e" not in normalized.columns or "utm_n" not in normalized.columns:
        return normalized

    north_low = normalized["utm_n"].quantile(0.2)
    north_high = normalized["utm_n"].quantile(0.8)
    east_low = normalized["utm_e"].quantile(0.2)
    east_high = normalized["utm_e"].quantile(0.8)

    conditions = [
        normalized["utm_n"] >= north_high,
        normalized["utm_n"] <= north_low,
        normalized["utm_e"] <= east_low,
        normalized["utm_e"] >= east_high,
    ]
    choices = [
        "Northern Zone",
        "Southern Ridge",
        "Western Prospect",
        "Eastern Block",
    ]
    normalized["study_area"] = np.select(conditions, choices, default="Central Basin")
    return normalized


def handle_missing_values(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    strategy: str = "median",
    threshold: float = 0.5
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Handle missing values in the dataset.

    Supports multiple imputation strategies and tracks the number
    of values imputed per column.

    Args:
        df: Input DataFrame
        columns: Columns to process (default: ELEMENT_COLUMNS)
        strategy: Imputation strategy - one of:
            - "mean": Replace with column mean
            - "median": Replace with column median
            - "drop": Drop rows with missing values
            - "zero": Replace with zero
            - "interpolate": Linear interpolation
        threshold: Maximum fraction of missing values allowed per column
                  (columns exceeding this will be flagged)

    Returns:
        Tuple containing:
            - pd.DataFrame: DataFrame with missing values handled
            - Dict[str, int]: Count of imputed values per column

    Raises:
        ValueError: If strategy is not recognized

    Example:
        >>> cleaned_df, imputed_counts = handle_missing_values(df, strategy="median")
        >>> print(f"Imputed {sum(imputed_counts.values())} total values")
    """
    if strategy not in IMPUTATION_STRATEGIES:
        raise ValueError(f"Invalid missing value strategy: {strategy}")

    cleaned_df = _normalize_schema(df)
    columns = columns or ELEMENT_COLUMNS
    available_columns = [col for col in columns if col in cleaned_df.columns]
    imputed_counts: Dict[str, int] = {}

    if strategy == "drop":
        for col in available_columns:
            imputed_counts[col] = int(cleaned_df[col].isna().sum())
        cleaned_df = cleaned_df.dropna(subset=available_columns).reset_index(drop=True)
        return cleaned_df, imputed_counts

    for col in available_columns:
        missing_count = int(cleaned_df[col].isna().sum())
        imputed_counts[col] = missing_count
        if missing_count == 0:
            continue

        missing_fraction = missing_count / max(len(cleaned_df), 1)
        if missing_fraction > threshold:
            continue

        if strategy == "mean":
            fill_value = cleaned_df[col].mean()
            cleaned_df[col] = cleaned_df[col].fillna(fill_value)
        elif strategy == "median":
            fill_value = cleaned_df[col].median()
            cleaned_df[col] = cleaned_df[col].fillna(fill_value)
        elif strategy == "zero":
            cleaned_df[col] = cleaned_df[col].fillna(0)
        elif strategy == "interpolate":
            cleaned_df[col] = cleaned_df[col].interpolate(limit_direction="both")

    return cleaned_df, imputed_counts


def detect_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "iqr",
    threshold: float = 1.5
) -> pd.DataFrame:
    """
    Detect outliers in numerical columns.

    Args:
        df: Input DataFrame
        columns: Columns to check for outliers (default: ELEMENT_COLUMNS)
        method: Detection method - "iqr" (Interquartile Range) or "zscore"
        threshold: For IQR method, multiplier for IQR (default: 1.5)
                  For zscore method, number of standard deviations (default: 3)

    Returns:
        pd.DataFrame: Boolean DataFrame where True indicates an outlier

    Example:
        >>> outliers = detect_outliers(df, method="iqr", threshold=1.5)
        >>> outlier_counts = outliers.sum()
        >>> print(f"Found {outliers.sum().sum()} total outliers")
    """
    normalized = _normalize_schema(df)
    columns = columns or ELEMENT_COLUMNS
    available_columns = [col for col in columns if col in normalized.columns]
    outliers = pd.DataFrame(False, index=normalized.index, columns=available_columns)

    for col in available_columns:
        series = pd.to_numeric(normalized[col], errors="coerce")
        if method == "iqr":
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            outliers[col] = (series < lower) | (series > upper)
        elif method == "zscore":
            std = series.std()
            if pd.isna(std) or std == 0:
                outliers[col] = False
            else:
                z_scores = (series - series.mean()) / std
                outliers[col] = z_scores.abs() > threshold
        else:
            raise ValueError(f"Unsupported outlier detection method: {method}")

    return outliers.fillna(False).astype(bool)


def handle_outliers(
    df: pd.DataFrame,
    outliers: pd.DataFrame,
    strategy: str = "clip"
) -> pd.DataFrame:
    """
    Handle detected outliers using the specified strategy.

    Args:
        df: Input DataFrame
        outliers: Boolean DataFrame indicating outlier positions
        strategy: How to handle outliers:
            - "clip": Clip values to the outlier threshold boundaries
            - "remove": Remove rows containing any outliers
            - "nan": Replace outliers with NaN
            - "keep": Keep outliers unchanged (just flag them)

    Returns:
        pd.DataFrame: DataFrame with outliers handled

    Example:
        >>> outliers = detect_outliers(df)
        >>> cleaned = handle_outliers(df, outliers, strategy="clip")
    """
    cleaned_df = _normalize_schema(df)
    if strategy == "keep":
        return cleaned_df

    if strategy == "remove":
        keep_mask = ~outliers.any(axis=1)
        return cleaned_df.loc[keep_mask].reset_index(drop=True)

    for col in outliers.columns:
        if col not in cleaned_df.columns:
            continue
        mask = outliers[col].fillna(False)
        if strategy == "nan":
            cleaned_df.loc[mask, col] = np.nan
        elif strategy == "clip":
            lower = cleaned_df[col].quantile(0.05)
            upper = cleaned_df[col].quantile(0.95)
            cleaned_df.loc[mask, col] = cleaned_df.loc[mask, col].clip(lower=lower, upper=upper)
        else:
            raise ValueError(f"Unsupported outlier handling strategy: {strategy}")

    return cleaned_df


def filter_by_criteria(
    df: pd.DataFrame,
    collector: Optional[str] = None,
    elevation_range: Optional[Tuple[float, float]] = None,
    sample_types: Optional[List[str]] = None,
    quality_levels: Optional[List[str]] = None,
    date_range: Optional[Tuple[str, str]] = None
) -> pd.DataFrame:
    """
    Filter data based on various criteria.

    All filters are combined with AND logic (all must be satisfied).

    Args:
        df: Input DataFrame
        collector: Filter to samples from this collector
        elevation_range: Tuple of (min, max) elevation in meters
        sample_types: List of sample types to include
        quality_levels: List of quality levels to include
        date_range: Tuple of (start_date, end_date) strings

    Returns:
        pd.DataFrame: Filtered DataFrame

    Example:
        >>> filtered = filter_by_criteria(
        ...     df,
        ...     collector="A. Smith",
        ...     elevation_range=(1200, 1600),
        ...     sample_types=["soil", "rock"]
        ... )
    """
    filtered = assign_study_area(df)

    if collector is not None and "collector" in filtered.columns:
        filtered = filtered[filtered["collector"] == collector]
    if elevation_range is not None and "elevation" in filtered.columns:
        min_elev, max_elev = elevation_range
        filtered = filtered[filtered["elevation"].between(min_elev, max_elev)]
    if sample_types is not None and "sample_type" in filtered.columns:
        filtered = filtered[filtered["sample_type"].isin(sample_types)]
    if quality_levels is not None:
        quality_column = "sample_quality" if "sample_quality" in filtered.columns else "qc_flag"
        if quality_column in filtered.columns:
            filtered = filtered[filtered[quality_column].isin(quality_levels)]
    if date_range is not None and "collection_date" in filtered.columns:
        start_date, end_date = date_range
        dates = pd.to_datetime(filtered["collection_date"], errors="coerce")
        filtered = filtered[dates.between(pd.to_datetime(start_date), pd.to_datetime(end_date))]

    return filtered.reset_index(drop=True)


def standardize_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize data types for all columns.

    Ensures:
    - Numeric columns are float64
    - Date columns are datetime
    - String columns are stripped of whitespace

    Args:
        df: Input DataFrame

    Returns:
        pd.DataFrame: DataFrame with standardized types
    """
    standardized = assign_study_area(df)

    numeric_columns = [col for col in ELEMENT_COLUMNS + ["utm_e", "utm_n", "elevation"] if col in standardized.columns]
    for col in numeric_columns:
        standardized[col] = pd.to_numeric(standardized[col], errors="coerce").astype("float64")

    if "collection_date" in standardized.columns:
        standardized["collection_date"] = pd.to_datetime(standardized["collection_date"], errors="coerce")

    string_columns = standardized.select_dtypes(include=["object", "string"]).columns
    for col in string_columns:
        standardized[col] = standardized[col].astype("string").str.strip()

    return standardized


def clean_data(
    df: pd.DataFrame,
    missing_strategy: str = "median",
    handle_outliers_flag: bool = True,
    outlier_strategy: str = "clip",
    standardize_types: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Main cleaning function that orchestrates all cleaning steps.

    Args:
        df: Input DataFrame
        missing_strategy: Strategy for handling missing values
        handle_outliers_flag: Whether to detect and handle outliers
        outlier_strategy: Strategy for handling outliers
        standardize_types: Whether to standardize data types

    Returns:
        Tuple containing:
            - pd.DataFrame: Cleaned DataFrame
            - Dict[str, Any]: Cleaning report with statistics

    Example:
        >>> cleaned_df, report = clean_data(raw_df)
        >>> print(f"Original: {report['original_rows']}, Cleaned: {report['final_rows']}")
    """
    original_rows = int(len(df))
    cleaned_df = df.copy()

    if standardize_types:
        cleaned_df = standardize_data_types(cleaned_df)
    else:
        cleaned_df = assign_study_area(cleaned_df)

    quality_column = "sample_quality" if "sample_quality" in cleaned_df.columns else None
    if quality_column is not None:
        cleaned_df = cleaned_df[cleaned_df[quality_column].fillna("Passed") != "Failed"].reset_index(drop=True)

    cleaned_df, imputed_counts = handle_missing_values(cleaned_df, strategy=missing_strategy)

    outlier_counts: Dict[str, int] = {}
    if handle_outliers_flag:
        outlier_flags = detect_outliers(cleaned_df)
        outlier_counts = {col: int(outlier_flags[col].sum()) for col in outlier_flags.columns}
        cleaned_df = handle_outliers(cleaned_df, outlier_flags, strategy=outlier_strategy)

    report = {
        "original_rows": original_rows,
        "final_rows": int(len(cleaned_df)),
        "rows_removed": int(original_rows - len(cleaned_df)),
        "missing_values_imputed": imputed_counts,
        "outliers_detected": outlier_counts,
        "study_areas": cleaned_df["study_area"].value_counts().to_dict() if "study_area" in cleaned_df.columns else {},
    }
    return cleaned_df.reset_index(drop=True), report


def filter_by_study_area(df: pd.DataFrame, study_area: Optional[str] = None) -> pd.DataFrame:
    """Filter samples to a named study area."""
    filtered = assign_study_area(df)
    if study_area is None or "study_area" not in filtered.columns:
        return filtered.reset_index(drop=True)
    return filtered[filtered["study_area"] == study_area].reset_index(drop=True)


def filter_by_collector(df: pd.DataFrame, collector: Optional[str] = None) -> pd.DataFrame:
    """Filter samples by collector name."""
    return filter_by_criteria(df, collector=collector)


def filter_by_elevation(df: pd.DataFrame, elevation_range: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """Filter samples by elevation dictionary with min/max keys."""
    if elevation_range is None:
        return assign_study_area(df).reset_index(drop=True)
    return filter_by_criteria(
        df,
        elevation_range=(elevation_range["min"], elevation_range["max"]),
    )
