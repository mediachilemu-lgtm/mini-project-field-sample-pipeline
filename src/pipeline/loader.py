"""
Data Loading and Validation Module
==================================

This module handles loading field sample data from CSV files
and validating the data structure and content.

Functions:
    load_samples: Load sample data from a CSV file
    validate_data: Validate data structure and required columns
    get_loading_statistics: Report statistics about loaded data

Example:
    >>> from pipeline.loader import load_samples, validate_data
    >>> df = load_samples("data/field_samples.csv")
    >>> is_valid, errors = validate_data(df)
"""

import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any


# Required columns for field sample data
REQUIRED_COLUMNS = [
    "sample_id",
    "utm_e",
    "utm_n",
    "elevation",
    "collector",
    "collection_date",
    "sample_type",
]

# Element columns that should be present
ELEMENT_COLUMNS = [
    "Au_ppb",
    "Cu_ppm",
    "Pb_ppm",
    "Zn_ppm",
    "As_ppm",
    "Fe_pct",
]

ALIASED_COLUMNS = {
    "utm_east": "utm_e",
    "utm_north": "utm_n",
    "rock_type": "sample_type",
    "qc_flag": "sample_quality",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create standardized column aliases when the source schema differs."""
    normalized = df.copy()
    for source, target in ALIASED_COLUMNS.items():
        if target not in normalized.columns and source in normalized.columns:
            normalized[target] = normalized[source]
    return normalized


def load_samples(
    filepath: str,
    encoding: str = "utf-8",
    parse_dates: bool = True
) -> pd.DataFrame:
    """
    Load field sample data from a CSV file.

    Handles common encoding issues and provides informative error messages
    when data loading fails.

    Args:
        filepath: Path to the CSV file containing sample data
        encoding: File encoding (default: utf-8, will try latin-1 as fallback)
        parse_dates: Whether to parse date columns (default: True)

    Returns:
        pd.DataFrame: Loaded sample data

    Raises:
        FileNotFoundError: If the specified file does not exist
        ValueError: If the file cannot be parsed as CSV

    Example:
        >>> df = load_samples("data/field_samples.csv")
        >>> print(f"Loaded {len(df)} samples")
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Field sample file not found: {filepath}")

    read_kwargs: Dict[str, Any] = {}
    if parse_dates:
        read_kwargs["parse_dates"] = ["collection_date"]

    try:
        df = pd.read_csv(path, encoding=encoding, **read_kwargs)
    except UnicodeDecodeError:
        fallback_encoding = "latin-1" if encoding.lower() != "latin-1" else "utf-8"
        df = pd.read_csv(path, encoding=fallback_encoding, **read_kwargs)
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse CSV file: {filepath}") from exc

    return _normalize_columns(df)


def validate_data(
    df: pd.DataFrame,
    required_cols: Optional[List[str]] = None,
    element_cols: Optional[List[str]] = None
) -> Tuple[bool, List[str]]:
    """
    Validate the structure and content of loaded sample data.

    Checks for:
    - Presence of required columns
    - Presence of element columns
    - Valid data types
    - No completely empty required columns

    Args:
        df: DataFrame to validate
        required_cols: List of required column names (default: REQUIRED_COLUMNS)
        element_cols: List of element column names (default: ELEMENT_COLUMNS)

    Returns:
        Tuple containing:
            - bool: True if validation passes, False otherwise
            - List[str]: List of validation error messages (empty if valid)

    Example:
        >>> is_valid, errors = validate_data(df)
        >>> if not is_valid:
        ...     for error in errors:
        ...         print(f"Validation error: {error}")
    """
    required_cols = required_cols or REQUIRED_COLUMNS
    element_cols = element_cols or ELEMENT_COLUMNS

    normalized = _normalize_columns(df)
    errors: List[str] = []

    missing_required = [col for col in required_cols if col not in normalized.columns]
    missing_elements = [col for col in element_cols if col not in normalized.columns]

    if missing_required:
        errors.append(f"Missing required columns: {', '.join(missing_required)}")
    if missing_elements:
        errors.append(f"Missing element columns: {', '.join(missing_elements)}")

    for column in required_cols:
        if column in normalized.columns and normalized[column].isna().all():
            errors.append(f"Required column '{column}' is completely empty")

    return len(errors) == 0, errors


def get_loading_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate statistics about the loaded data.

    Provides a summary of the loaded data including:
    - Total number of samples
    - Number of unique collectors
    - Date range of collection
    - Count of each sample type
    - Missing value counts per column

    Args:
        df: Loaded DataFrame

    Returns:
        Dict containing loading statistics

    Example:
        >>> stats = get_loading_statistics(df)
        >>> print(f"Total samples: {stats['total_samples']}")
    """
    normalized = _normalize_columns(df)
    date_min = None
    date_max = None
    if "collection_date" in normalized.columns:
        dates = pd.to_datetime(normalized["collection_date"], errors="coerce")
        if dates.notna().any():
            date_min = dates.min().isoformat()
            date_max = dates.max().isoformat()

    sample_type_col = "sample_type" if "sample_type" in normalized.columns else None

    return {
        "total_samples": int(len(normalized)),
        "unique_collectors": int(normalized["collector"].nunique()) if "collector" in normalized.columns else 0,
        "date_range": {"min": date_min, "max": date_max},
        "sample_types": normalized[sample_type_col].value_counts(dropna=False).to_dict() if sample_type_col else {},
        "missing_values": normalized.isna().sum().to_dict(),
    }


def load_and_validate(
    filepath: str,
    strict: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convenience function to load and validate data in one step.

    Args:
        filepath: Path to the CSV file
        strict: If True, raises ValueError on validation errors

    Returns:
        Tuple containing:
            - pd.DataFrame: Loaded and validated data
            - Dict: Loading statistics

    Raises:
        ValueError: If strict=True and validation fails
    """
    df = load_samples(filepath)
    is_valid, errors = validate_data(df)

    if strict and not is_valid:
        raise ValueError("Validation failed: " + "; ".join(errors))

    stats = get_loading_statistics(df)
    stats["validation_passed"] = is_valid
    stats["validation_errors"] = errors
    return df, stats
