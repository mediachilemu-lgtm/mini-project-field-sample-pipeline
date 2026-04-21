"""
Anomaly Detection Module
========================

This module implements anomaly detection for geochemical data,
identifying samples with unusually high element concentrations.

Classes:
    AnomalyDetector: Configurable anomaly detection class

Functions:
    detect_anomalies: Simple function for percentile-based detection
    calculate_thresholds: Calculate anomaly thresholds for elements
    get_anomaly_spatial_context: Add spatial context to detected anomalies

Example:
    >>> from pipeline.detector import detect_anomalies, AnomalyDetector
    >>> anomalies = detect_anomalies(df, percentile=95)
    >>> detector = AnomalyDetector(percentile=90)
    >>> results = detector.fit_detect(df)
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field


# Default element columns for anomaly detection
DEFAULT_ELEMENTS = ["Au_ppb", "Cu_ppm", "Pb_ppm", "Zn_ppm", "As_ppm"]


def _normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure detector logic can use either standardized or raw coordinate names."""
    normalized = df.copy()
    if "utm_e" not in normalized.columns and "utm_east" in normalized.columns:
        normalized["utm_e"] = normalized["utm_east"]
    if "utm_n" not in normalized.columns and "utm_north" in normalized.columns:
        normalized["utm_n"] = normalized["utm_north"]
    return normalized


@dataclass
class AnomalyResult:
    """Container for anomaly detection results."""
    sample_id: str
    utm_e: float
    utm_n: float
    elevation: float
    element: str
    value: float
    threshold: float
    percentile_rank: float
    is_anomaly: bool


@dataclass
class AnomalyDetector:
    """
    Configurable anomaly detector for geochemical data.

    Supports multiple detection methods and threshold configurations.

    Attributes:
        percentile: Percentile threshold for anomaly detection (default: 95)
        elements: List of elements to check (default: DEFAULT_ELEMENTS)
        method: Detection method - "percentile" or "zscore" (default: "percentile")
        zscore_threshold: Z-score threshold if method is "zscore" (default: 3.0)

    Example:
        >>> detector = AnomalyDetector(percentile=90, elements=["Au_ppb", "Cu_ppm"])
        >>> detector.fit(df)
        >>> anomalies = detector.detect(df)
    """
    percentile: int = 95
    elements: List[str] = field(default_factory=lambda: DEFAULT_ELEMENTS.copy())
    method: str = "percentile"
    zscore_threshold: float = 3.0

    # Internal state (set during fit)
    _thresholds: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _statistics: Dict[str, Dict[str, float]] = field(default_factory=dict, init=False, repr=False)
    _is_fitted: bool = field(default=False, init=False, repr=False)

    def fit(self, df: pd.DataFrame) -> "AnomalyDetector":
        """
        Fit the detector to training data.

        Calculates thresholds for each element based on the specified method.

        Args:
            df: Training DataFrame

        Returns:
            self (for method chaining)

        Example:
            >>> detector = AnomalyDetector(percentile=95)
            >>> detector.fit(training_data)
        """
        normalized = _normalize_schema(df)
        self._thresholds = {}
        self._statistics = {}
        self.elements = [element for element in self.elements if element in normalized.columns]

        for element in self.elements:
            series = pd.to_numeric(normalized[element], errors="coerce").dropna()
            if series.empty:
                continue
            mean = float(series.mean())
            std = float(series.std())
            if self.method == "percentile":
                threshold = float(np.percentile(series, self.percentile))
            elif self.method == "zscore":
                threshold = float(mean + (self.zscore_threshold * std))
            else:
                raise ValueError(f"Unsupported anomaly detection method: {self.method}")

            self._thresholds[element] = threshold
            self._statistics[element] = {
                "mean": mean,
                "std": std,
                "threshold": threshold,
                "percentile": float(self.percentile),
            }

        self._is_fitted = True
        return self

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies in new data using fitted thresholds.

        Args:
            df: DataFrame to detect anomalies in

        Returns:
            pd.DataFrame: DataFrame containing only anomalous samples
                         with columns: sample_id, utm_e, utm_n, elevation,
                         element, value, threshold, percentile_rank

        Raises:
            ValueError: If detector has not been fitted

        Example:
            >>> detector.fit(training_data)
            >>> anomalies = detector.detect(test_data)
            >>> print(f"Found {len(anomalies)} anomalous samples")
        """
        if not self._is_fitted:
            raise ValueError("Detector has not been fitted. Call fit() first.")

        normalized = _normalize_schema(df)
        records: List[Dict[str, Any]] = []

        for element in self.elements:
            if element not in normalized.columns or element not in self._thresholds:
                continue
            threshold = self._thresholds[element]
            element_values = pd.to_numeric(normalized[element], errors="coerce")
            anomaly_rows = normalized[element_values > threshold]

            valid_values = element_values.dropna().to_numpy()
            for _, row in anomaly_rows.iterrows():
                value = float(row[element])
                percentile_rank = float((valid_values <= value).mean() * 100) if len(valid_values) else np.nan
                records.append(
                    {
                        "sample_id": row.get("sample_id"),
                        "utm_e": row.get("utm_e", np.nan),
                        "utm_n": row.get("utm_n", np.nan),
                        "elevation": row.get("elevation", np.nan),
                        "element": element,
                        "value": value,
                        "threshold": threshold,
                        "percentile_rank": percentile_rank,
                    }
                )

        anomalies = pd.DataFrame(records)
        if anomalies.empty:
            return pd.DataFrame(columns=["sample_id", "utm_e", "utm_n", "elevation", "element", "value", "threshold", "percentile_rank"])
        return anomalies.sort_values(["value", "sample_id"], ascending=[False, True]).reset_index(drop=True)

    def fit_detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit detector and detect anomalies in one step.

        Args:
            df: DataFrame to fit and detect on

        Returns:
            pd.DataFrame: Anomaly DataFrame

        Example:
            >>> detector = AnomalyDetector(percentile=95)
            >>> anomalies = detector.fit_detect(df)
        """
        return self.fit(df).detect(df)

    def get_thresholds(self) -> Dict[str, float]:
        """
        Get calculated thresholds for each element.

        Returns:
            Dict mapping element names to threshold values

        Raises:
            ValueError: If detector has not been fitted
        """
        if not self._is_fitted:
            raise ValueError("Detector has not been fitted. Call fit() first.")
        return self._thresholds.copy()

    def get_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Get calculated statistics for each element.

        Returns:
            Dict mapping element names to statistics dictionaries

        Raises:
            ValueError: If detector has not been fitted
        """
        if not self._is_fitted:
            raise ValueError("Detector has not been fitted. Call fit() first.")
        return {k: v.copy() for k, v in self._statistics.items()}


def detect_anomalies(
    df: pd.DataFrame,
    percentile: int = 95,
    elements: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Simple function for percentile-based anomaly detection.

    This is a convenience function that wraps AnomalyDetector.

    Args:
        df: Input DataFrame
        percentile: Percentile threshold (default: 95)
        elements: Elements to check (default: DEFAULT_ELEMENTS)

    Returns:
        pd.DataFrame: Anomaly DataFrame with sample details

    Example:
        >>> anomalies = detect_anomalies(df, percentile=90)
        >>> high_gold = anomalies[anomalies["element"] == "Au_ppb"]
    """
    elements = elements or DEFAULT_ELEMENTS
    detector = AnomalyDetector(percentile=percentile, elements=elements)
    return detector.fit_detect(df)


def calculate_thresholds(
    df: pd.DataFrame,
    percentile: int = 95,
    elements: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Calculate anomaly thresholds for each element.

    Args:
        df: Input DataFrame
        percentile: Percentile to use as threshold
        elements: Elements to calculate thresholds for

    Returns:
        Dict mapping element names to threshold values

    Example:
        >>> thresholds = calculate_thresholds(df, percentile=95)
        >>> print(f"Au threshold: {thresholds['Au_ppb']:.2f} ppb")
    """
    elements = elements or DEFAULT_ELEMENTS
    normalized = _normalize_schema(df)
    thresholds: Dict[str, float] = {}

    for element in elements:
        if element not in normalized.columns:
            continue
        series = pd.to_numeric(normalized[element], errors="coerce").dropna()
        if series.empty:
            continue
        thresholds[element] = float(np.percentile(series, percentile))

    return thresholds


def get_anomaly_spatial_context(
    anomalies: pd.DataFrame,
    df: pd.DataFrame,
    radius: float = 500.0
) -> pd.DataFrame:
    """
    Add spatial context to detected anomalies.

    For each anomaly, finds nearby samples and calculates:
    - Number of nearby samples
    - Average values of nearby samples
    - Whether there are clustered anomalies

    Args:
        anomalies: DataFrame of detected anomalies
        df: Full sample DataFrame
        radius: Search radius in meters (default: 500)

    Returns:
        pd.DataFrame: Anomaly DataFrame with added spatial context columns

    Example:
        >>> anomalies = detect_anomalies(df)
        >>> with_context = get_anomaly_spatial_context(anomalies, df)
        >>> clustered = with_context[with_context["nearby_anomalies"] > 2]
    """
    if anomalies.empty:
        return anomalies.copy()

    full_df = _normalize_schema(df)
    contextual = anomalies.copy()
    anomaly_pairs = set(zip(contextual["sample_id"], contextual["element"]))

    nearby_counts: List[int] = []
    nearby_means: List[float] = []
    nearby_anomalies: List[int] = []

    east = pd.to_numeric(full_df["utm_e"], errors="coerce").to_numpy()
    north = pd.to_numeric(full_df["utm_n"], errors="coerce").to_numpy()

    for _, anomaly in contextual.iterrows():
        distances = np.sqrt((east - anomaly["utm_e"]) ** 2 + (north - anomaly["utm_n"]) ** 2)
        nearby = full_df.loc[distances <= radius]
        nearby_counts.append(int(len(nearby)))

        element = anomaly["element"]
        if element in nearby.columns:
            nearby_means.append(float(pd.to_numeric(nearby[element], errors="coerce").mean()))
            nearby_anomalies.append(
                int(sum((sample_id, element) in anomaly_pairs for sample_id in nearby["sample_id"]))
            )
        else:
            nearby_means.append(np.nan)
            nearby_anomalies.append(0)

    contextual["nearby_samples"] = nearby_counts
    contextual["nearby_mean_value"] = nearby_means
    contextual["nearby_anomalies"] = nearby_anomalies
    return contextual


def summarize_anomalies(
    anomalies: pd.DataFrame,
    df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Generate a summary of detected anomalies.

    Args:
        anomalies: DataFrame of detected anomalies
        df: Full sample DataFrame (for calculating percentages)

    Returns:
        Dict containing:
            - total_anomalies: Total number of anomalous samples
            - by_element: Count of anomalies per element
            - spatial_extent: Bounding box of anomaly locations
            - percentage: Percent of total samples that are anomalies

    Example:
        >>> summary = summarize_anomalies(anomalies, df)
        >>> print(f"Found {summary['total_anomalies']} anomalies ({summary['percentage']:.1f}%)")
    """
    total_unique_samples = int(anomalies["sample_id"].nunique()) if not anomalies.empty else 0
    by_element = anomalies["element"].value_counts().to_dict() if not anomalies.empty else {}

    if anomalies.empty:
        spatial_extent = {"min_utm_e": None, "max_utm_e": None, "min_utm_n": None, "max_utm_n": None}
    else:
        spatial_extent = {
            "min_utm_e": float(anomalies["utm_e"].min()),
            "max_utm_e": float(anomalies["utm_e"].max()),
            "min_utm_n": float(anomalies["utm_n"].min()),
            "max_utm_n": float(anomalies["utm_n"].max()),
        }

    return {
        "total_anomalies": total_unique_samples,
        "by_element": by_element,
        "spatial_extent": spatial_extent,
        "percentage": float((total_unique_samples / len(df)) * 100) if len(df) else 0.0,
    }
