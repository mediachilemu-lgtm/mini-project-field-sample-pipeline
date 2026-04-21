"""
Visualization Module
====================

This module creates publication-quality visualizations for
geochemical data analysis, including histograms, spatial plots,
and multi-panel summary figures.

Functions:
    create_summary_plot: Create multi-panel summary visualization
    plot_element_histograms: Plot distribution histograms for elements
    plot_spatial_distribution: Plot sample locations with color-coded values
    plot_anomaly_map: Plot detected anomalies on spatial map
    apply_professional_style: Apply consistent styling to figures

Example:
    >>> from pipeline.visualizer import create_summary_plot, plot_spatial_distribution
    >>> fig = create_summary_plot(df, stats, anomalies)
    >>> fig.savefig("output/analysis_plot.png", dpi=300)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
from matplotlib.gridspec import GridSpec


# Default element columns for visualization
DEFAULT_ELEMENTS = ["Au_ppb", "Cu_ppm", "Pb_ppm", "Zn_ppm", "As_ppm"]

# Professional color palette
COLORS = {
    "primary": "#2C3E50",
    "secondary": "#3498DB",
    "accent": "#E74C3C",
    "success": "#27AE60",
    "warning": "#F39C12",
    "neutral": "#95A5A6",
}

# Element-specific colors
ELEMENT_COLORS = {
    "Au_ppb": "#FFD700",  # Gold
    "Cu_ppm": "#B87333",  # Copper
    "Pb_ppm": "#4A4A4A",  # Lead (gray)
    "Zn_ppm": "#7EB4D2",  # Zinc (light blue)
    "As_ppm": "#8B4513",  # Arsenic (brown)
    "Fe_pct": "#C0392B",  # Iron (rust red)
}


def _available_elements(df: pd.DataFrame, elements: Optional[List[str]]) -> List[str]:
    chosen = elements or DEFAULT_ELEMENTS
    return [element for element in chosen if element in df.columns]


def apply_professional_style(ax: Axes, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    """
    Apply consistent professional styling to an axis.

    Args:
        ax: Matplotlib Axes object
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label

    Example:
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, y)
        >>> apply_professional_style(ax, "My Plot", "X", "Y")
    """
    ax.set_title(title, fontsize=12, fontweight="bold", color=COLORS["primary"])
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, colors=COLORS["primary"])
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.xaxis.grid(False)


def plot_element_histograms(
    df: pd.DataFrame,
    elements: Optional[List[str]] = None,
    bins: int = 30,
    figsize: Tuple[int, int] = (12, 8)
) -> Figure:
    """
    Create histograms showing distribution of element concentrations.

    Args:
        df: Input DataFrame with element columns
        elements: Elements to plot (default: DEFAULT_ELEMENTS)
        bins: Number of histogram bins (default: 30)
        figsize: Figure size in inches (default: (12, 8))

    Returns:
        matplotlib Figure object

    Example:
        >>> fig = plot_element_histograms(df, elements=["Au_ppb", "Cu_ppm"])
        >>> fig.savefig("histograms.png")
    """
    elements = _available_elements(df, elements)
    n_elements = max(len(elements), 1)
    ncols = 2
    nrows = int(np.ceil(n_elements / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for ax in axes.flat:
        ax.set_visible(False)

    for ax, element in zip(axes.flat, elements):
        ax.set_visible(True)
        series = pd.to_numeric(df[element], errors="coerce").dropna()
        color = ELEMENT_COLORS.get(element, COLORS["secondary"])
        ax.hist(series, bins=bins, color=color, alpha=0.75, edgecolor="black")
        ax.axvline(series.mean(), color=COLORS["accent"], linestyle="--", linewidth=1.5, label=f"Mean {series.mean():.2f}")
        ax.axvline(series.median(), color=COLORS["success"], linestyle="-", linewidth=1.5, label=f"Median {series.median():.2f}")
        apply_professional_style(ax, title=f"{element} Distribution", xlabel=element, ylabel="Frequency")
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    return fig


def plot_spatial_distribution(
    df: pd.DataFrame,
    element: str,
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = "viridis",
    anomaly_threshold: Optional[float] = None
) -> Figure:
    """
    Create spatial plot showing element distribution across sample locations.

    Args:
        df: Input DataFrame with utm_e, utm_n, and element columns
        element: Element column to visualize
        figsize: Figure size in inches
        cmap: Colormap name (default: "viridis")
        anomaly_threshold: If provided, mark samples above this threshold

    Returns:
        matplotlib Figure object

    Example:
        >>> fig = plot_spatial_distribution(df, "Au_ppb", anomaly_threshold=100)
        >>> fig.savefig("au_spatial.png")
    """
    figure, ax = plt.subplots(figsize=figsize)
    east = pd.to_numeric(df["utm_e"], errors="coerce")
    north = pd.to_numeric(df["utm_n"], errors="coerce")
    values = pd.to_numeric(df[element], errors="coerce")

    scatter = ax.scatter(east, north, c=values, cmap=cmap, s=50, alpha=0.8, edgecolors="none")
    plt.colorbar(scatter, ax=ax, label=element)

    if anomaly_threshold is not None:
        anomaly_mask = values > anomaly_threshold
        ax.scatter(
            east[anomaly_mask],
            north[anomaly_mask],
            s=90,
            marker="^",
            facecolors="none",
            edgecolors=COLORS["accent"],
            linewidths=1.2,
            label="Above threshold",
        )
        ax.legend(frameon=False)

    apply_professional_style(ax, title=f"Spatial Distribution of {element}", xlabel="UTM Easting", ylabel="UTM Northing")
    ax.set_aspect("equal")
    return figure


def plot_anomaly_map(
    df: pd.DataFrame,
    anomalies: pd.DataFrame,
    element: str,
    figsize: Tuple[int, int] = (10, 8)
) -> Figure:
    """
    Create map highlighting anomalous samples.

    Args:
        df: Full DataFrame with all samples
        anomalies: DataFrame of detected anomalies
        element: Element to display
        figsize: Figure size in inches

    Returns:
        matplotlib Figure object

    Example:
        >>> fig = plot_anomaly_map(df, anomalies, "Au_ppb")
        >>> fig.savefig("anomaly_map.png")
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(df["utm_e"], df["utm_n"], c="lightgray", s=20, alpha=0.5, label="Samples")

    element_anomalies = anomalies[anomalies["element"] == element] if not anomalies.empty else anomalies
    if element_anomalies is not None and not element_anomalies.empty:
        scatter = ax.scatter(
            element_anomalies["utm_e"],
            element_anomalies["utm_n"],
            c=element_anomalies["value"],
            cmap="Reds",
            s=90,
            marker="D",
            edgecolors="black",
            linewidths=0.5,
            label="Anomalies",
        )
        plt.colorbar(scatter, ax=ax, label=f"{element} anomaly value")

    ax.legend(frameon=False)
    apply_professional_style(ax, title=f"{element} Anomaly Map", xlabel="UTM Easting", ylabel="UTM Northing")
    ax.set_aspect("equal")
    return fig


def plot_correlation_heatmap(
    correlation_matrix: pd.DataFrame,
    figsize: Tuple[int, int] = (8, 6)
) -> Figure:
    """
    Create heatmap visualization of correlation matrix.

    Args:
        correlation_matrix: Correlation DataFrame from analyzer module
        figsize: Figure size in inches

    Returns:
        matplotlib Figure object

    Example:
        >>> corr = correlation_analysis(df)
        >>> fig = plot_correlation_heatmap(corr)
        >>> fig.savefig("correlations.png")
    """
    fig, ax = plt.subplots(figsize=figsize)
    if correlation_matrix.empty:
        ax.text(0.5, 0.5, "No correlation data", ha="center", va="center")
        ax.axis("off")
        return fig

    im = ax.imshow(correlation_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Correlation")
    ax.set_xticks(range(len(correlation_matrix.columns)))
    ax.set_yticks(range(len(correlation_matrix.index)))
    ax.set_xticklabels(correlation_matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(correlation_matrix.index)

    for i in range(len(correlation_matrix.index)):
        for j in range(len(correlation_matrix.columns)):
            ax.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)

    apply_professional_style(ax, title="Element Correlation Heatmap")
    return fig


def create_summary_plot(
    df: pd.DataFrame,
    statistics: pd.DataFrame,
    anomalies: pd.DataFrame,
    elements: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (16, 12)
) -> Figure:
    """
    Create comprehensive multi-panel summary visualization.

    Creates a figure with:
    - Histograms for each element
    - Spatial distribution of primary element
    - Anomaly locations
    - Summary statistics table

    Args:
        df: Cleaned DataFrame
        statistics: Statistics DataFrame from analyzer
        anomalies: Anomaly DataFrame from detector
        elements: Elements to include (default: first 3 of DEFAULT_ELEMENTS)
        figsize: Figure size in inches

    Returns:
        matplotlib Figure object

    Example:
        >>> fig = create_summary_plot(df, stats, anomalies)
        >>> fig.savefig("output/analysis_plot.png", dpi=300, bbox_inches='tight')
    """
    elements = _available_elements(df, elements)[:3]
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 1.2, 0.9])

    for index, element in enumerate(elements):
        ax = fig.add_subplot(gs[0, index])
        series = pd.to_numeric(df[element], errors="coerce").dropna()
        ax.hist(series, bins=20, color=ELEMENT_COLORS.get(element, COLORS["secondary"]), alpha=0.8, edgecolor="black")
        ax.axvline(series.mean(), color=COLORS["accent"], linestyle="--", linewidth=1.2)
        apply_professional_style(ax, title=f"{element} Histogram", xlabel=element, ylabel="Freq.")

    primary_element = elements[0] if elements else (DEFAULT_ELEMENTS[0] if DEFAULT_ELEMENTS[0] in df.columns else None)

    ax_spatial = fig.add_subplot(gs[1, :2])
    if primary_element:
        scatter = ax_spatial.scatter(df["utm_e"], df["utm_n"], c=df[primary_element], cmap="viridis", s=35, alpha=0.8)
        plt.colorbar(scatter, ax=ax_spatial, label=primary_element)
    apply_professional_style(ax_spatial, title="Spatial Distribution", xlabel="UTM Easting", ylabel="UTM Northing")
    ax_spatial.set_aspect("equal")

    ax_anomaly = fig.add_subplot(gs[1, 2])
    if primary_element:
        ax_anomaly.scatter(df["utm_e"], df["utm_n"], c="lightgray", s=18, alpha=0.5)
        primary_anomalies = anomalies[anomalies["element"] == primary_element] if not anomalies.empty else anomalies
        if primary_anomalies is not None and not primary_anomalies.empty:
            ax_anomaly.scatter(primary_anomalies["utm_e"], primary_anomalies["utm_n"], c=COLORS["accent"], s=65, marker="D")
    apply_professional_style(ax_anomaly, title="Anomaly Locations", xlabel="UTM Easting", ylabel="UTM Northing")
    ax_anomaly.set_aspect("equal")

    ax_table = fig.add_subplot(gs[2, :])
    ax_table.axis("off")
    display_stats = statistics.loc[[idx for idx in ["count", "mean", "std", "min", "max"] if idx in statistics.index], elements] if not statistics.empty and elements else pd.DataFrame()
    if not display_stats.empty:
        table = ax_table.table(
            cellText=np.round(display_stats.values, 2),
            rowLabels=display_stats.index,
            colLabels=display_stats.columns,
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.3)
    else:
        ax_table.text(0.5, 0.5, "No statistics available", ha="center", va="center")

    fig.suptitle("Field Sample Summary", fontsize=16, fontweight="bold", color=COLORS["primary"])
    fig.tight_layout()
    return fig


def save_figure(
    fig: Figure,
    filepath: str,
    dpi: int = 300,
    transparent: bool = False
) -> None:
    """
    Save figure with publication-quality settings.

    Args:
        fig: Figure to save
        filepath: Output file path
        dpi: Resolution in dots per inch (default: 300)
        transparent: Whether background should be transparent

    Example:
        >>> fig = create_summary_plot(df, stats, anomalies)
        >>> save_figure(fig, "output/analysis_plot.png")
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", transparent=transparent)
    plt.close(fig)


def create_all_plots(
    df: pd.DataFrame,
    anomalies: pd.DataFrame,
    params: Dict[str, Any],
    output_dir: Optional[str] = None,
) -> List[str]:
    """Generate and optionally save a compact set of project figures."""
    available_elements = _available_elements(df, [f"{element}_ppb" if element == "Au" else f"{element}_ppm" for element in params.get("target_elements", [])])
    if not available_elements:
        available_elements = _available_elements(df, DEFAULT_ELEMENTS[:3])

    output_paths: List[str] = []
    target_dir = Path(output_dir) if output_dir is not None else None

    hist_fig = plot_element_histograms(df, elements=available_elements[:3])
    if target_dir is not None:
        hist_path = str(target_dir / "element_histograms.png")
        save_figure(hist_fig, hist_path)
        output_paths.append(hist_path)

    if available_elements:
        thresholds = {element: float(np.percentile(pd.to_numeric(df[element], errors="coerce").dropna(), params.get("anomaly_percentile", 95))) for element in available_elements if element in df.columns}
        spatial_fig = plot_spatial_distribution(df, available_elements[0], anomaly_threshold=thresholds.get(available_elements[0]))
        if target_dir is not None:
            spatial_path = str(target_dir / f"{available_elements[0]}_spatial.png")
            save_figure(spatial_fig, spatial_path)
            output_paths.append(spatial_path)

        anomaly_fig = plot_anomaly_map(df, anomalies, available_elements[0])
        if target_dir is not None:
            anomaly_path = str(target_dir / f"{available_elements[0]}_anomalies.png")
            save_figure(anomaly_fig, anomaly_path)
            output_paths.append(anomaly_path)

    return output_paths
