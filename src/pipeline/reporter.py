"""
Reporter Module - Generate reports from analysis results.

This module handles report generation for the field sample pipeline.

Students should implement:
- generate_text_report(): Create a text summary report
- generate_html_report(): Create an HTML report with formatting
- save_report(): Save report to file
- create_executive_summary(): Create a brief executive summary
"""

from pathlib import Path


def _format_table_frame(frame):
    """Render a pandas DataFrame or a generic value as text."""
    if frame is None:
        return "None"
    to_string = getattr(frame, "to_string", None)
    if callable(to_string):
        return to_string()
    return str(frame)


def generate_text_report(analysis_results, anomalies, variant_config):
    """
    Generate a text report from analysis results.

    Parameters:
        analysis_results: Dictionary containing analysis statistics
        anomalies: DataFrame of detected anomalies
        variant_config: Student's variant configuration

    Returns:
        str: Formatted text report
    """
    params = variant_config.get("parameters", {})
    descriptive_stats = analysis_results.get("descriptive_stats")
    significant_correlations = analysis_results.get("significant_correlations", [])
    anomaly_counts = anomalies["element"].value_counts().to_dict() if getattr(anomalies, "empty", True) is False else {}

    lines = [
        "Field Sample Analysis Report",
        "=" * 30,
        f"Student ID: {variant_config.get('student_id', 'Unknown')}",
        f"Study Area: {params.get('study_area', 'Unknown')}",
        f"Target Elements: {', '.join(params.get('target_elements', []))}",
        f"Collector Filter: {params.get('collector_filter', 'None')}",
        f"Elevation Range: {params.get('elevation_range', {})}",
        f"Anomaly Percentile: {params.get('anomaly_percentile', 'Unknown')}",
        f"Requested Sample Count: {params.get('num_samples', 'Unknown')}",
        "",
        "Descriptive Statistics",
        "-" * 22,
        _format_table_frame(descriptive_stats),
        "",
        "Anomaly Summary",
        "-" * 15,
        f"Detected anomaly rows: {len(anomalies) if anomalies is not None else 0}",
        f"Anomalies by element: {anomaly_counts}",
        "",
        "Significant Correlations",
        "-" * 24,
    ]

    if significant_correlations:
        for correlation in significant_correlations[:10]:
            lines.append(
                f"{correlation['element_1']} vs {correlation['element_2']}: "
                f"r={correlation['correlation']:.3f}, p={correlation['p_value']:.4f}"
            )
    else:
        lines.append("No significant correlations exceeded the reporting threshold.")

    return "\n".join(lines)


def generate_html_report(analysis_results, anomalies, figures, variant_config):
    """
    Generate an HTML report with embedded figures.

    Parameters:
        analysis_results: Dictionary containing analysis statistics
        anomalies: DataFrame of detected anomalies
        figures: List of matplotlib figure objects or paths
        variant_config: Student's variant configuration

    Returns:
        str: HTML formatted report
    """
    text_report = generate_text_report(analysis_results, anomalies, variant_config)
    figure_items = []
    for figure in figures or []:
        figure_items.append(f"<li>{figure}</li>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Field Sample Analysis Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem; line-height: 1.5; }}
    pre {{ background: #f4f4f4; padding: 1rem; border-radius: 6px; overflow-x: auto; }}
  </style>
</head>
<body>
  <h1>Field Sample Analysis Report</h1>
  <pre>{text_report}</pre>
  <h2>Generated Figures</h2>
  <ul>{''.join(figure_items)}</ul>
</body>
</html>"""


def save_report(report_content, output_path, format_type="text"):
    """
    Save report to a file.

    Parameters:
        report_content: String content of the report
        output_path: Path to save the report
        format_type: "text" or "html"

    Returns:
        bool: True if save successful, False otherwise
    """
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report_content or "", encoding="utf-8")
        return True
    except OSError:
        return False


def create_executive_summary(analysis_results, anomalies, variant_config):
    """
    Create a brief executive summary of findings.

    Parameters:
        analysis_results: Dictionary containing analysis statistics
        anomalies: DataFrame of detected anomalies
        variant_config: Student's variant configuration

    Returns:
        str: Brief executive summary (3-5 sentences)
    """
    params = variant_config.get("parameters", {})
    descriptive_stats = analysis_results.get("descriptive_stats")
    mean_summary = ""
    if descriptive_stats is not None and not descriptive_stats.empty and "mean" in descriptive_stats.index:
        mean_summary = ", ".join(
            f"{column} mean {descriptive_stats.loc['mean', column]:.2f}"
            for column in descriptive_stats.columns[:3]
        )
    anomaly_count = len(anomalies) if anomalies is not None else 0
    return (
        f"The analysis focused on the {params.get('study_area', 'assigned study area')} samples collected by "
        f"{params.get('collector_filter', 'the assigned collector')}. "
        f"Target elements were {', '.join(params.get('target_elements', []))}, assessed within the requested "
        f"elevation range {params.get('elevation_range', {})}. "
        f"{anomaly_count} anomaly rows were detected at the {params.get('anomaly_percentile', 'configured')}th percentile threshold. "
        f"Key concentration averages: {mean_summary or 'insufficient data for summary statistics'}."
    )


def generate_report(analysis_results, anomalies, variant_config):
    """Backward-compatible alias used by the package init."""
    return generate_text_report(analysis_results, anomalies, variant_config)


def export_results(report_content, output_path, format_type="text"):
    """Backward-compatible alias used by the package init."""
    return save_report(report_content, output_path, format_type=format_type)
