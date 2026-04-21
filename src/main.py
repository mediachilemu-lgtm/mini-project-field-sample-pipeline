"""
Field Sample Pipeline - Main Entry Point

This is the main script that orchestrates the entire field sample
analysis pipeline using your variant-specific parameters.

Run this script to execute the complete pipeline:
    python main.py

The pipeline will:
1. Load field sample data
2. Clean and validate the data
3. Filter by your assigned study area and collector
4. Analyze element concentrations
5. Detect anomalies using your assigned percentile threshold
6. Generate visualizations
7. Create a comprehensive report
"""

import json
import sys
from pathlib import Path

# Add the pipeline package to the path
sys.path.insert(0, str(Path(__file__).parent))

from pipeline import loader, cleaner, analyzer, detector, visualizer, reporter


ELEMENT_COLUMN_MAP = {
    "Au": "Au_ppb",
    "Cu": "Cu_ppm",
    "Pb": "Pb_ppm",
    "Zn": "Zn_ppm",
    "As": "As_ppm",
    "Fe": "Fe_pct",
}


def load_variant_config():
    """Load the student's variant configuration."""
    config_path = Path(__file__).parent.parent / ".variant_config.json"
    if config_path.exists():
        with open(config_path) as f:
            return json.load(f)
    else:
        scripts_dir = Path(__file__).parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        try:
            from get_variant import get_my_variant
            variant = get_my_variant()
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(variant, f, indent=2)
            return variant
        except Exception:
            print("Warning: No variant config found. Using defaults.")
            return {
                "parameters": {
                    "study_area": "Northern Zone",
                    "target_elements": ["Au", "Cu", "Pb"],
                    "collector_filter": "A. Smith",
                    "elevation_range": {"min": 1200, "max": 1600},
                    "anomaly_percentile": 95,
                    "num_samples": 800
                }
            }


def _resolve_target_elements(target_elements):
    """Convert short element codes from the variant config into dataframe columns."""
    resolved = []
    for element in target_elements:
        resolved.append(ELEMENT_COLUMN_MAP.get(element, element))
    return resolved


def run_pipeline():
    """
    Run the complete field sample analysis pipeline.

    This function orchestrates all pipeline stages using
    the student's variant-specific parameters.

    Returns:
        dict: Pipeline results containing analysis and report paths
    """
    config = load_variant_config()
    params = config["parameters"]
    target_elements = _resolve_target_elements(params.get("target_elements", []))

    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "field_samples.csv"
    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    data, load_stats = loader.load_and_validate(str(data_path), strict=False)
    requested_samples = params.get("num_samples")
    if requested_samples is not None and len(data) > requested_samples:
        data = data.head(requested_samples).copy()

    cleaned_data, cleaning_report = cleaner.clean_data(data)
    filtered_data = cleaner.filter_by_study_area(cleaned_data, params.get("study_area"))
    filtered_data = cleaner.filter_by_collector(filtered_data, params.get("collector_filter"))
    filtered_data = cleaner.filter_by_elevation(filtered_data, params.get("elevation_range"))

    analysis_results = analyzer.generate_analysis_summary(filtered_data, elements=target_elements)
    anomalies = detector.detect_anomalies(
        filtered_data,
        percentile=params.get("anomaly_percentile", 95),
        elements=target_elements,
    )
    anomaly_context = detector.get_anomaly_spatial_context(anomalies, filtered_data)
    anomaly_summary = detector.summarize_anomalies(anomaly_context, filtered_data)

    figure_paths = visualizer.create_all_plots(
        filtered_data,
        anomaly_context,
        params,
        output_dir=str(output_dir),
    )

    report = reporter.generate_text_report(analysis_results, anomaly_context, config)
    text_report_path = output_dir / "analysis_report.txt"
    html_report_path = output_dir / "analysis_report.html"
    reporter.save_report(report, str(text_report_path))
    reporter.save_report(
        reporter.generate_html_report(analysis_results, anomaly_context, figure_paths, config),
        str(html_report_path),
        format_type="html",
    )

    return {
        "status": "complete",
        "loaded_samples": len(data),
        "filtered_samples": len(filtered_data),
        "anomaly_count": int(len(anomaly_context)),
        "report_path": str(text_report_path),
        "html_report_path": str(html_report_path),
        "figure_paths": figure_paths,
        "load_stats": load_stats,
        "cleaning_report": cleaning_report,
        "anomaly_summary": anomaly_summary,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Field Sample Analysis Pipeline")
    print("=" * 60)

    # Load and display variant info
    config = load_variant_config()
    params = config.get("parameters", {})

    print(f"\nStudent ID: {config.get('student_id', 'Unknown')}")
    print(f"Study Area: {params.get('study_area', 'Not set')}")
    print(f"Target Elements: {params.get('target_elements', [])}")
    print(f"Collector Filter: {params.get('collector_filter', 'None')}")
    print(f"Anomaly Percentile: {params.get('anomaly_percentile', 95)}")

    print("\n" + "-" * 60)
    print("Running pipeline...")
    print("-" * 60)

    results = run_pipeline()

    if results:
        print("\nPipeline completed successfully!")
        print(f"Results: {results}")
    else:
        print("\nPipeline not yet implemented.")
        print("Complete the TODO sections in each module to run the full pipeline.")
