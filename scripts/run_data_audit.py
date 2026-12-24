import argparse
import yaml
import os
import sys

# Add root directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.data_quality_audit import run_data_audit_report

def main():
    parser = argparse.ArgumentParser(description="Run Data Quality Audit for Multimodal Emotion Recordings")
    parser.add_argument("--config", type=str, default="configs/audit_config.yaml", help="Path to audit config")
    parser.add_argument("--base_dir", type=str, help="Override base directory for recordings")
    parser.add_argument("--output", type=str, help="Override output report path")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"Error: Config file {args.config} not found.")
        return

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Overrides
    if args.base_dir:
        config.setdefault("audit", {})["base_output_dir"] = args.base_dir
    if args.output:
        config.setdefault("audit", {})["output_report_path"] = args.output

    print("Starting Data Quality Audit...")
    results = run_data_audit_report(config)
    
    print(f"\nAudit complete. Total sessions processed: {results['total_sessions_found']}")
    print(f"Overall Status: {results['overall_status']}")
    
    report_path = config.get("audit", {}).get("output_report_path", "./outputs/data_audit_report.json")
    print(f"Full report saved to: {report_path}")

if __name__ == "__main__":
    main()
