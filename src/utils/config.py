"""
Configuration utility for loading YAML settings across the project.
"""
import os
import yaml
from typing import Dict, Any

def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file safely."""
    if not os.path.isabs(path):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(base_dir, path)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
