"""
Export utilities for saving forecasts and results
"""

import pandas as pd
import json
import os
from datetime import datetime
from typing import Dict, Any


class ExportManager:
    """Manages export of forecasts, metrics, and configurations"""
    
    def __init__(self, output_dir: str = 'outputs'):
        """
        Initialize export manager
        
        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
    
    def export_forecast_csv(self, forecast_df: pd.DataFrame, filename: str = None) -> str:
        """
        Export forecast to CSV
        
        Args:
            forecast_df: Forecast dataframe
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"forecast_{timestamp}.csv"
        
        filepath = os.path.join(self.output_dir, filename)
        forecast_df.to_csv(filepath, index=False)
        
        return filepath
    
    def export_metrics_csv(self, metrics: Dict[str, Any], filename: str = None) -> str:
        """
        Export metrics to CSV
        
        Args:
            metrics: Dictionary of metrics
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_{timestamp}.csv"
        
        # Convert metrics dict to dataframe
        metrics_df = pd.DataFrame([metrics])
        
        filepath = os.path.join(self.output_dir, filename)
        metrics_df.to_csv(filepath, index=False)
        
        return filepath
    
    def export_config_json(self, config: Dict[str, Any], 
                          params: Dict[str, Any] = None,
                          filename: str = None) -> str:
        """
        Export model configuration to JSON
        
        Args:
            config: Model configuration dictionary
            params: Additional parameters
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"model_config_{timestamp}.json"
        
        # Combine config and params
        full_config = {
            'model_config': config,
            'parameters': params or {},
            'export_timestamp': datetime.now().isoformat()
        }
        
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(full_config, f, indent=2)
        
        return filepath
    
    def export_full_report(self, 
                          forecast_df: pd.DataFrame,
                          metrics: Dict[str, Any],
                          config: Dict[str, Any],
                          params: Dict[str, Any]) -> Dict[str, str]:
        """
        Export complete report with all outputs
        
        Args:
            forecast_df: Forecast dataframe
            metrics: Metrics dictionary
            config: Model configuration
            params: Model parameters
            
        Returns:
            Dictionary with paths to all saved files
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        paths = {
            'forecast': self.export_forecast_csv(forecast_df, f"forecast_{timestamp}.csv"),
            'metrics': self.export_metrics_csv(metrics, f"metrics_{timestamp}.csv"),
            'config': self.export_config_json(config, params, f"config_{timestamp}.json")
        }
        
        return paths
    
    def load_config(self, filepath: str) -> Dict[str, Any]:
        """
        Load model configuration from JSON
        
        Args:
            filepath: Path to config file
            
        Returns:
            Configuration dictionary
        """
        with open(filepath, 'r') as f:
            config = json.load(f)
        
        return config
    
    def clear_cache(self):
        """Clear all files in output directory"""
        for filename in os.listdir(self.output_dir):
            filepath = os.path.join(self.output_dir, filename)
            if os.path.isfile(filepath):
                os.remove(filepath)