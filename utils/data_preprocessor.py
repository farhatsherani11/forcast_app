"""
Data preprocessing utilities for converting various data formats to time series
"""

import pandas as pd
import numpy as np
from datetime import datetime


class DataPreprocessor:
    """Handles conversion of various data formats to time series"""
    
    @staticmethod
    def detect_data_type(df: pd.DataFrame) -> str:
        """
        Detect if data is already time series or needs aggregation
        
        Returns:
            'timeseries': Ready to use (2 columns: date + value)
            'transactional': Needs aggregation (multiple rows per date)
            'multi_column': Multiple numeric columns (need to select one)
        """
        # Check if only 2 columns
        if len(df.columns) == 2:
            return 'timeseries'
        
        # Check if there are many rows with same dates (transactional)
        date_cols = []
        for col in df.columns:
            try:
                pd.to_datetime(df[col].head(100))
                date_cols.append(col)
            except:
                continue
        
        if date_cols:
            date_col = date_cols[0]
            unique_dates = df[date_col].nunique()
            total_rows = len(df)
            
            if total_rows > unique_dates * 2:
                return 'transactional'
        
        # Multiple numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            return 'multi_column'
        
        return 'timeseries'
    
    @staticmethod
    def aggregate_transactional_data(df: pd.DataFrame, 
                                     date_col: str,
                                     method: str = 'count') -> pd.DataFrame:
        """
        Convert transactional/event data to time series
        
        Args:
            df: Input dataframe
            date_col: Name of date column
            method: 'count', 'sum', 'mean', 'unique_count'
            
        Returns:
            Aggregated time series dataframe
        """
        # Parse dates
        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col], dayfirst=True, errors='coerce')
        df_copy = df_copy.dropna(subset=[date_col])
        
        # Extract just date (remove time)
        df_copy['date_only'] = df_copy[date_col].dt.date
        
        if method == 'count':
            # Count records per day
            result = df_copy.groupby('date_only').size().reset_index(name='count')
            
        elif method == 'sum':
            # Sum numeric columns per day
            numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                result = df_copy.groupby('date_only')[numeric_cols[0]].sum().reset_index()
            else:
                result = df_copy.groupby('date_only').size().reset_index(name='count')
                
        elif method == 'mean':
            # Average numeric columns per day
            numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                result = df_copy.groupby('date_only')[numeric_cols[0]].mean().reset_index()
            else:
                result = df_copy.groupby('date_only').size().reset_index(name='count')
                
        elif method == 'unique_count':
            # Count unique values per day (e.g., unique customers)
            if len(df_copy.columns) > 2:
                non_date_col = [c for c in df_copy.columns if c not in [date_col, 'date_only']][0]
                result = df_copy.groupby('date_only')[non_date_col].nunique().reset_index()
            else:
                result = df_copy.groupby('date_only').size().reset_index(name='count')
        
        # Rename columns
        result.columns = ['date', 'value']
        result['date'] = pd.to_datetime(result['date'])
        
        # Sort by date
        result = result.sort_values('date').reset_index(drop=True)
        
        return result
    
    @staticmethod
    def suggest_aggregation(df: pd.DataFrame, date_col: str) -> dict:
        """
        Suggest best aggregation methods for transactional data
        
        Returns:
            Dictionary with aggregation suggestions
        """
        suggestions = {
            'detected_type': 'transactional',
            'options': []
        }
        
        # Check for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Option 1: Count records per day
        suggestions['options'].append({
            'method': 'count',
            'description': 'Count total records per day',
            'example': 'Daily transaction count, daily order count'
        })
        
        # Option 2: Sum if numeric column exists
        if numeric_cols:
            suggestions['options'].append({
                'method': 'sum',
                'column': numeric_cols[0],
                'description': f'Sum of {numeric_cols[0]} per day',
                'example': 'Daily revenue, daily sales total'
            })
            
            suggestions['options'].append({
                'method': 'mean',
                'column': numeric_cols[0],
                'description': f'Average {numeric_cols[0]} per day',
                'example': 'Average order value, average price'
            })
        
        # Option 3: Unique count
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if len(categorical_cols) > 0:
            suggestions['options'].append({
                'method': 'unique_count',
                'column': categorical_cols[0],
                'description': f'Unique count of {categorical_cols[0]} per day',
                'example': 'Daily active users, unique customers'
            })
        
        return suggestions
    
    @staticmethod
    def create_sample_timeseries(data_type: str = 'sales') -> pd.DataFrame:
        """
        Create sample time series data for testing
        
        Args:
            data_type: 'sales', 'stock', 'weather', 'web_traffic'
        """
        dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')
        
        if data_type == 'sales':
            # Sales with weekly seasonality and trend
            trend = np.linspace(100, 150, len(dates))
            seasonal = 20 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
            noise = np.random.normal(0, 5, len(dates))
            values = trend + seasonal + noise
            
        elif data_type == 'stock':
            # Stock prices with random walk
            returns = np.random.normal(0.001, 0.02, len(dates))
            values = 100 * np.exp(np.cumsum(returns))
            
        elif data_type == 'weather':
            # Temperature with yearly seasonality
            trend = 20
            seasonal = 10 * np.sin(2 * np.pi * np.arange(len(dates)) / 365)
            noise = np.random.normal(0, 2, len(dates))
            values = trend + seasonal + noise
            
        elif data_type == 'web_traffic':
            # Web traffic with weekly pattern
            base = 1000
            weekly = 300 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
            noise = np.random.normal(0, 50, len(dates))
            values = base + weekly + noise
            values = np.maximum(values, 0)
        
        return pd.DataFrame({
            'date': dates,
            'value': values
        })


def convert_flight_data_to_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Specialized function to convert flight booking data to time series
    
    Args:
        df: Raw flight data with Date_of_journey and other columns
        
    Returns:
        Time series dataframe with date and flight_count
    """
    # Ensure date column exists
    date_cols = ['Date_of_journey', 'date', 'Date', 'DATE']
    date_col = None
    
    for col in date_cols:
        if col in df.columns:
            date_col = col
            break
    
    if not date_col:
        raise ValueError("No date column found. Expected 'Date_of_journey' or 'date'")
    
    # Parse dates with flexible format
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col], dayfirst=True, errors='coerce')
    df_copy = df_copy.dropna(subset=[date_col])
    
    # Extract date only (ignore time)
    df_copy['date_only'] = df_copy[date_col].dt.date
    
    # Count flights per day
    result = df_copy.groupby('date_only').size().reset_index(name='flight_count')
    result.columns = ['date', 'value']
    result['date'] = pd.to_datetime(result['date'])
    
    # Sort by date
    result = result.sort_values('date').reset_index(drop=True)
    
    return result


if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    
    # Create sample data
    sample = preprocessor.create_sample_timeseries('sales')
    print("Sample time series:")
    print(sample.head())
    print(f"\nShape: {sample.shape}")
    print(f"Date range: {sample['date'].min()} to {sample['date'].max()}")