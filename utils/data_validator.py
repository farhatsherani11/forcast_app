"""
Data validation utilities for time series forecasting
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple, Optional


class TimeSeriesValidator:
    """Validates if data is suitable for time series forecasting"""
    
    @staticmethod
    def detect_date_column(df: pd.DataFrame) -> Optional[str]:
        """
        Automatically detect date column in dataframe
        
        Args:
            df: Input dataframe
            
        Returns:
            Name of date column or None
        """
        date_keywords = ['date', 'time', 'timestamp', 'datetime', 'ds', 'period']
        
        # Check column names
        for col in df.columns:
            if any(keyword in col.lower() for keyword in date_keywords):
                return col
        
        # Check data types
        for col in df.columns:
            try:
                pd.to_datetime(df[col])
                return col
            except:
                continue
        
        return None
    
    @staticmethod
    def detect_value_column(df: pd.DataFrame, date_col: str) -> Optional[str]:
        """
        Automatically detect value column (numeric column that's not date)
        
        Args:
            df: Input dataframe
            date_col: Name of date column to exclude
            
        Returns:
            Name of value column or None
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove date column if it's in numeric cols
        if date_col in numeric_cols:
            numeric_cols.remove(date_col)
        
        # Return first numeric column
        return numeric_cols[0] if numeric_cols else None
    
    @staticmethod
    def validate_time_series(df: pd.DataFrame, 
                            date_col: str, 
                            value_col: str) -> Tuple[bool, str, pd.DataFrame]:
        """
        Validate if data is suitable for time series forecasting
        
        Args:
            df: Input dataframe
            date_col: Name of date column
            value_col: Name of value column
            
        Returns:
            Tuple of (is_valid, message, cleaned_df)
        """
        try:
            # Check if columns exist
            if date_col not in df.columns:
                return False, f"Date column '{date_col}' not found in data", df
            
            if value_col not in df.columns:
                return False, f"Value column '{value_col}' not found in data", df
            
            # Create a copy
            df_clean = df[[date_col, value_col]].copy()
            
            # Convert date column to datetime
            try:
                # Try multiple strategies for parsing dates
                # Strategy 1: Try with infer_datetime_format (fastest for consistent formats)
                try:
                    df_clean[date_col] = pd.to_datetime(df_clean[date_col], infer_datetime_format=True)
                except:
                    # Strategy 2: Try with dayfirst=True for DD-MM-YYYY formats
                    try:
                        df_clean[date_col] = pd.to_datetime(df_clean[date_col], dayfirst=True)
                    except:
                        # Strategy 3: Try common date formats explicitly
                        date_formats = [
                            '%d-%m-%Y',  # 13-01-1990
                            '%d/%m/%Y',  # 13/01/1990
                            '%Y-%m-%d',  # 1990-01-13
                            '%Y/%m/%d',  # 1990/01/13
                            '%m-%d-%Y',  # 01-13-1990
                            '%m/%d/%Y',  # 01/13/1990
                            '%d-%b-%Y',  # 13-Jan-1990
                            '%d/%b/%Y',  # 13/Jan/1990
                            '%b %d, %Y', # Jan 13, 1990
                            '%Y-%m-%d %H:%M:%S',  # 1990-01-13 00:00:00
                        ]
                        
                        parsed = False
                        for fmt in date_formats:
                            try:
                                df_clean[date_col] = pd.to_datetime(df_clean[date_col], format=fmt)
                                parsed = True
                                break
                            except:
                                continue
                        
                        if not parsed:
                            # Strategy 4: Let pandas infer with mixed format
                            df_clean[date_col] = pd.to_datetime(df_clean[date_col], format='mixed', dayfirst=True)
                            
            except Exception as e:
                return False, f"Cannot convert date column to datetime. Please ensure dates are in a recognizable format (e.g., DD-MM-YYYY, YYYY-MM-DD, DD/MM/YYYY). Error: {str(e)}", df
            
            # Convert value column to numeric
            try:
                df_clean[value_col] = pd.to_numeric(df_clean[value_col], errors='coerce')
            except Exception as e:
                return False, f"Cannot convert value column to numeric: {str(e)}", df
            
            # Remove NaN values first
            df_clean = df_clean.dropna()
            
            # Check if data is continuous (not categorical)
            unique_values = df_clean[value_col].nunique()
            total_values = len(df_clean[value_col])
            
            # If less than 10 unique values and they're all integers, likely categorical
            if unique_values < 10:
                all_integers = all(df_clean[value_col] == df_clean[value_col].astype(int))
                if all_integers:
                    return False, f"❌ Data appears to be CATEGORICAL (only {unique_values} unique integer values: {sorted(df_clean[value_col].unique())}). Time series forecasting requires CONTINUOUS numerical data. Please upload a dataset with continuous measurements (e.g., sales amounts, temperature, stock prices).", df
            
            # Check minimum data points
            if len(df_clean) < 10:
                return False, f"Insufficient data points. Need at least 10 observations, found {len(df_clean)}", df
            
            # Sort by date
            df_clean = df_clean.sort_values(date_col).reset_index(drop=True)
            
            # Check for duplicate dates
            duplicates = df_clean[date_col].duplicated().sum()
            if duplicates > 0:
                # Aggregate duplicates by taking mean
                df_clean = df_clean.groupby(date_col, as_index=False)[value_col].mean()
            
            # Check time intervals
            df_clean['time_diff'] = df_clean[date_col].diff()
            
            # Detect frequency
            freq_detected = TimeSeriesValidator._detect_frequency(df_clean[date_col])
            
            # Check variance (low variance means not much to forecast)
            value_std = df_clean[value_col].std()
            value_mean = df_clean[value_col].mean()
            coefficient_of_variation = (value_std / value_mean) * 100 if value_mean != 0 else 0
            
            if coefficient_of_variation < 1:
                return False, f"⚠️ Data has very low variance (CV={coefficient_of_variation:.2f}%). The values are almost constant, making forecasting ineffective. Please upload data with more variation.", df
            
            # Prepare success message
            message = f"✅ Valid CONTINUOUS time series data detected!\n"
            message += f"  • Data points: {len(df_clean)}\n"
            message += f"  • Date range: {df_clean[date_col].min().date()} to {df_clean[date_col].max().date()}\n"
            message += f"  • Detected frequency: {freq_detected}\n"
            message += f"  • Value range: {df_clean[value_col].min():.2f} to {df_clean[value_col].max():.2f}\n"
            message += f"  • Unique values: {unique_values}\n"
            message += f"  • Coefficient of variation: {coefficient_of_variation:.2f}%\n"
            
            if duplicates > 0:
                message += f"  • Aggregated {duplicates} duplicate dates\n"
            
            df_clean = df_clean.drop('time_diff', axis=1)
            
            return True, message, df_clean
            
        except Exception as e:
            return False, f"Validation error: {str(e)}", df
    
    @staticmethod
    def _detect_frequency(dates: pd.Series) -> str:
        """
        Detect the frequency of time series data
        
        Args:
            dates: Series of datetime values
            
        Returns:
            Detected frequency as string
        """
        if len(dates) < 2:
            return "Unknown"
        
        diffs = dates.diff().dropna()
        median_diff = diffs.median()
        
        if median_diff <= pd.Timedelta(days=1):
            return "Daily or Sub-daily"
        elif median_diff <= pd.Timedelta(days=7):
            return "Weekly"
        elif median_diff <= pd.Timedelta(days=31):
            return "Monthly"
        elif median_diff <= pd.Timedelta(days=92):
            return "Quarterly"
        elif median_diff <= pd.Timedelta(days=366):
            return "Yearly"
        else:
            return "Multi-year"
    
    @staticmethod
    def get_data_info(df: pd.DataFrame) -> dict:
        """
        Get comprehensive information about the dataset
        
        Args:
            df: Input dataframe
            
        Returns:
            Dictionary with data information
        """
        info = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'date_columns': []
        }
        
        # Detect potential date columns
        for col in df.columns:
            try:
                pd.to_datetime(df[col])
                info['date_columns'].append(col)
            except:
                continue
        
        return info