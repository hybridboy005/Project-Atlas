import pandas as pd

class EDAEngine:
    """Analyze the loaded dataset."""

    def __init__(self, dataset):
        self.dataset = dataset

    # add helper function
    def get_missing_mask(self, series):
        """
        Returns a boolean mask for missing values.

        Missing values include:
        - NaN / None
        - empty strings
        - whitespace-only strings
        """

        # Detect normal pandas missing values
        missing_mask = series.isna()

        # Also check blank strings for text-like columns
        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            blank_mask = (
                series.astype("string")
                .str.strip()
                .eq("")
                .fillna(False)
            )

            missing_mask = (
                missing_mask | blank_mask
            )

    # IMPORTANT: this must be outside the if statement
        return missing_mask
    
    def get_missing_values(self):

        if self.dataset is None or self.dataset.empty:
            return {}

        missing_counts = {}

        for column in self.dataset.columns:
            missing_mask = self.get_missing_mask(self.dataset[column])

            count = int(missing_mask.sum())

            if count > 0:
                missing_counts[column] = count

        sorted_missing_counts = sorted(missing_counts.items(),
                                        key=lambda item: item[1], reverse=True)

        missing_info = {}

        for column, count in sorted_missing_counts:
            percentage = (count / len(self.dataset)) * 100

            missing_info[column] = {
                "count" : int(count),
                "percentage" : round(float(percentage), 2)
            }

        return missing_info

    
    def get_duplicate_rows(self):

        if self.dataset is None or self.dataset.empty:
            return {"count" : 0, "percentage" : 0.0, "row_indices" : []}
        
        duplicated_info = self.dataset.duplicated(keep="first")  # this ignores the first occurance

        row_indices = self.dataset.index[duplicated_info].tolist()

        count = len(row_indices)

        total_rows = len(self.dataset)
        percentage = round((count / total_rows) * 100, 2)

        return {
            "count" : count,
            "percentage" : percentage,
            "row_indices" : row_indices
        }


    def get_data_types(self):

        TYPE_MAPPING = {
            "int64": "integer",
            "int32": "integer",
            "float64": "float",
            "float32": "float",
            "bool": "boolean",
            "datetime64[ns]": "datetime",
            "timedelta64[ns]": "timedelta",
            "object": "text",
            "category": "categorical" 
        }

        if self.dataset is None or self.dataset.empty:
            return {}

        data_types = {}

        for column in self.dataset.columns:
            dtype_str = str(self.dataset[column].dtype)
            semantic_type = TYPE_MAPPING.get(dtype_str, "Unknown / Mixed")

            data_types[column] = {
                "dtype": dtype_str,
                "semantic_type": semantic_type
            }

        return data_types

        
    def get_unique_values(self):

        if self.dataset is None or self.dataset.empty:
            return {}

        unique_vals = {}

        for column in self.dataset.columns:
            count = self.dataset[column].nunique()

            unique_vals[column] = {
                    "unique_count": int(count)
                }
        return unique_vals
    
    def get_numerical_summary(self):

        if self.dataset is None or self.dataset.empty:
            return {}

        numerical_summary = {}

        numeric_data = self.dataset.select_dtypes(include='number')
        if numeric_data.empty:
            return {}
        describe_stats = numeric_data.describe()

        for column in numeric_data.columns:
            count = describe_stats.loc["count", column]
            mean = describe_stats.loc["mean", column]
            minimum = describe_stats.loc["min", column]
            std = describe_stats.loc["std", column]
            q1 = describe_stats.loc["25%", column]
            median = describe_stats.loc["50%", column]
            q3 = describe_stats.loc["75%", column]
            maximum = describe_stats.loc["max", column]

            variance = numeric_data[column].var()
            skewness = numeric_data[column].skew()
            kurtosis = numeric_data[column].kurt()
            iqr = describe_stats.loc["75%", column] - describe_stats.loc["25%", column]
        
            numerical_summary[column] =  {
                "count": int(count),
                "mean": float(mean),
                "min": float(minimum),
                "std": float(std),
                "25%": float(q1),
                "median": float(median),
                "75%": float(q3),
                "max": float(maximum),
                "variance": float(variance),
                "skewness": float(skewness),
                "kurtosis": float(kurtosis),
                "iqr": float(iqr),
            }

        return numerical_summary
       
    def get_categorical_summary(self):

        if self.dataset is None or self.dataset.empty:
            return {}

        categorical_cols = self.dataset.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

        if not categorical_cols:
            return {}

        categorical_dict = {}

        for col in categorical_cols:

            column_data = self.dataset[col]

            missing_mask = self._get_missing_mask(column_data)

            # Treat detected blanks as missing for analysis, without modifying the original dataset
            cleaned_data = column_data.mask(missing_mask)

            mode = cleaned_data.model()

            value_counts = (cleaned_data.value_counts())

            categorical_dict[col] = {
                "count": int(cleaned_data.count()),
                "unique_count": int(cleaned_data.nunique()),
                "most_frequent": mode.iloc[0] if not mode.empty else None,
                "frequency": int(value_counts.iloc[0]) if not value_counts.empty else 0,
                "missing_count": int(missing_mask.sum())
            }

        return categorical_dict

    
    def get_correlation_matrix(self):
        # checks whether the dataset is empty or missing
        if self.dataset is None or self.dataset.empty:
            return {}
        
        # selecting only numerical columns because correlation cannot work on date/time etc
        numerical_df = self.dataset.select_dtypes(include=["number"])

        # no numerical features
        if numerical_df.empty:
            return {}

        corr_matrix = numerical_df.corr(method='pearson')
        return corr_matrix.to_dict()

    
    def get_dimensionality(self):
        # checking if the dataset is empty or missing
        if self.dataset is None or self.dataset.empty:
            return {}

        return {
            "rows" : self.dataset.shape[0],
            "columns" : self.dataset.shape[1]
        }
        
        
    
    def get_summary(self):
        # check if the dataset is empty
        if self.dataset is None or self.dataset.empty:
            return {}

        return {
                "dimensionality": self.get_dimensionality(),
                "missing_values": self.get_missing_values(),
                "duplicate_rows": self.get_duplicate_rows(),
                "data_types": self.get_data_types(),
                "unique_values": self.get_unique_values(),
                "numerical_summary": self.get_numerical_summary(),
                "categorical_summary": self.get_categorical_summary(),
                "correlation_matrix": self.get_correlation_matrix()
        }