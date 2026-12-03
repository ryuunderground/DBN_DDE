import os
import numpy as np
import pandas as pd
from typing import Dict, Union, List
"""
Union[...] is a type hint declaring that a variable (or return value) may be one of several types.
It does not affect runtime behavior; it documents intent for readers and tools.
"""

# ---------------- DataLoader ----------------

class DataLoader:
    """
    Reads CSV files and returns them as a DataFrame or a dict of DataFrames.
    """

    # path: a CSV file or a directory containing CSV files
    # self.data: one of
    # 1. pd.DataFrame: a single CSV was read
    # 2. Dict[str, pd.DataFrame]: multiple CSVs were read
    # 3. None: an error occurred
    def __init__(self, path: str):
        self.path = path
        self.data: Union[pd.DataFrame, Dict[str, pd.DataFrame], None] = None
        self._load()

    # Read a single CSV file
    def _load_csv_file(self, file_path: str) -> Union[pd.DataFrame, None]:
        # Path does not have a .csv extension
        if not file_path.lower().endswith('.csv'):
            print(f"Error: '{file_path}' is not a CSV file.")
            return None
        # Read the CSV and return it as a DataFrame
        print(f"Reading file...: '{file_path}'")
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            print(f"Error while reading '{file_path}': {e}")
            return None

    # Read all CSV files in a directory
    def _load_directory(self, dir_path: str) -> Union[Dict[str, pd.DataFrame], None]:
        print(f"Searching for CSV files in directory... '{dir_path}'")
        try:
            # os.listdir(dir_path): list all files in dir_path
            # Keep files ending in .csv, sorted
            csv_files = sorted(
                [f for f in os.listdir(dir_path) if f.lower().endswith('.csv')]
            )
            # Directory does not exist
        except FileNotFoundError:
            print(f"Error: directory not found -> '{dir_path}'")
            return None
        # No CSV files found
        if not csv_files:
            print(f"Error: no CSV files found in '{dir_path}'.")
            return None
        # Store each CSV as a DataFrame
        data_frames = {}
        for csv_file in csv_files:
            file_path = os.path.join(dir_path, csv_file)
            df = self._load_csv_file(file_path)
            if df is not None:
                # key_name: file name without extension, e.g. abc.csv -> abc
                key_name = os.path.splitext(csv_file)[0]
                # Return format:
                # {
                #     "inter": pd.DataFrame(...),
                #     "long":  pd.DataFrame(...),
                #     "short": pd.DataFrame(...)
                # }
                data_frames[key_name] = df
        return data_frames if data_frames else None

    def _load(self):
        # Path does not exist
        if not os.path.exists(self.path):
            print(f"Error: path not found -> '{self.path}'")
            return
        # Path is a file
        if os.path.isfile(self.path):
            self.data = self._load_csv_file(self.path)
        # Path is a directory
        elif os.path.isdir(self.path):
            self.data = self._load_directory(self.path)
        # Error
        else:
            print(f"Error: '{self.path}' is not a valid file or directory.")


# ---------------- Dataset ----------------

class Dataset:
    """
    Gene x time (time-series) data container.
    - df: DataFrame (index = GeneName, columns = timepoints)
    - genes: list of gene names
    - timepoints: list of POD time columns
    - time_values: numeric array, e.g. POD1=1, POD3=3
    """
    # Input: a single DataFrame
    def __init__(self, df: pd.DataFrame):
        # Use the "GeneName" column as the index if present
        if "GeneName" in df.columns:
            df = df.set_index("GeneName")

        self.df: pd.DataFrame = df.astype(float)
        self.genes: List[str] = list(self.df.index)
        self.n_genes: int = len(self.genes)
        self.timepoints: List[str] = list(self.df.columns)
        self.n_timepoints: int = len(self.timepoints)
        self.time_values: np.ndarray = self._parse_timepoints(self.timepoints)
        self.expression_matrix: np.ndarray = self.df.values
    # Convert time columns to numbers, e.g. POD1 -> 1
    def _parse_timepoints(self, cols: List[str]) -> np.ndarray:
        times = []
        for c in cols:
            if c.lower() == "control":
                times.append(0)
            elif c.upper().startswith("POD"):
                t = int(c.upper().replace("POD", ""))
                times.append(t)
            else:
                raise ValueError(f"Cannot parse time column name: {c}")
        # Return the time values as an integer array
        return np.array(times, dtype=int)
    """ Get the expression values for a gene name
    ex)
    GeneName,Control,POD3,POD7
    TSPAN8,1.2,2.1,2.8
    ITGA8,0.5,1.0,1.4
    IFI44L,3.1,3.8,4.2

    expr = dataset.get_gene_expression("TSPAN8")
    print(expr)
    Output: [1.2 2.1 2.8]
    """

    # def get_gene_expression(self, gene: str) -> np.ndarray:
    #     return self.df.loc[gene].values

    # Create a new Dataset containing only the given genes
    """
    sub_ds = dataset.subset_genes(["TSPAN8", "IFI44L"])
    print(sub_ds)
    Output: Dataset(n_genes=2, n_timepoints=3)
    """
    # def subset_genes(self, gene_list: List[str]) -> "Dataset":
    #     new_df = self.df.loc[gene_list]
    #     return Dataset(new_df)
    # Return an independent copy of the Dataset
    def copy(self) -> "Dataset":
        return Dataset(self.df.copy())
    # Summary string
    def __repr__(self):
        return f"Dataset(n_genes={self.n_genes}, n_timepoints={self.n_timepoints})"