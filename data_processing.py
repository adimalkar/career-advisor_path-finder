import pandas as pd
from typing import Dict, List, Optional
import os

class CareerDataProcessor:
    """
    Utility class for processing and querying the Exploratory Data Analysis (EDA) dataset
    used by the Career Advisor Path Finder.
    Abstracts pandas operations away from the main Streamlit frontend (hack.py).
    """
    def __init__(self, data_path: str = "eda_data.csv"):
        self.data_path = data_path
        self.df = None
        self._load_data()

    def _load_data(self) -> None:
        """Loads the dataset securely with error handling."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Required dataset not found at {self.data_path}")
            
        try:
            # Assuming standard CSV format; adjust delimiter if necessary
            self.df = pd.read_csv(self.data_path)
            # Basic cleaning: drop complete duplicates
            self.df.drop_duplicates(inplace=True)
        except Exception as e:
            raise RuntimeError(f"Failed to load career dataset: {str(e)}")

    def get_top_skills_for_role(self, role_title: str, top_n: int = 5) -> List[str]:
        """
        Extracts the most frequently required skills for a given job title.
        
        Args:
            role_title (str): The target career role (e.g., 'Data Scientist')
            top_n (int): Number of top skills to return
            
        Returns:
            List[str]: List of top required skills
        """
        if self.df is None or 'Job Title' not in self.df.columns or 'Skills' not in self.df.columns:
            return []
            
        # Filter for the specific role (case-insensitive partial match)
        role_data = self.df[self.df['Job Title'].str.contains(role_title, case=False, na=False)]
        
        if role_data.empty:
            return []
            
        # Assuming skills are stored as comma-separated strings
        all_skills = role_data['Skills'].str.split(',').explode().str.strip()
        
        # Return the most frequent skills
        return all_skills.value_counts().head(top_n).index.tolist()

    def get_average_salary(self, role_title: str) -> Optional[float]:
        """Calculates the average salary for a given role based on the EDA dataset."""
        if self.df is None or 'Salary Estimate' not in self.df.columns:
            return None
            
        role_data = self.df[self.df['Job Title'].str.contains(role_title, case=False, na=False)]
        
        if role_data.empty:
            return None
            
        # Extract numerical values using regex and calculate mean (assuming '$X0K-$Y0K' format)
        # This is a simplified extraction; real implementation would depend on exact formatting
        try:
            salaries = role_data['Salary Estimate'].str.extract(r'\$(\d+)K').astype(float)
            return round(salaries.mean().item() * 1000, 2)
        except:
            return None
