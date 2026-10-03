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

    def get_salary_range(self, role_title: str) -> Dict[str, Optional[float]]:
        """
        Calculates minimum, maximum, and average midpoint salaries for a given role based on range estimates.
        """
        if self.df is None or 'Salary Estimate' not in self.df.columns:
            return {"min": None, "max": None, "midpoint": None}
            
        role_data = self.df[self.df['Job Title'].str.contains(role_title, case=False, na=False)]
        if role_data.empty:
            return {"min": None, "max": None, "midpoint": None}
            
        try:
            # Extract both lower and upper bounds: e.g. "$80K-$120K"
            extracted = role_data['Salary Estimate'].astype(str).str.findall(r'\$(\d+(?:\.\d+)?)K')
            lowers = []
            uppers = []
            for matches in extracted:
                if len(matches) >= 2:
                    lowers.append(float(matches[0]) * 1000)
                    uppers.append(float(matches[1]) * 1000)
                elif len(matches) == 1:
                    lowers.append(float(matches[0]) * 1000)
                    uppers.append(float(matches[0]) * 1000)
            
            if not lowers:
                return {"min": None, "max": None, "midpoint": None}
                
            avg_mid = sum((l + u) / 2.0 for l, u in zip(lowers, uppers)) / len(lowers)
            return {
                "min": min(lowers),
                "max": max(uppers),
                "midpoint": round(avg_mid, 2)
            }
        except Exception:
            return {"min": None, "max": None, "midpoint": None}

    def get_skill_gap_analysis(self, user_skills: List[str], target_role: str, top_n: int = 10) -> Dict[str, Any]:
        """
        Compares candidate skills against market demand for a target role.
        
        Args:
            user_skills (List[str]): List of skills possessed by the applicant
            target_role (str): Target job title
            top_n (int): Number of benchmark skills to evaluate against
            
        Returns:
            Dict[str, Any]: Matched skills, missing skills to acquire, and readiness score
        """
        required_skills = self.get_top_skills_for_role(target_role, top_n=top_n)
        if not required_skills:
            return {"readiness_score": 0.0, "matched_skills": [], "missing_skills": []}
            
        normalized_user = {s.lower().strip() for s in user_skills}
        matched = []
        missing = []
        
        for skill in required_skills:
            if skill.lower().strip() in normalized_user:
                matched.append(skill)
            else:
                missing.append(skill)
                
        readiness = round((len(matched) / len(required_skills)) * 100, 1)
        
        return {
            "readiness_score": readiness,
            "target_role": target_role,
            "matched_skills": matched,
            "missing_skills": missing
        }

    def get_top_hiring_locations(self, role_title: str, top_n: int = 5) -> Dict[str, int]:
        """
        Calculates the geographical distribution of hiring opportunities for a target role.
        """
        if self.df is None or 'Job Title' not in self.df.columns or 'Location' not in self.df.columns:
            return {}

        role_data = self.df[self.df['Job Title'].str.contains(role_title, case=False, na=False)]
        if role_data.empty:
            return {}

        top_locs = role_data['Location'].dropna().value_counts().head(top_n)
        return top_locs.to_dict()

    def get_career_trajectory_roadmap(self, current_skills: List[str], target_role: str) -> Dict[str, Any]:
        """
        Synthesizes skill gap insights and salary metrics into an actionable career development roadmap.
        """
        gap_analysis = self.get_skill_gap_analysis(current_skills, target_role)
        salary_info = self.get_salary_range(target_role)
        top_locations = self.get_top_hiring_locations(target_role)

        readiness = gap_analysis["readiness_score"]
        if readiness >= 80:
            recommended_phase = "JOB_APPLICATION_READY"
        elif readiness >= 50:
            recommended_phase = "ACTIVE_SKILL_BRIDGING"
        else:
            recommended_phase = "FOUNDATIONAL_TRAINING"

        return {
            "target_role": target_role,
            "readiness_score": readiness,
            "status": recommended_phase,
            "priority_skills_to_learn": gap_analysis["missing_skills"][:5],
            "estimated_salary": salary_info,
            "top_job_markets": top_locations
        }


