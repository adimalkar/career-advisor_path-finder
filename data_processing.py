from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd


class CareerDataProcessor:
    """
    Utility class for processing and querying the Exploratory Data Analysis (EDA) dataset
    used by the Career Advisor Path Finder.
    Abstracts pandas operations away from the main Streamlit frontend (hack.py).
    """

    _INVALID_PLACEHOLDERS = frozenset({"-1", "-1.0", "Unknown", "-", ""})
    _ANNUAL_SALARY_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s*[kK]\b")
    _DOLLAR_AMOUNT_RE = re.compile(r"\$(\d+(?:\.\d+)?)")
    _ANNUAL_MULTIPLIER = 1000.0
    _HOURS_PER_YEAR = 2000.0

    def __init__(self, data_path: str = "eda_data.csv"):
        self.data_path = data_path
        self.df: pd.DataFrame | None = None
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
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as e:
            raise RuntimeError(f"Failed to load career dataset: {e!s}") from e

    def _filter_by_role(self, role_title: str) -> pd.DataFrame:
        """Filters rows by case-insensitive literal substring match on Job Title."""
        if (
            self.df is None
            or self.df.empty
            or "Job Title" not in self.df.columns
            or not isinstance(role_title, str)
        ):
            return pd.DataFrame()

        query = role_title.strip()
        if not query:
            return pd.DataFrame()

        titles = self.df["Job Title"].fillna("").astype(str)
        return self.df[titles.str.contains(query, case=False, na=False, regex=False)]

    @classmethod
    def _clean_categorical_series(cls, series: pd.Series) -> pd.Series:
        """Normalizes non-null categorical strings and filters placeholder values."""
        cleaned = series.dropna().astype(str).str.strip()
        return cleaned[~cleaned.isin(cls._INVALID_PLACEHOLDERS)]

    @classmethod
    def _clean_categorical_counts(cls, series: pd.Series, top_n: int) -> dict[str, int]:
        """Counts non-empty, non-placeholder categorical values up to top_n."""
        if top_n <= 0:
            return {}
        counts = cls._clean_categorical_series(series).value_counts().head(top_n)
        return {str(k): int(v) for k, v in counts.items()}

    @classmethod
    def _parse_salary_bounds(cls, estimate: Any) -> tuple[float, float] | None:
        """Parses annual ($K) or hourly ($/hr) salary range strings into annual dollar bounds."""
        if pd.isna(estimate):
            return None

        text = str(estimate).strip()
        if not text or text in cls._INVALID_PLACEHOLDERS:
            return None

        matches = cls._ANNUAL_SALARY_RE.findall(text)
        multiplier = cls._ANNUAL_MULTIPLIER
        if not matches and "per hour" in text.lower():
            matches = cls._DOLLAR_AMOUNT_RE.findall(text)
            multiplier = cls._HOURS_PER_YEAR

        if not matches:
            return None

        first = float(matches[0]) * multiplier
        if len(matches) >= 2:
            second = float(matches[1]) * multiplier
            return (min(first, second), max(first, second))
        return (first, first)

    def get_top_skills_for_role(self, role_title: str, top_n: int = 5) -> list[str]:
        """
        Extracts the most frequently required skills for a given job title.

        Args:
            role_title (str): The target career role (e.g., 'Data Scientist')
            top_n (int): Number of top skills to return

        Returns:
            list[str]: List of top required skills
        """
        if top_n <= 0:
            return []

        role_data = self._filter_by_role(role_title)
        if role_data.empty:
            return []

        if "Skills" in role_data.columns:
            all_skills = role_data["Skills"].dropna().astype(str).str.split(",").explode().str.strip()
            all_skills = all_skills[all_skills != ""]
            return all_skills.value_counts().head(top_n).index.tolist()

        # Support binary skill indicator columns in eda_data.csv
        skill_indicators = {
            "python_yn": "Python",
            "R_yn": "R",
            "spark": "Spark",
            "aws": "AWS",
            "excel": "Excel",
        }
        skill_counts: dict[str, int] = {}
        for col, skill_name in skill_indicators.items():
            if col in role_data.columns:
                count = int(pd.to_numeric(role_data[col], errors="coerce").eq(1).sum())
                if count > 0:
                    skill_counts[skill_name] = count

        sorted_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)
        return [skill for skill, _ in sorted_skills[:top_n]]

    def get_salary_range(self, role_title: str) -> dict[str, float | None]:
        """
        Calculates minimum, maximum, and average midpoint salaries for a given role based on range estimates.
        """
        role_data = self._filter_by_role(role_title)
        if role_data.empty or "Salary Estimate" not in role_data.columns:
            return {"min": None, "max": None, "midpoint": None}

        lowers: list[float] = []
        uppers: list[float] = []
        for estimate in role_data["Salary Estimate"]:
            bounds = self._parse_salary_bounds(estimate)
            if bounds is not None:
                low, high = bounds
                lowers.append(low)
                uppers.append(high)

        if not lowers:
            return {"min": None, "max": None, "midpoint": None}

        avg_mid = sum((low + high) / 2.0 for low, high in zip(lowers, uppers)) / len(lowers)
        return {
            "min": min(lowers),
            "max": max(uppers),
            "midpoint": round(avg_mid, 2),
        }

    def get_skill_gap_analysis(self, user_skills: list[str], target_role: str, top_n: int = 10) -> dict[str, Any]:
        """
        Compares candidate skills against market demand for a target role.

        Args:
            user_skills (list[str]): List of skills possessed by the applicant
            target_role (str): Target job title
            top_n (int): Number of benchmark skills to evaluate against

        Returns:
            dict[str, Any]: Matched skills, missing skills to acquire, and readiness score
        """
        required_skills = self.get_top_skills_for_role(target_role, top_n=top_n)
        if not required_skills:
            return {
                "readiness_score": 0.0,
                "target_role": target_role,
                "matched_skills": [],
                "missing_skills": [],
            }

        normalized_user = {s.lower().strip() for s in user_skills if isinstance(s, str) and s.strip()}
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
            "missing_skills": missing,
        }

    def get_top_hiring_locations(self, role_title: str, top_n: int = 5) -> dict[str, int]:
        """
        Calculates the geographical distribution of hiring opportunities for a target role.
        """
        role_data = self._filter_by_role(role_title)
        if role_data.empty or "Location" not in role_data.columns:
            return {}

        return self._clean_categorical_counts(role_data["Location"], top_n)

    def get_career_trajectory_roadmap(self, current_skills: list[str], target_role: str) -> dict[str, Any]:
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
            "top_job_markets": top_locations,
        }

    def get_industry_distribution(self, role_title: str, top_n: int = 5) -> dict[str, int]:
        """
        Analyzes the distribution of job opportunities across industry sectors for a given role.
        """
        role_data = self._filter_by_role(role_title)
        if role_data.empty or "Sector" not in role_data.columns:
            return {}

        return self._clean_categorical_counts(role_data["Sector"], top_n)

    @classmethod
    def _extract_annual_salaries(cls, role_data: pd.DataFrame) -> pd.Series:
        """Extracts per-row annual dollar salaries from avg_salary (handling hourly roles) or Salary Estimate."""
        annual_salaries = pd.Series(float("nan"), index=role_data.index, dtype="float64")

        if "avg_salary" in role_data.columns:
            numeric_salaries = pd.to_numeric(role_data["avg_salary"], errors="coerce")
            numeric_salaries = numeric_salaries.where(numeric_salaries > 0)

            is_hourly = pd.Series(False, index=role_data.index, dtype=bool)
            if "hourly" in role_data.columns:
                is_hourly |= pd.to_numeric(role_data["hourly"], errors="coerce").eq(1)
            if "Salary Estimate" in role_data.columns:
                is_hourly |= (
                    role_data["Salary Estimate"]
                    .fillna("")
                    .astype(str)
                    .str.contains("per hour", case=False, regex=False)
                )

            multipliers = pd.Series(cls._ANNUAL_MULTIPLIER, index=role_data.index, dtype="float64")
            multipliers = multipliers.where(~is_hourly, cls._HOURS_PER_YEAR)
            annual_salaries = numeric_salaries * multipliers

        if "Salary Estimate" in role_data.columns:
            missing_mask = annual_salaries.isna()
            if missing_mask.any():
                parsed_bounds = role_data.loc[missing_mask, "Salary Estimate"].apply(cls._parse_salary_bounds)
                annual_salaries.loc[missing_mask] = parsed_bounds.apply(
                    lambda bounds: (bounds[0] + bounds[1]) / 2.0 if bounds is not None else float("nan")
                )

        return annual_salaries

    def get_seniority_breakdown(self, role_title: str) -> dict[str, Any]:
        """
        Computes the breakdown of job postings across seniority levels (e.g. senior, junior, mid-level)
        along with average annualized compensation per seniority tier.
        """
        role_data = self._filter_by_role(role_title)
        if role_data.empty:
            return {
                "total_openings": 0,
                "seniority_distribution": {},
                "avg_salary_by_seniority": {},
            }

        dist: dict[str, int] = {}
        salary_by_sen: dict[str, float] = {}

        if "seniority" in role_data.columns:
            valid_seniority = self._clean_categorical_series(role_data["seniority"])
            sen_counts = valid_seniority.value_counts()
            dist = {str(k): int(v) for k, v in sen_counts.items()}

            if not valid_seniority.empty and (
                "avg_salary" in role_data.columns or "Salary Estimate" in role_data.columns
            ):
                annual_salaries = self._extract_annual_salaries(role_data)
                grouped = annual_salaries.loc[valid_seniority.index].groupby(valid_seniority).mean()
                salary_by_sen = {
                    str(k): round(float(v), 2)
                    for k, v in grouped.items()
                    if pd.notna(v)
                }

        return {
            "total_openings": len(role_data),
            "seniority_distribution": dist,
            "avg_salary_by_seniority": salary_by_sen,
        }


