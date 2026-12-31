from __future__ import annotations

import math
import os
import re
from typing import Any, ClassVar

import pandas as pd


class CareerDataProcessor:
    """
    Utility class for processing and querying the Exploratory Data Analysis (EDA) dataset
    used by the Career Advisor Path Finder.
    Abstracts pandas operations away from the main Streamlit frontend (hack.py).
    """

    _INVALID_PLACEHOLDERS: ClassVar[frozenset[str]] = frozenset(
        {"-1", "-1.0", "unknown", "-", "--", "n/a", "none", "null", ""}
    )
    _INVALID_SKILL_TOKENS: ClassVar[frozenset[str]] = frozenset({"n/a", "na", "none", "null"})
    _UNIT_TOKEN_PATTERN = (
        r"(?:/\s*(?:h(?:ou)?rs?|h|mo(?:nth)?|yr|year)\b"
        r"|(?:per|an?)\s+(?:h(?:ou)?rs?|mo(?:nth)?|yr|year)\b)"
    )
    _SALARY_RANGE_RE = re.compile(
        rf"(?<!-)\$\s*(\d[\d,]*(?:\.\d+)?)\s*(?:([kKmM])(?![A-Za-z]))?"
        rf"(?:\s*({_UNIT_TOKEN_PATTERN}))?"
        rf"(?:\s*(?:-|\bto\b|–|—)\s*\$?\s*(\d[\d,]*(?:\.\d+)?)"
        rf"\s*(?:([kKmM])(?![A-Za-z]))?(?:\s*({_UNIT_TOKEN_PATTERN}))?)?",
        re.IGNORECASE,
    )
    _NEGATIVE_DOLLAR_RE = re.compile(
        r"(?:^|:|\()\s*-\s*\$|\$-|(?:-|to|–|—)\s*-\s*\$",
        re.IGNORECASE,
    )
    _HOURLY_MARKER_RE = re.compile(
        r"(?<!not\s)(?:\b(?:per|an?)\s*h(?:ou)?rs?\b"
        r"|/\s*h(?:ou)?rs?\b|/\s*h\b|\bhourly\b)",
        re.IGNORECASE,
    )
    _ANNUAL_UNIT_MARKER_RE = re.compile(
        r"(?:/\s*(?:yr|year)\b|\b(?:per|an?)\s+(?:yr|year)\b|\bannual(?:ly)?\b)",
        re.IGNORECASE,
    )
    _MONTHLY_MARKER_RE = re.compile(
        r"(?<!not\s)(?:\bper\s*mo(?:nth)?\b|\ban?\s+mo(?:nth)?\b|/\s*mo(?:nth)?\b|\bmonthly\b)",
        re.IGNORECASE,
    )
    _REMOTE_LOCATION_RE = re.compile(
        r"^(?:remote(?:\s*[-–(/].*)?|work\s+from\s+home|wfh|telecommute|anywhere)$",
        re.IGNORECASE,
    )
    _ANNUAL_MULTIPLIER = 1000.0
    _MILLION_MULTIPLIER = 1_000_000.0
    _HOURS_PER_YEAR = 2000.0
    _MONTHS_PER_YEAR = 12.0

    _SKILL_PATTERNS: ClassVar[dict[str, re.Pattern[str]]] = {
        "Python": re.compile(r"\bpython\b", re.IGNORECASE),
        "R": re.compile(
            r"(?<![A-Za-z0-9_+.#&-])r(?:\s*(?:/|-)?\s*r?studio)?(?![A-Za-z0-9_+.#&-])",
            re.IGNORECASE,
        ),
        "SQL": re.compile(r"\bsql\b", re.IGNORECASE),
        "Machine Learning": re.compile(r"\bmachine\s+learning\b", re.IGNORECASE),
        "AWS": re.compile(r"\b(?:aws|amazon\s+web\s+services)\b", re.IGNORECASE),
        "Spark": re.compile(r"\b(?:apache\s+)?(?:py)?spark\b", re.IGNORECASE),
        "Excel": re.compile(r"\bexcel\b", re.IGNORECASE),
        "Tableau": re.compile(r"\btableau\b", re.IGNORECASE),
        "TensorFlow": re.compile(r"\btensorflow\b", re.IGNORECASE),
        "PyTorch": re.compile(r"\bpytorch\b", re.IGNORECASE),
        "Scikit-learn": re.compile(r"\b(?:scikit[-\s]?learn|sklearn)\b", re.IGNORECASE),
        "Pandas": re.compile(r"\bpandas\b", re.IGNORECASE),
        "NumPy": re.compile(r"\bnumpy\b", re.IGNORECASE),
        "Java": re.compile(r"\bjava\b(?!\s*script)", re.IGNORECASE),
        "JavaScript": re.compile(r"\bjavascript\b", re.IGNORECASE),
        "C++": re.compile(r"(?<![A-Za-z0-9_])c\+\+(?![A-Za-z0-9_])", re.IGNORECASE),
        "C#": re.compile(r"(?<![A-Za-z0-9_])c#(?![A-Za-z0-9_])", re.IGNORECASE),
        "C": re.compile(r"(?<![A-Za-z0-9_+.#&-])c(?![A-Za-z0-9_+.#&-])", re.IGNORECASE),
        "Docker": re.compile(r"\bdocker\b", re.IGNORECASE),
        "Kubernetes": re.compile(r"\b(?:kubernetes|k8s)\b", re.IGNORECASE),
        "React": re.compile(r"\breact(?:\.?js)?\b", re.IGNORECASE),
        "Node.js": re.compile(r"\bnode\.?js\b", re.IGNORECASE),
        "Git": re.compile(r"\bgit\b", re.IGNORECASE),
    }

    _BINARY_SKILL_COLUMNS: ClassVar[dict[str, str]] = {
        "python_yn": "Python",
        "R_yn": "R",
        "spark": "Spark",
        "aws": "AWS",
        "excel": "Excel",
    }

    _SKILL_ALIASES: ClassVar[dict[str, str]] = {
        "js": "javascript",
        "ml": "machine learning",
        "k8s": "kubernetes",
        "amazon web services": "aws",
        "pyspark": "spark",
        "apache spark": "spark",
        "sklearn": "scikit-learn",
        "scikit learn": "scikit-learn",
        "nodejs": "node.js",
        "reactjs": "react",
        "react.js": "react",
        "r studio": "r",
        "rstudio": "r",
        "r-studio": "r",
    }

    _CANONICAL_SKILL_NAMES: ClassVar[dict[str, str]] = {
        **{name.lower(): name for name in _SKILL_PATTERNS},
    }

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
            self.df = pd.read_csv(self.data_path).drop_duplicates()
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as e:
            raise RuntimeError(f"Failed to load career dataset: {e!s}") from e

    @staticmethod
    def _as_str_series(series: pd.Series) -> pd.Series:
        """Converts a Series to string without triggering float64 fillna warnings."""
        return series.where(series.notna(), "").astype(str)

    @classmethod
    def _filter_dataframe_by_role(
        cls, df: pd.DataFrame | None, role_title: str
    ) -> pd.DataFrame:
        """Filters rows by case-insensitive literal substring match on Job Title."""
        if (
            df is None
            or df.empty
            or "Job Title" not in df.columns
            or not isinstance(role_title, str)
        ):
            return pd.DataFrame()

        query = role_title.strip()
        if not query:
            return pd.DataFrame()

        titles = cls._as_str_series(df["Job Title"])
        return df[
            titles.str.contains(query, case=False, na=False, regex=False)
        ].reset_index(drop=True)

    def _filter_by_role(self, role_title: str) -> pd.DataFrame:
        """Filters rows by case-insensitive literal substring match on Job Title."""
        return self._filter_dataframe_by_role(self.df, role_title)

    @classmethod
    def _clean_categorical_series(cls, series: pd.Series) -> pd.Series:
        """Normalizes non-null categorical strings and filters placeholder values."""
        cleaned = series.dropna().astype(str).str.strip()
        return cleaned[~cleaned.str.lower().isin(cls._INVALID_PLACEHOLDERS)]

    @classmethod
    def _clean_categorical_counts(cls, series: pd.Series, top_n: int) -> dict[str, int]:
        """Counts non-empty, non-placeholder categorical values up to top_n."""
        if top_n <= 0:
            return {}
        counts = cls._clean_categorical_series(series).value_counts().head(top_n)
        return {str(k): int(v) for k, v in counts.items()}

    @staticmethod
    def _is_missing_scalar(value: Any) -> bool:
        """Returns True for missing scalars and non-scalar containers."""
        if value is None or isinstance(value, (list, tuple, set, dict)):
            return True
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            return True
        if isinstance(missing, bool):
            return missing
        try:
            return bool(missing)
        except ValueError:
            return True

    @staticmethod
    def _is_finite_positive(value: Any) -> bool:
        """Returns True when value is a finite real number strictly greater than zero."""
        if isinstance(value, bool):
            return False
        try:
            num = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(num) and num > 0

    @classmethod
    def _classify_unit_token(cls, unit_token: str | None) -> str | None:
        """Maps a captured unit phrase to 'hourly', 'monthly', 'annual', or None."""
        if not unit_token:
            return None
        if cls._HOURLY_MARKER_RE.search(unit_token):
            return "hourly"
        if cls._MONTHLY_MARKER_RE.search(unit_token):
            return "monthly"
        return "annual"

    @classmethod
    def _scale_salary_component(
        cls,
        value: float,
        suffix: str | None,
        is_hourly: bool,
        is_monthly: bool = False,
    ) -> float | None:
        """Converts a numeric salary token into annualized dollars."""
        if not math.isfinite(value) or value <= 0:
            return None
        if suffix and is_hourly:
            return None

        scaled: float | None = None
        if suffix:
            unit = suffix.lower()
            if unit == "k":
                scaled = value * cls._ANNUAL_MULTIPLIER
            elif unit == "m":
                scaled = value * cls._MILLION_MULTIPLIER
            if scaled is not None and is_monthly:
                scaled *= cls._MONTHS_PER_YEAR
        elif is_hourly:
            scaled = value * cls._HOURS_PER_YEAR
        elif is_monthly:
            scaled = value * cls._MONTHS_PER_YEAR
        elif value >= cls._ANNUAL_MULTIPLIER:
            scaled = value

        if scaled is None or not math.isfinite(scaled) or scaled <= 0:
            return None
        return scaled

    @classmethod
    def _parse_salary_bounds(cls, estimate: Any) -> tuple[float, float] | None:
        """Parses annual ($K, $M, full $), monthly ($/mo), or hourly ($/hr) salary strings into annual bounds."""
        if cls._is_missing_scalar(estimate):
            return None

        text = str(estimate).strip()
        if not text or text.lower() in cls._INVALID_PLACEHOLDERS or cls._NEGATIVE_DOLLAR_RE.search(text):
            return None

        match = cls._SALARY_RANGE_RE.search(text)
        if not match:
            return None

        raw_low, suf_low, unit_low_raw, raw_high, suf_high, unit_high_raw = match.groups()
        val_low = float(raw_low.replace(",", ""))
        if not math.isfinite(val_low) or val_low <= 0:
            return None

        unit_low = cls._classify_unit_token(unit_low_raw)
        unit_high = cls._classify_unit_token(unit_high_raw)
        fallback_unit: str | None = None
        if not cls._ANNUAL_UNIT_MARKER_RE.search(text):
            if cls._HOURLY_MARKER_RE.search(text):
                fallback_unit = "hourly"
            elif cls._MONTHLY_MARKER_RE.search(text):
                fallback_unit = "monthly"

        if raw_high is None:
            resolved_unit = unit_low or fallback_unit
            scaled = cls._scale_salary_component(
                val_low,
                suf_low,
                is_hourly=resolved_unit == "hourly",
                is_monthly=resolved_unit == "monthly",
            )
            return (scaled, scaled) if scaled is not None else None

        val_high = float(raw_high.replace(",", ""))
        if not math.isfinite(val_high) or val_high <= 0:
            return None

        resolved_low_unit = unit_low or unit_high or fallback_unit
        resolved_high_unit = unit_high or unit_low or fallback_unit
        same_unit = resolved_low_unit == resolved_high_unit

        if same_unit:
            if (
                suf_low is None
                and suf_high is not None
                and val_low < cls._ANNUAL_MULTIPLIER
                and val_low <= val_high
            ):
                suf_low = suf_high
            elif (
                suf_high is None
                and suf_low is not None
                and suf_low.lower() == "k"
                and val_high < cls._ANNUAL_MULTIPLIER
                and val_low <= val_high
            ):
                suf_high = suf_low

        scaled_low = cls._scale_salary_component(
            val_low,
            suf_low,
            is_hourly=resolved_low_unit == "hourly",
            is_monthly=resolved_low_unit == "monthly",
        )
        scaled_high = cls._scale_salary_component(
            val_high,
            suf_high,
            is_hourly=resolved_high_unit == "hourly",
            is_monthly=resolved_high_unit == "monthly",
        )
        if scaled_low is None or scaled_high is None:
            return None
        return (min(scaled_low, scaled_high), max(scaled_low, scaled_high))

    @classmethod
    def _normalize_skill_key(cls, skill: str) -> str:
        """Canonicalizes a skill string to its lowercase matching key."""
        key = " ".join(skill.strip().lower().split())
        return cls._SKILL_ALIASES.get(key, key)

    @classmethod
    def _extract_desc_and_binary_skill_masks(cls, role_data: pd.DataFrame) -> dict[str, pd.Series]:
        """Builds per-row boolean masks from binary indicator columns and Job Description."""
        skill_masks: dict[str, pd.Series] = {}
        for col, skill_name in cls._BINARY_SKILL_COLUMNS.items():
            if col in role_data.columns:
                skill_masks[skill_name] = (
                    pd.to_numeric(role_data[col], errors="coerce")
                    .eq(1)
                    .fillna(False)
                    .astype(bool)
                )

        if "Job Description" in role_data.columns:
            descriptions = cls._as_str_series(role_data["Job Description"])
            for skill_name, pattern in cls._SKILL_PATTERNS.items():
                desc_mask = descriptions.str.contains(pattern, na=False)
                if skill_name in skill_masks:
                    skill_masks[skill_name] = skill_masks[skill_name] | desc_mask
                else:
                    skill_masks[skill_name] = desc_mask

        return {name: mask for name, mask in skill_masks.items() if bool(mask.any())}

    @classmethod
    def _extract_skill_masks(cls, role_data: pd.DataFrame) -> dict[str, pd.Series]:
        """Builds per-row boolean masks for skills from Skills, binary flags, and Job Description."""
        if role_data.empty:
            return {}

        if "Skills" in role_data.columns:
            row_count = len(role_data)
            display_names: dict[str, str] = {}
            per_skill_flags: dict[str, list[bool]] = {}
            has_skill_in_row = [False] * row_count

            for pos, raw_skills in enumerate(role_data["Skills"]):
                if cls._is_missing_scalar(raw_skills):
                    continue
                seen_in_row: set[str] = set()
                for token in str(raw_skills).split(","):
                    cleaned = token.strip()
                    lowered = cleaned.lower()
                    if (
                        not cleaned
                        or lowered in cls._INVALID_PLACEHOLDERS
                        or lowered in cls._INVALID_SKILL_TOKENS
                    ):
                        continue
                    key = cls._normalize_skill_key(cleaned)
                    if not key or key in seen_in_row:
                        continue
                    seen_in_row.add(key)
                    has_skill_in_row[pos] = True
                    if key not in display_names:
                        display_names[key] = cls._CANONICAL_SKILL_NAMES.get(key, cleaned)
                    if key not in per_skill_flags:
                        per_skill_flags[key] = [False] * row_count
                    per_skill_flags[key][pos] = True

            masks: dict[str, pd.Series] = {
                display_names[key]: pd.Series(flags, index=role_data.index, dtype=bool)
                for key, flags in per_skill_flags.items()
            }

            if not all(has_skill_in_row):
                fallback_masks = cls._extract_desc_and_binary_skill_masks(role_data)
                missing_skills_mask = pd.Series(
                    [not flag for flag in has_skill_in_row],
                    index=role_data.index,
                    dtype=bool,
                )
                for skill_name, fb_mask in fallback_masks.items():
                    scoped_fb = fb_mask & missing_skills_mask
                    if not bool(scoped_fb.any()):
                        continue
                    if skill_name in masks:
                        masks[skill_name] = masks[skill_name] | scoped_fb
                    else:
                        masks[skill_name] = scoped_fb

            return masks

        return cls._extract_desc_and_binary_skill_masks(role_data)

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

        skill_masks = self._extract_skill_masks(role_data)
        skill_counts = {skill: int(mask.sum()) for skill, mask in skill_masks.items()}
        sorted_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)
        return [skill for skill, _ in sorted_skills[:top_n]]

    @classmethod
    def _is_hourly_series(cls, role_data: pd.DataFrame) -> pd.Series:
        """Determines per-row hourly compensation flag from hourly column or Salary Estimate text."""
        is_hourly = pd.Series(False, index=role_data.index, dtype=bool)
        if "hourly" in role_data.columns:
            is_hourly |= (
                pd.to_numeric(role_data["hourly"], errors="coerce")
                .eq(1)
                .fillna(False)
                .astype(bool)
            )
        if "Salary Estimate" in role_data.columns:
            est_str = cls._as_str_series(role_data["Salary Estimate"])
            has_hourly_text = est_str.str.contains(cls._HOURLY_MARKER_RE, na=False)
            has_annual_text = est_str.str.contains(cls._ANNUAL_UNIT_MARKER_RE, na=False)
            is_hourly |= has_hourly_text & ~has_annual_text
        return is_hourly

    @classmethod
    def _extract_salary_bounds_list(cls, role_data: pd.DataFrame) -> list[tuple[float, float]]:
        """Extracts annualized (low, high) salary bounds using Salary Estimate with numeric column fallbacks."""
        if role_data.empty:
            return []

        row_count = len(role_data)
        is_hourly = cls._is_hourly_series(role_data)
        estimates: Any = (
            role_data["Salary Estimate"].tolist()
            if "Salary Estimate" in role_data.columns
            else [None] * row_count
        )
        min_nums: Any = (
            pd.to_numeric(role_data["min_salary"], errors="coerce").tolist()
            if "min_salary" in role_data.columns and "max_salary" in role_data.columns
            else [None] * row_count
        )
        max_nums: Any = (
            pd.to_numeric(role_data["max_salary"], errors="coerce").tolist()
            if "min_salary" in role_data.columns and "max_salary" in role_data.columns
            else [None] * row_count
        )
        avg_nums: Any = (
            pd.to_numeric(role_data["avg_salary"], errors="coerce").tolist()
            if "avg_salary" in role_data.columns
            else [None] * row_count
        )

        bounds_list: list[tuple[float, float]] = []
        for estimate, hourly_flag, lo_val, hi_val, avg_val in zip(
            estimates, is_hourly.tolist(), min_nums, max_nums, avg_nums
        ):
            parsed = cls._parse_salary_bounds(estimate)
            if parsed is not None:
                bounds_list.append(parsed)
                continue

            mult = cls._HOURS_PER_YEAR if bool(hourly_flag) else cls._ANNUAL_MULTIPLIER
            if cls._is_finite_positive(lo_val) and cls._is_finite_positive(hi_val):
                scaled_lo = min(float(lo_val), float(hi_val)) * mult
                scaled_hi = max(float(lo_val), float(hi_val)) * mult
                if math.isfinite(scaled_lo) and math.isfinite(scaled_hi):
                    bounds_list.append((scaled_lo, scaled_hi))
                    continue
            if cls._is_finite_positive(avg_val):
                annual = float(avg_val) * mult
                if math.isfinite(annual):
                    bounds_list.append((annual, annual))

        return bounds_list

    def get_salary_range(self, role_title: str) -> dict[str, float | None]:
        """
        Calculates minimum, maximum, and average midpoint salaries for a given role based on range estimates.
        """
        role_data = self._filter_by_role(role_title)
        if role_data.empty:
            return {"min": None, "max": None, "midpoint": None}

        bounds_list = self._extract_salary_bounds_list(role_data)
        if not bounds_list:
            return {"min": None, "max": None, "midpoint": None}

        lowers = [low for low, _ in bounds_list]
        uppers = [high for _, high in bounds_list]
        avg_mid = sum((low + high) / 2.0 for low, high in bounds_list) / len(bounds_list)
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

        normalized_user = {
            self._normalize_skill_key(s)
            for s in user_skills
            if isinstance(s, str) and s.strip()
        }
        matched = []
        missing = []

        for skill in required_skills:
            if self._normalize_skill_key(skill) in normalized_user:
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

    @classmethod
    def _normalize_location(cls, value: Any) -> str | None:
        """Normalizes location strings, consolidating remote work variants and filtering placeholders."""
        if cls._is_missing_scalar(value):
            return None
        text = " ".join(str(value).strip().split())
        if not text or text.lower() in cls._INVALID_PLACEHOLDERS:
            return None
        if cls._REMOTE_LOCATION_RE.match(text):
            return "Remote"
        return re.sub(r"\s*,\s*", ", ", text)

    @classmethod
    def _clean_location_series(cls, series: pd.Series) -> pd.Series:
        """Applies location normalization and drops missing/placeholder rows."""
        normalized = series.apply(cls._normalize_location)
        return normalized.dropna()

    def get_top_hiring_locations(self, role_title: str, top_n: int = 5) -> dict[str, int]:
        """
        Calculates the geographical distribution of hiring opportunities for a target role.
        """
        if top_n <= 0:
            return {}
        role_data = self._filter_by_role(role_title)
        if role_data.empty or "Location" not in role_data.columns:
            return {}

        counts = self._clean_location_series(role_data["Location"]).value_counts().head(top_n)
        return {str(k): int(v) for k, v in counts.items()}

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
        """Extracts per-row annual dollar salaries from avg_salary, Salary Estimate, or min/max columns."""
        if role_data.empty:
            return pd.Series(dtype="float64", index=role_data.index)

        normalized = role_data.reset_index(drop=True)
        annual_salaries = pd.Series(float("nan"), index=normalized.index, dtype="float64")
        is_hourly = cls._is_hourly_series(normalized)
        multipliers = pd.Series(cls._ANNUAL_MULTIPLIER, index=normalized.index, dtype="float64")
        multipliers = multipliers.where(~is_hourly, cls._HOURS_PER_YEAR)

        if "avg_salary" in normalized.columns:
            numeric_salaries = pd.to_numeric(normalized["avg_salary"], errors="coerce")
            valid_avg = numeric_salaries.map(cls._is_finite_positive)
            annual_salaries = (numeric_salaries.where(valid_avg) * multipliers).where(
                lambda s: s.map(lambda v: cls._is_finite_positive(v))
            )

        if "Salary Estimate" in normalized.columns:
            missing_mask = annual_salaries.isna()
            if missing_mask.any():
                parsed_bounds = normalized.loc[missing_mask, "Salary Estimate"].apply(cls._parse_salary_bounds)
                annual_salaries.loc[missing_mask] = parsed_bounds.apply(
                    lambda bounds: (bounds[0] + bounds[1]) / 2.0 if bounds is not None else float("nan")
                )

        if "min_salary" in normalized.columns and "max_salary" in normalized.columns:
            missing_mask = annual_salaries.isna()
            if missing_mask.any():
                min_nums = pd.to_numeric(normalized.loc[missing_mask, "min_salary"], errors="coerce")
                max_nums = pd.to_numeric(normalized.loc[missing_mask, "max_salary"], errors="coerce")
                valid_minmax = min_nums.map(cls._is_finite_positive) & max_nums.map(cls._is_finite_positive)
                if valid_minmax.any():
                    valid_idx = min_nums[valid_minmax].index
                    computed = (
                        (min_nums.loc[valid_idx] + max_nums.loc[valid_idx]) / 2.0
                    ) * multipliers.loc[valid_idx]
                    annual_salaries.loc[valid_idx] = computed.where(computed.map(cls._is_finite_positive))

        return pd.Series(annual_salaries.to_numpy(), index=role_data.index, dtype="float64")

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
                "avg_salary" in role_data.columns
                or "Salary Estimate" in role_data.columns
                or ("min_salary" in role_data.columns and "max_salary" in role_data.columns)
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

    def get_location_salary_breakdown(self, role_title: str, top_n: int = 5) -> dict[str, dict[str, Any]]:
        """
        Computes job count and annualized salary metrics (avg_salary, min, max) across top hiring locations.
        """
        if top_n <= 0:
            return {}
        role_data = self._filter_by_role(role_title)
        if role_data.empty or "Location" not in role_data.columns:
            return {}

        cleaned_locs = self._clean_location_series(role_data["Location"])
        if cleaned_locs.empty:
            return {}

        annual_salaries = self._extract_annual_salaries(role_data)
        top_locations = cleaned_locs.value_counts().head(top_n)

        breakdown: dict[str, dict[str, Any]] = {}
        for loc, count in top_locations.items():
            loc_indices = cleaned_locs[cleaned_locs == loc].index
            loc_salaries = annual_salaries.loc[loc_indices].dropna()
            breakdown[str(loc)] = {
                "count": int(count),
                "avg_salary": round(float(loc_salaries.mean()), 2) if not loc_salaries.empty else None,
                "min": round(float(loc_salaries.min()), 2) if not loc_salaries.empty else None,
                "max": round(float(loc_salaries.max()), 2) if not loc_salaries.empty else None,
            }
        return breakdown

    @classmethod
    def _compute_skill_salary_impact(
        cls, role_data: pd.DataFrame, skills: list[str] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Computes skill salary impact metrics for a pre-filtered role DataFrame."""
        if role_data.empty:
            return {}

        annual_salaries = cls._extract_annual_salaries(role_data)
        skill_masks = cls._extract_skill_masks(role_data)
        if not skill_masks:
            return {}

        masks_by_key = {cls._normalize_skill_key(name): (name, mask) for name, mask in skill_masks.items()}
        if skills is None:
            selected = list(masks_by_key.values())
        else:
            selected = []
            seen_keys: set[str] = set()
            for req in skills:
                if not isinstance(req, str) or not req.strip():
                    continue
                key = cls._normalize_skill_key(req)
                if key in masks_by_key and key not in seen_keys:
                    seen_keys.add(key)
                    selected.append(masks_by_key[key])

        impact: dict[str, dict[str, Any]] = {}
        for skill_name, mask in selected:
            with_sal = annual_salaries[mask].dropna()
            without_sal = annual_salaries[~mask].dropna()
            with_avg = round(float(with_sal.mean()), 2) if not with_sal.empty else None
            without_avg = round(float(without_sal.mean()), 2) if not without_sal.empty else None
            premium_pct: float | None = None
            if with_avg is not None and without_avg is not None and without_avg > 0:
                premium_pct = round(((with_avg - without_avg) / without_avg) * 100.0, 2)

            impact[skill_name] = {
                "job_count": int(mask.sum()),
                "with_skill_avg": with_avg,
                "without_skill_avg": without_avg,
                "premium_pct": premium_pct,
            }
        return impact

    def get_skill_salary_impact(
        self, role_title: str, skills: list[str] | None = None
    ) -> dict[str, dict[str, Any]]:
        """
        Measures annualized compensation differences for postings requiring each skill vs those without it.
        """
        role_data = self._filter_by_role(role_title)
        return self._compute_skill_salary_impact(role_data, skills=skills)

    def get_company_profile_summary(self, role_title: str) -> dict[str, Any]:
        """
        Summarizes company ratings, company size distribution, and salary source breakdown for a role.
        """
        role_data = self._filter_by_role(role_title)
        if role_data.empty:
            return {
                "total_openings": 0,
                "avg_rating": None,
                "rated_openings": 0,
                "company_size_distribution": {},
                "employer_provided_salaries": 0,
                "glassdoor_estimated_salaries": 0,
            }

        avg_rating: float | None = None
        rated_openings = 0
        if "Rating" in role_data.columns:
            ratings = pd.to_numeric(role_data["Rating"], errors="coerce")
            valid_ratings = ratings[(ratings > 0) & (ratings <= 5.0)]
            rated_openings = len(valid_ratings)
            if rated_openings > 0:
                avg_rating = round(float(valid_ratings.mean()), 2)

        size_dist: dict[str, int] = {}
        if "Size" in role_data.columns:
            size_counts = self._clean_categorical_series(role_data["Size"]).value_counts()
            size_dist = {str(k): int(v) for k, v in size_counts.items()}

        employer_count = 0
        glassdoor_count = 0
        has_emp_col = "employer_provided" in role_data.columns
        emp_series = (
            pd.to_numeric(role_data["employer_provided"], errors="coerce")
            .eq(1)
            .fillna(False)
            .astype(bool)
            if has_emp_col
            else pd.Series(False, index=role_data.index, dtype=bool)
        )
        est_series = (
            self._as_str_series(role_data["Salary Estimate"])
            if "Salary Estimate" in role_data.columns
            else pd.Series("", index=role_data.index, dtype=str)
        )
        for is_emp_col, est_val in zip(emp_series.tolist(), est_series.tolist()):
            est_lower = est_val.lower()
            is_employer = bool(is_emp_col) or "employer" in est_lower
            if is_employer:
                employer_count += 1
            elif "glassdoor" in est_lower:
                glassdoor_count += 1

        return {
            "total_openings": len(role_data),
            "avg_rating": avg_rating,
            "rated_openings": rated_openings,
            "company_size_distribution": size_dist,
            "employer_provided_salaries": employer_count,
            "glassdoor_estimated_salaries": glassdoor_count,
        }


