import importlib.util
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pandas as pd

from data_processing import CareerDataProcessor


class TestCareerDataProcessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # eda_data.csv is present in repository root
        cls.processor = CareerDataProcessor(data_path="eda_data.csv")

    @staticmethod
    def _processor_from_rows(rows: list[dict], columns: list[str] | None = None) -> CareerDataProcessor:
        df = pd.DataFrame(rows, columns=columns)
        with TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            df.to_csv(csv_path, index=False)
            return CareerDataProcessor(data_path=str(csv_path))

    def test_load_data(self):
        self.assertIsNotNone(self.processor.df)
        self.assertGreater(len(self.processor.df), 100)

    def test_get_top_skills(self):
        skills = self.processor.get_top_skills_for_role("Data Scientist", top_n=5)
        self.assertIsInstance(skills, list)
        self.assertGreater(len(skills), 0)

    def test_get_salary_range(self):
        salary = self.processor.get_salary_range("Data Scientist")
        self.assertIn("min", salary)
        self.assertIn("max", salary)
        self.assertIn("midpoint", salary)
        if salary["min"] is not None:
            self.assertGreater(salary["max"], salary["min"])

    def test_get_industry_distribution(self):
        industries = self.processor.get_industry_distribution("Data Scientist", top_n=5)
        self.assertIsInstance(industries, dict)
        self.assertGreater(len(industries), 0)
        self.assertNotIn("-1", industries)

    def test_get_seniority_breakdown(self):
        breakdown = self.processor.get_seniority_breakdown("Data Scientist")
        self.assertIn("seniority_distribution", breakdown)
        self.assertIn("avg_salary_by_seniority", breakdown)
        self.assertGreater(breakdown["total_openings"], 0)

    def test_literal_role_matching_with_regex_metacharacters(self):
        proc = self._processor_from_rows([
            {"Job Title": "C++ Systems Engineer", "Salary Estimate": "$100K-$140K", "Location": "Austin, TX", "Sector": "Tech", "Skills": "C++, Linux"},
            {"Job Title": "Developer [Remote]", "Salary Estimate": "$90K-$110K", "Location": "Remote", "Sector": "Tech", "Skills": "Python"},
        ])
        self.assertEqual(proc.get_top_skills_for_role("C++"), ["C++", "Linux"])
        self.assertEqual(proc.get_salary_range("C++"), {"min": 100000.0, "max": 140000.0, "midpoint": 120000.0})
        self.assertEqual(proc.get_top_hiring_locations("Developer [Remote]"), {"Remote": 1})
        self.assertEqual(proc.get_industry_distribution("Developer [Remote]"), {"Tech": 1})

        # Verify parenthesized titles in eda_data.csv match literally
        parenthesized = self.processor.get_salary_range("Data Scientist (Actuary, FSA or ASA)")
        self.assertIsNotNone(parenthesized["min"])

    def test_empty_and_whitespace_role_queries_return_empty_results(self):
        for query in ("", "   "):
            self.assertEqual(self.processor.get_top_skills_for_role(query), [])
            self.assertEqual(self.processor.get_salary_range(query), {"min": None, "max": None, "midpoint": None})
            self.assertEqual(self.processor.get_top_hiring_locations(query), {})
            self.assertEqual(self.processor.get_industry_distribution(query), {})
            self.assertEqual(
                self.processor.get_seniority_breakdown(query),
                {"total_openings": 0, "seniority_distribution": {}, "avg_salary_by_seniority": {}},
            )

        gap = self.processor.get_skill_gap_analysis(["Python"], "NonexistentRoleXYZ")
        self.assertEqual(
            gap,
            {"readiness_score": 0.0, "target_role": "NonexistentRoleXYZ", "matched_skills": [], "missing_skills": []},
        )

    def test_hourly_and_edge_case_salary_parsing(self):
        # Real hourly role in eda_data.csv ($17-$24 Per Hour -> $34k-$48k annualized)
        lab_salary = self.processor.get_salary_range("Medical Lab Scientist")
        self.assertIsNotNone(lab_salary["min"])
        self.assertGreater(lab_salary["max"], lab_salary["min"])

        proc = self._processor_from_rows([
            {"Job Title": "Lab Tech", "Salary Estimate": "$17-$24 Per Hour(Glassdoor est.)"},
            {"Job Title": "Solo Analyst", "Salary Estimate": "$85k"},
            {"Job Title": "Bad Estimate", "Salary Estimate": "-1"},
            {"Job Title": "Missing Estimate", "Salary Estimate": None},
        ])
        self.assertEqual(proc.get_salary_range("Lab Tech"), {"min": 34000.0, "max": 48000.0, "midpoint": 41000.0})
        self.assertEqual(proc.get_salary_range("Solo Analyst"), {"min": 85000.0, "max": 85000.0, "midpoint": 85000.0})
        self.assertEqual(proc.get_salary_range("Bad Estimate"), {"min": None, "max": None, "midpoint": None})
        self.assertEqual(proc.get_salary_range("Missing Estimate"), {"min": None, "max": None, "midpoint": None})

    def test_skills_parsing_ignores_blank_tokens_and_non_positive_top_n(self):
        proc = self._processor_from_rows([
            {"Job Title": "Data Engineer", "Skills": "Python, , AWS, ,", "Location": "-1", "Sector": "Unknown"},
            {"Job Title": "Data Engineer", "Skills": "Python, SQL, ", "Location": "Seattle, WA", "Sector": "IT"},
        ])
        self.assertEqual(proc.get_top_skills_for_role("Data Engineer", top_n=5), ["Python", "AWS", "SQL"])
        self.assertEqual(proc.get_top_skills_for_role("Data Engineer", top_n=0), [])
        self.assertEqual(proc.get_top_skills_for_role("Data Engineer", top_n=-1), [])
        self.assertEqual(proc.get_top_hiring_locations("Data Engineer", top_n=5), {"Seattle, WA": 1})
        self.assertEqual(proc.get_industry_distribution("Data Engineer", top_n=5), {"IT": 1})

    def test_empty_dataframe_and_nan_job_titles_handled_safely(self):
        empty_proc = self._processor_from_rows([], columns=["Job Title", "Salary Estimate", "Location", "Sector"])
        self.assertEqual(empty_proc.get_top_skills_for_role("Engineer"), [])
        self.assertEqual(empty_proc.get_salary_range("Engineer"), {"min": None, "max": None, "midpoint": None})
        self.assertEqual(empty_proc.get_top_hiring_locations("Engineer"), {})

        nan_proc = self._processor_from_rows([{"Job Title": None, "Salary Estimate": "$100K-$120K"}])
        self.assertEqual(nan_proc.get_salary_range("nan"), {"min": None, "max": None, "midpoint": None})

    def test_skill_gap_and_career_roadmap_phases(self):
        proc = self._processor_from_rows([
            {"Job Title": "ML Engineer", "Skills": "Python, PyTorch, Docker, AWS", "Salary Estimate": "$120K-$160K", "Location": "NYC"}
        ])
        ready = proc.get_career_trajectory_roadmap(["python", "pytorch", "docker", "aws"], "ML Engineer")
        self.assertEqual(ready["status"], "JOB_APPLICATION_READY")
        self.assertEqual(ready["readiness_score"], 100.0)

        bridging = proc.get_career_trajectory_roadmap(["Python", "PyTorch", "  "], "ML Engineer")
        self.assertEqual(bridging["status"], "ACTIVE_SKILL_BRIDGING")
        self.assertEqual(bridging["readiness_score"], 50.0)
        self.assertEqual(bridging["priority_skills_to_learn"], ["Docker", "AWS"])

        foundational = proc.get_career_trajectory_roadmap([], "ML Engineer")
        self.assertEqual(foundational["status"], "FOUNDATIONAL_TRAINING")
        self.assertEqual(foundational["readiness_score"], 0.0)

    def test_seniority_breakdown_annualizes_hourly_roles_on_dataset(self):
        lab_salary = self.processor.get_salary_range("Medical Lab Scientist")
        lab_breakdown = self.processor.get_seniority_breakdown("Medical Lab Scientist")
        self.assertEqual(lab_breakdown["seniority_distribution"], {"na": 4})
        self.assertEqual(lab_breakdown["avg_salary_by_seniority"], {"na": lab_salary["midpoint"]})

        analyst_salary = self.processor.get_salary_range("Data Analyst")
        analyst_breakdown = self.processor.get_seniority_breakdown("Data Analyst")
        weighted_avg = sum(
            analyst_breakdown["avg_salary_by_seniority"][tier] * count
            for tier, count in analyst_breakdown["seniority_distribution"].items()
        ) / analyst_breakdown["total_openings"]
        self.assertAlmostEqual(weighted_avg, analyst_salary["midpoint"], places=1)

    def test_seniority_breakdown_handles_hourly_fallbacks_and_placeholders(self):
        proc = self._processor_from_rows([
            {"Job Title": "Lab Analyst", "seniority": " senior ", "avg_salary": 25.0, "hourly": 1, "Salary Estimate": "$20-$30 Per Hour"},
            {"Job Title": "Lab Analyst", "seniority": "senior", "avg_salary": -1, "hourly": 0, "Salary Estimate": "$100K-$120K"},
            {"Job Title": "Lab Analyst", "seniority": "jr", "avg_salary": None, "hourly": 0, "Salary Estimate": "$60K-$80K"},
            {"Job Title": "Lab Analyst", "seniority": "Unknown", "avg_salary": 90.0, "hourly": 0, "Salary Estimate": "$80K-$100K"},
            {"Job Title": "Lab Analyst", "seniority": "-", "avg_salary": 90.0, "hourly": 0, "Salary Estimate": "$80K-$100K"},
            {"Job Title": "Lab Analyst", "seniority": None, "avg_salary": 90.0, "hourly": 0, "Salary Estimate": "$80K-$100K"},
        ])
        breakdown = proc.get_seniority_breakdown("Lab Analyst")
        self.assertEqual(breakdown["total_openings"], 6)
        self.assertEqual(breakdown["seniority_distribution"], {"senior": 2, "jr": 1})
        self.assertEqual(
            breakdown["avg_salary_by_seniority"],
            {"senior": 80000.0, "jr": 70000.0},
        )

        # Infer hourly from Salary Estimate when hourly column is absent, and fall back when avg_salary column is absent
        inferred_hourly_proc = self._processor_from_rows([
            {"Job Title": "Clinic Tech", "seniority": "jr", "avg_salary": 20.0, "Salary Estimate": "$15-$25 Per Hour"},
        ])
        self.assertEqual(
            inferred_hourly_proc.get_seniority_breakdown("Clinic Tech")["avg_salary_by_seniority"],
            {"jr": 40000.0},
        )

        no_avg_col_proc = self._processor_from_rows([
            {"Job Title": "Clinic Tech", "seniority": "senior", "Salary Estimate": "$90K-$110K"},
            {"Job Title": "Clinic Tech", "seniority": "jr", "Salary Estimate": "-1"},
        ])
        self.assertEqual(
            no_avg_col_proc.get_seniority_breakdown("Clinic Tech"),
            {
                "total_openings": 2,
                "seniority_distribution": {"senior": 1, "jr": 1},
                "avg_salary_by_seniority": {"senior": 100000.0},
            },
        )

        no_salary_cols_proc = self._processor_from_rows([
            {"Job Title": "Clinic Tech", "seniority": "senior"},
        ])
        self.assertEqual(
            no_salary_cols_proc.get_seniority_breakdown("Clinic Tech"),
            {
                "total_openings": 1,
                "seniority_distribution": {"senior": 1},
                "avg_salary_by_seniority": {},
            },
        )

    def test_extended_salary_formats_and_numeric_column_fallbacks(self):
        proc = self._processor_from_rows([
            {"Job Title": "Missing Second Dollar", "Salary Estimate": "$100K-140K"},
            {"Job Title": "Shared K Suffix", "Salary Estimate": "$100-140K"},
            {"Job Title": "Comma Annual", "Salary Estimate": "$100,000 - $140,000"},
            {"Job Title": "Plain Annual", "Salary Estimate": "$95000-$115000"},
            {"Job Title": "Single Comma", "Salary Estimate": "$120,000"},
            {"Job Title": "Million Range", "Salary Estimate": "$1.2M - $1.5M"},
            {"Job Title": "Slash Hr", "Salary Estimate": "$25-$35/hr"},
            {"Job Title": "Hourly Keyword", "Salary Estimate": "$30 hourly"},
            {"Job Title": "Negative Dollar", "Salary Estimate": "$-50K"},
            {"Job Title": "Prefix Negative", "Salary Estimate": "- $50K"},
            {"Job Title": "Zero Salary", "Salary Estimate": "$0K"},
            {"Job Title": "Ambiguous Small", "Salary Estimate": "$500"},
        ])
        self.assertEqual(proc.get_salary_range("Missing Second Dollar"), {"min": 100000.0, "max": 140000.0, "midpoint": 120000.0})
        self.assertEqual(proc.get_salary_range("Shared K Suffix"), {"min": 100000.0, "max": 140000.0, "midpoint": 120000.0})
        self.assertEqual(proc.get_salary_range("Comma Annual"), {"min": 100000.0, "max": 140000.0, "midpoint": 120000.0})
        self.assertEqual(proc.get_salary_range("Plain Annual"), {"min": 95000.0, "max": 115000.0, "midpoint": 105000.0})
        self.assertEqual(proc.get_salary_range("Single Comma"), {"min": 120000.0, "max": 120000.0, "midpoint": 120000.0})
        self.assertEqual(proc.get_salary_range("Million Range"), {"min": 1200000.0, "max": 1500000.0, "midpoint": 1350000.0})
        self.assertEqual(proc.get_salary_range("Slash Hr"), {"min": 50000.0, "max": 70000.0, "midpoint": 60000.0})
        self.assertEqual(proc.get_salary_range("Hourly Keyword"), {"min": 60000.0, "max": 60000.0, "midpoint": 60000.0})
        for invalid in ("Negative Dollar", "Prefix Negative", "Zero Salary", "Ambiguous Small"):
            self.assertEqual(proc.get_salary_range(invalid), {"min": None, "max": None, "midpoint": None})

        # Numeric fallback when Salary Estimate is absent or placeholder
        fallback_proc = self._processor_from_rows([
            {"Job Title": "Fallback Annual", "Salary Estimate": "-1", "min_salary": 90, "max_salary": 110, "hourly": 0},
            {"Job Title": "Fallback Hourly", "Salary Estimate": None, "min_salary": 20, "max_salary": 30, "hourly": 1},
            {"Job Title": "Fallback Avg Only", "Salary Estimate": "Unknown", "avg_salary": 105.0, "hourly": 0},
        ])
        self.assertEqual(fallback_proc.get_salary_range("Fallback Annual"), {"min": 90000.0, "max": 110000.0, "midpoint": 100000.0})
        self.assertEqual(fallback_proc.get_salary_range("Fallback Hourly"), {"min": 40000.0, "max": 60000.0, "midpoint": 50000.0})
        self.assertEqual(fallback_proc.get_salary_range("Fallback Avg Only"), {"min": 105000.0, "max": 105000.0, "midpoint": 105000.0})

    def test_boundary_safe_skill_extraction_and_canonical_gap_matching(self):
        # Ensure JavaScript does not trigger Java, React/Docker/R&D do not trigger R,
        # and C++/C#/C-Level do not trigger C
        desc_proc = self._processor_from_rows([
            {
                "Job Title": "Frontend Engineer",
                "Job Description": "Build React apps in JavaScript and Node.js with Docker for C-Level R&D teams.",
            },
            {
                "Job Title": "Frontend Engineer",
                "Job Description": "JavaScript, React, Kubernetes (k8s) and C++ backend integration.",
            },
            {
                "Job Title": "Systems Analyst",
                "Job Description": "Statistical modeling in R/RStudio, SQL, and C/C++ for Python pipelines.",
            },
        ])
        fe_skills = desc_proc.get_top_skills_for_role("Frontend Engineer", top_n=10)
        self.assertIn("JavaScript", fe_skills)
        self.assertIn("React", fe_skills)
        self.assertNotIn("Java", fe_skills)
        self.assertNotIn("R", fe_skills)
        self.assertNotIn("C", fe_skills)

        sys_skills = desc_proc.get_top_skills_for_role("Systems Analyst", top_n=10)
        self.assertEqual(set(sys_skills), {"R", "SQL", "C", "C++", "Python"})

        # Gap analysis: aliases match cleanly while substring false positives (Java vs JavaScript) do not
        gap = desc_proc.get_skill_gap_analysis(["Java", "reactjs", "k8s"], "Frontend Engineer", top_n=10)
        self.assertIn("React", gap["matched_skills"])
        self.assertIn("Kubernetes", gap["matched_skills"])
        self.assertNotIn("JavaScript", gap["matched_skills"])
        self.assertIn("JavaScript", gap["missing_skills"])

        # Skills column: deduplicates per row, collapses case variants, filters placeholders
        col_proc = self._processor_from_rows([
            {"Job Title": "Data Engineer", "Skills": "python, Python, Unknown, -1, N/A, SQL"},
            {"Job Title": "Data Engineer", "Skills": "Python, AWS"},
        ])
        self.assertEqual(col_proc.get_top_skills_for_role("Data Engineer", top_n=5), ["Python", "SQL", "AWS"])

        # On real eda_data.csv, Job Description extraction surfaces R and SQL for Data Scientist
        ds_skills = self.processor.get_top_skills_for_role("Data Scientist", top_n=5)
        self.assertIn("Python", ds_skills)
        self.assertIn("SQL", ds_skills)
        self.assertIn("R", ds_skills)

    def test_location_normalization_and_salary_breakdown(self):
        proc = self._processor_from_rows([
            {"Job Title": "Platform Engineer", "Location": "Remote - US", "Salary Estimate": "$120K-$140K"},
            {"Job Title": "Platform Engineer", "Location": "Work from Home", "Salary Estimate": "$140K-$160K"},
            {"Job Title": "Platform Engineer", "Location": "Austin,  TX", "Salary Estimate": "$100K-$120K"},
            {"Job Title": "Platform Engineer", "Location": "Unknown", "Salary Estimate": "$90K-$100K"},
            {"Job Title": "Platform Engineer", "Location": "-1", "Salary Estimate": "$90K-$100K"},
        ])
        self.assertEqual(proc.get_top_hiring_locations("Platform Engineer", top_n=5), {"Remote": 2, "Austin, TX": 1})
        self.assertEqual(proc.get_top_hiring_locations("Platform Engineer", top_n=0), {})

        loc_sal = proc.get_location_salary_breakdown("Platform Engineer", top_n=5)
        self.assertEqual(
            loc_sal,
            {
                "Remote": {"count": 2, "avg_salary": 140000.0, "min": 130000.0, "max": 150000.0},
                "Austin, TX": {"count": 1, "avg_salary": 110000.0, "min": 110000.0, "max": 110000.0},
            },
        )
        self.assertEqual(proc.get_location_salary_breakdown("Platform Engineer", top_n=0), {})
        self.assertEqual(proc.get_location_salary_breakdown("NonexistentRole"), {})

    def test_skill_salary_impact_and_company_profile_summary(self):
        proc = self._processor_from_rows([
            {
                "Job Title": "ML Engineer",
                "Job Description": "Python, Machine Learning, AWS",
                "Salary Estimate": "$140K-$160K(Employer est.)",
                "Rating": 4.5,
                "Size": "501 to 1000 employees",
                "employer_provided": 1,
            },
            {
                "Job Title": "ML Engineer",
                "Job Description": "Python, SQL",
                "Salary Estimate": "$90K-$110K (Glassdoor est.)",
                "Rating": 3.5,
                "Size": "501 to 1000 employees",
                "employer_provided": 0,
            },
            {
                "Job Title": "ML Engineer",
                "Job Description": "JavaScript, React",
                "Salary Estimate": "$90K-$110K (Glassdoor est.)",
                "Rating": -1.0,
                "Size": "Unknown",
                "employer_provided": 0,
            },
        ])

        impact = proc.get_skill_salary_impact("ML Engineer", skills=["aws", "ml", "Python", "Python", "Java"])
        self.assertEqual(list(impact.keys()), ["AWS", "Machine Learning", "Python"])
        self.assertEqual(
            impact["AWS"],
            {"job_count": 1, "with_skill_avg": 150000.0, "without_skill_avg": 100000.0, "premium_pct": 50.0},
        )
        self.assertEqual(
            impact["Python"],
            {"job_count": 2, "with_skill_avg": 125000.0, "without_skill_avg": 100000.0, "premium_pct": 25.0},
        )
        self.assertEqual(proc.get_skill_salary_impact("NonexistentRole"), {})

        summary = proc.get_company_profile_summary("ML Engineer")
        self.assertEqual(
            summary,
            {
                "total_openings": 3,
                "avg_rating": 4.0,
                "rated_openings": 2,
                "company_size_distribution": {"501 to 1000 employees": 2},
                "employer_provided_salaries": 1,
                "glassdoor_estimated_salaries": 2,
            },
        )

        # Verify on real eda_data.csv: invalid Rating (-1.0) and Size (Unknown/-1) are excluded
        ds_summary = self.processor.get_company_profile_summary("Data Scientist")
        self.assertEqual(ds_summary["total_openings"], 279)
        self.assertEqual(ds_summary["rated_openings"], 276)
        self.assertIsNotNone(ds_summary["avg_rating"])
        self.assertGreater(ds_summary["avg_rating"], 0.0)
        self.assertLessEqual(ds_summary["avg_rating"], 5.0)
        self.assertNotIn("Unknown", ds_summary["company_size_distribution"])
        self.assertNotIn("-1", ds_summary["company_size_distribution"])
        self.assertEqual(ds_summary["employer_provided_salaries"], 11)
        self.assertEqual(ds_summary["glassdoor_estimated_salaries"], 268)

    def test_per_unit_salary_ranges_and_negative_range_rejection(self):
        proc = self._processor_from_rows([
            {"Job Title": "Hourly Slash Range", "Salary Estimate": "$15/hr - $20/hr"},
            {"Job Title": "Hourly Words Range", "Salary Estimate": "$25 per hour - $35 per hour"},
            {"Job Title": "Annual Slash Range", "Salary Estimate": "$80K/yr - $100K/yr"},
            {"Job Title": "Negative Second Bound", "Salary Estimate": "$50K - $-30K"},
            {"Job Title": "Double Hyphen Negative", "Salary Estimate": "$50K - -$30K"},
        ])
        self.assertEqual(
            proc.get_salary_range("Hourly Slash Range"),
            {"min": 30000.0, "max": 40000.0, "midpoint": 35000.0},
        )
        self.assertEqual(
            proc.get_salary_range("Hourly Words Range"),
            {"min": 50000.0, "max": 70000.0, "midpoint": 60000.0},
        )
        self.assertEqual(
            proc.get_salary_range("Annual Slash Range"),
            {"min": 80000.0, "max": 100000.0, "midpoint": 90000.0},
        )
        for invalid in ("Negative Second Bound", "Double Hyphen Negative"):
            self.assertEqual(
                proc.get_salary_range(invalid),
                {"min": None, "max": None, "midpoint": None},
            )

    def test_minmax_salary_fallback_for_annual_salary_analytics(self):
        proc = self._processor_from_rows([
            {
                "Job Title": "Bio Analyst",
                "Location": "Boston, MA",
                "seniority": "senior",
                "Skills": "Python, SQL",
                "min_salary": 100,
                "max_salary": 120,
                "hourly": 0,
            },
            {
                "Job Title": "Bio Analyst",
                "Location": "Boston, MA",
                "seniority": "jr",
                "Skills": "SQL",
                "min_salary": 20,
                "max_salary": 30,
                "hourly": 1,
            },
        ])
        self.assertEqual(
            proc.get_seniority_breakdown("Bio Analyst")["avg_salary_by_seniority"],
            {"senior": 110000.0, "jr": 50000.0},
        )
        self.assertEqual(
            proc.get_location_salary_breakdown("Bio Analyst")["Boston, MA"],
            {"count": 2, "avg_salary": 80000.0, "min": 50000.0, "max": 110000.0},
        )
        impact = proc.get_skill_salary_impact("Bio Analyst", skills=["Python"])
        self.assertEqual(
            impact["Python"],
            {"job_count": 1, "with_skill_avg": 110000.0, "without_skill_avg": 50000.0, "premium_pct": 120.0},
        )

    def test_duplicate_dataframe_indices_do_not_crash_or_miscount(self):
        dup_df = pd.DataFrame(
            [
                {
                    "Job Title": "Cloud Engineer",
                    "Job Description": "Python and AWS",
                    "Skills": "Python",
                    "Salary Estimate": "$100K-$120K(Employer est.)",
                    "Location": "Remote - US",
                    "seniority": "senior",
                    "Size": "51 to 200 employees",
                    "Rating": 4.0,
                    "employer_provided": 1,
                    "min_salary": 100,
                    "max_salary": 120,
                    "avg_salary": 110.0,
                },
                {
                    "Job Title": "Cloud Engineer",
                    "Job Description": "Docker and k8s",
                    "Skills": "Docker, k8s",
                    "Salary Estimate": "$80K-$100K (Glassdoor est.)",
                    "Location": "Austin, TX",
                    "seniority": "jr",
                    "Size": "51 to 200 employees",
                    "Rating": 4.5,
                    "employer_provided": 0,
                    "min_salary": 80,
                    "max_salary": 100,
                    "avg_salary": 90.0,
                },
            ],
            index=[0, 0],
        )

        masks = CareerDataProcessor._extract_skill_masks(dup_df)
        self.assertEqual(int(masks["Python"].sum()), 1)
        self.assertEqual(int(masks["Docker"].sum()), 1)
        self.assertEqual(int(masks["Kubernetes"].sum()), 1)

        bounds = CareerDataProcessor._extract_salary_bounds_list(dup_df)
        self.assertEqual(bounds, [(100000.0, 120000.0), (80000.0, 100000.0)])

        annual = CareerDataProcessor._extract_annual_salaries(dup_df)
        self.assertEqual(annual.tolist(), [110000.0, 90000.0])

        proc = self._processor_from_rows([], columns=["Job Title"])
        proc.df = dup_df
        self.assertEqual(proc.get_salary_range("Cloud Engineer"), {"min": 80000.0, "max": 120000.0, "midpoint": 100000.0})
        self.assertEqual(proc.get_company_profile_summary("Cloud Engineer")["employer_provided_salaries"], 1)
        self.assertEqual(proc.get_company_profile_summary("Cloud Engineer")["glassdoor_estimated_salaries"], 1)

    def test_k8s_alias_detection_and_partial_skills_column_fallback(self):
        proc = self._processor_from_rows([
            {
                "Job Title": "Platform SRE",
                "Skills": "Python",
                "Job Description": "Only Python listed in Skills column.",
            },
            {
                "Job Title": "Platform SRE",
                "Skills": None,
                "Job Description": "Operate k8s clusters and SQL databases on AWS.",
            },
        ])
        top_skills = proc.get_top_skills_for_role("Platform SRE", top_n=10)
        self.assertEqual(set(top_skills), {"Python", "Kubernetes", "SQL", "AWS"})

    def test_case_insensitive_placeholder_filtering_preserves_seniority_na(self):
        proc = self._processor_from_rows([
            {
                "Job Title": "Data Ops",
                "Location": "unknown",
                "Sector": "N/A",
                "Size": "null",
                "seniority": "na",
                "Salary Estimate": "$90K-$110K",
            },
            {
                "Job Title": "Data Ops",
                "Location": "Denver, CO",
                "Sector": "Tech",
                "Size": "--",
                "seniority": "None",
                "Salary Estimate": "$90K-$110K",
            },
        ])
        self.assertEqual(proc.get_top_hiring_locations("Data Ops", top_n=5), {"Denver, CO": 1})
        self.assertEqual(proc.get_industry_distribution("Data Ops", top_n=5), {"Tech": 1})
        self.assertEqual(proc.get_company_profile_summary("Data Ops")["company_size_distribution"], {})
        self.assertEqual(proc.get_seniority_breakdown("Data Ops")["seniority_distribution"], {"na": 1})

    def test_non_finite_salary_values_are_rejected_and_fall_back(self):
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$" + "9" * 400))
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds(float("inf")))
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds(float("-inf")))

        proc = self._processor_from_rows([
            {
                "Job Title": "Quant Analyst",
                "Location": "NYC, NY",
                "seniority": "senior",
                "Skills": "Python",
                "avg_salary": float("inf"),
                "Salary Estimate": "$100K-$120K",
                "min_salary": 90,
                "max_salary": 110,
            },
            {
                "Job Title": "Quant Analyst",
                "Location": "NYC, NY",
                "seniority": "jr",
                "Skills": "SQL",
                "avg_salary": float("inf"),
                "Salary Estimate": None,
                "min_salary": 80,
                "max_salary": 100,
            },
            {
                "Job Title": "Quant Analyst",
                "Location": "Austin, TX",
                "seniority": "mid",
                "Skills": "SQL",
                "avg_salary": None,
                "Salary Estimate": None,
                "min_salary": float("inf"),
                "max_salary": 120,
            },
        ])
        self.assertEqual(
            proc.get_salary_range("Quant Analyst"),
            {"min": 80000.0, "max": 120000.0, "midpoint": 100000.0},
        )
        self.assertEqual(
            proc.get_seniority_breakdown("Quant Analyst")["avg_salary_by_seniority"],
            {"senior": 110000.0, "jr": 90000.0},
        )
        self.assertEqual(
            proc.get_location_salary_breakdown("Quant Analyst")["NYC, NY"],
            {"count": 2, "avg_salary": 100000.0, "min": 90000.0, "max": 110000.0},
        )
        impact = proc.get_skill_salary_impact("Quant Analyst", skills=["Python"])
        self.assertEqual(
            impact["Python"],
            {"job_count": 1, "with_skill_avg": 110000.0, "without_skill_avg": 90000.0, "premium_pct": 22.22},
        )

    def test_non_scalar_inputs_do_not_raise(self):
        for bad in ([1, 2], (1, 2), {"a": 1}, {1, 2}):
            self.assertIsNone(CareerDataProcessor._parse_salary_bounds(bad))
            self.assertIsNone(CareerDataProcessor._normalize_location(bad))

    def test_million_suffix_propagation_and_mixed_unit_salaries(self):
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$800 - $1.2M"))
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$1.2M - $800"))
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$50K/hr"))
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$50K - $70/hr"))

        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$1 - $1.5M"),
            (1_000_000.0, 1_500_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$50/hr - $100K/yr"),
            (100_000.0, 100_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$50K/yr - $70/hr"),
            (50_000.0, 140_000.0),
        )
        self.assertEqual(CareerDataProcessor._parse_salary_bounds("$50/h"), (100_000.0, 100_000.0))
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$25 - $35 an hour"),
            (50_000.0, 70_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$1.5K - $2K per month"),
            (18_000.0, 24_000.0),
        )
        self.assertEqual(CareerDataProcessor._parse_salary_bounds("$5000/mo"), (60_000.0, 60_000.0))
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$500 - $800 per month"),
            (6_000.0, 9_600.0),
        )

        not_hourly_df = pd.DataFrame([
            {"Salary Estimate": "Competitive (not hourly)", "min_salary": 100, "max_salary": 120},
        ])
        self.assertFalse(bool(CareerDataProcessor._is_hourly_series(not_hourly_df).iloc[0]))

    @staticmethod
    def _load_hack_module():
        class _DummyContext:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class _SessionState(dict):
            def __getattr__(self, name):
                if name in self:
                    return self[name]
                raise AttributeError(name)

            def __setattr__(self, name, value):
                self[name] = value

        st_mod = types.ModuleType("streamlit")
        st_mod.session_state = _SessionState()
        st_mod.set_page_config = MagicMock()
        st_mod.sidebar = _DummyContext()
        st_mod.title = MagicMock()
        st_mod.radio = MagicMock(return_value="Login")
        st_mod.text_input = MagicMock(return_value="")
        st_mod.button = MagicMock(return_value=False)
        st_mod.success = MagicMock()
        st_mod.error = MagicMock()
        st_mod.warning = MagicMock()
        st_mod.pyplot = MagicMock()
        st_mod.tabs = MagicMock(return_value=(_DummyContext(), _DummyContext()))
        st_mod.expander = MagicMock(return_value=_DummyContext())

        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = MagicMock()

        botocore_mod = types.ModuleType("botocore")
        botocore_exc = types.ModuleType("botocore.exceptions")
        botocore_exc.BotoCoreError = type("BotoCoreError", (Exception,), {})
        botocore_exc.ClientError = type("ClientError", (Exception,), {})

        created_axes = []

        def _fake_subplots(*args, **kwargs):
            fig_mock, ax_mock = MagicMock(), MagicMock()
            created_axes.append(ax_mock)
            return fig_mock, ax_mock

        plt_mod = types.ModuleType("matplotlib.pyplot")
        plt_mod.subplots = MagicMock(side_effect=_fake_subplots)
        plt_mod.close = MagicMock()
        plt_mod.created_axes = created_axes
        mpl_mod = types.ModuleType("matplotlib")
        mpl_mod.pyplot = plt_mod

        sns_mod = types.ModuleType("seaborn")
        sns_mod.boxplot = MagicMock()
        sns_mod.barplot = MagicMock()

        stubs = {
            "streamlit": st_mod,
            "boto3": boto3_mod,
            "botocore": botocore_mod,
            "botocore.exceptions": botocore_exc,
            "matplotlib": mpl_mod,
            "matplotlib.pyplot": plt_mod,
            "seaborn": sns_mod,
        }
        hack_path = Path(__file__).resolve().parent.parent / "hack.py"
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("hack_under_test", hack_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module, st_mod, plt_mod, sns_mod

    def test_hack_auth_uses_salted_pbkdf2_and_validates_inputs(self):
        hack, st_mod, _, _ = self._load_hack_module()
        self.assertFalse(hack.create_account("", "secret123"))
        self.assertFalse(hack.create_account("   ", "secret123"))
        self.assertFalse(hack.create_account("alice", ""))
        self.assertFalse(hack.login("", "secret123"))

        self.assertTrue(hack.create_account(" alice ", "s3cr3t!"))
        self.assertTrue(hack.create_account("bob", "s3cr3t!"))
        self.assertFalse(hack.create_account("alice", "other"))

        alice_hash = st_mod.session_state.users_db["alice"]["password_hash"]
        bob_hash = st_mod.session_state.users_db["bob"]["password_hash"]
        self.assertIn(":", alice_hash)
        self.assertNotEqual(alice_hash, bob_hash)

        self.assertFalse(hack.login("alice", "wrong"))
        self.assertTrue(hack.login(" alice ", "s3cr3t!"))
        self.assertEqual(st_mod.session_state.current_user, "alice")

        st_mod.session_state.users_db["bad"] = {"password_hash": "not-hex-salt", "profile_complete": False}
        self.assertFalse(hack.login("bad", "anything"))

    def test_hack_chart_helpers_duplicate_index_education_fallback_and_cleanup(self):
        hack, st_mod, plt_mod, sns_mod = self._load_hack_module()

        dup_loc_df = pd.DataFrame(
            [
                {"Location": "Austin, TX", "avg_salary": 100.0},
                {"Location": "Austin, TX", "avg_salary": 120.0},
            ],
            index=[0, 0],
        )
        hack.location_salary_comparison({"location": "Austin, TX"}, dup_loc_df)
        plotted_df = sns_mod.boxplot.call_args.kwargs["data"]
        self.assertEqual(len(plotted_df), 2)
        plt_mod.close.assert_called()

        plt_mod.close.reset_mock()
        edu_df = pd.DataFrame([
            {"education": " Master's ", "Salary Estimate": "$100K-$120K"},
            {"education": "master's", "Salary Estimate": "$120K-$140K"},
        ])
        captured_series = []

        def _fake_plot(series_self, *args, **kwargs):
            captured_series.append(series_self.copy())

        with patch.object(pd.Series, "plot", _fake_plot):
            hack.education_salary_comparison({"education": "Master's"}, edu_df)
        self.assertEqual(len(captured_series), 1)
        self.assertEqual(captured_series[0].to_dict(), {"Master's": 120000.0})
        st_mod.pyplot.assert_called()
        plt_mod.close.assert_called_once()

        st_mod.pyplot.reset_mock()
        plt_mod.close.reset_mock()
        hack.education_salary_comparison({"education": "Unknown"}, edu_df)
        st_mod.pyplot.assert_not_called()

        plt_mod.close.reset_mock()
        hack.skill_assessment_radar(
            {"current_role": "Data Scientist", "skills": [" Python ", "RStudio", "Apache Spark", "Amazon Web Services"]},
            hack.df,
        )
        ax = plt_mod.created_axes[-1]
        user_plot_y = ax.plot.call_args_list[0].args[1]
        self.assertEqual(user_plot_y[:4], [8, 6, 7, 9])
        plt_mod.close.assert_called_once()

    def test_salary_suffix_boundaries_inverted_k_propagation_and_annual_guard(self):
        # Trailing words starting with 'm'/'k' must not parse as million/thousand
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$2,500 monthly"),
            (30_000.0, 30_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$2,000 - $3,000 monthly"),
            (24_000.0, 36_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$5,000 min"),
            (5_000.0, 5_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$10,000 max"),
            (10_000.0, 10_000.0),
        )

        # K suffix propagation must not blow up when val_low > val_high
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$500 - $1.2K"))
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$100K - $50"))
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("$120 - $80K"))
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$500 - $1.5K per month"),
            (6_000.0, 18_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$80 - $120K"),
            (80_000.0, 120_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$80K - $120"),
            (80_000.0, 120_000.0),
        )

        # Parenthesized negatives, plural hourly tokens, and word-bounded 'to'
        self.assertIsNone(CareerDataProcessor._parse_salary_bounds("(- $50K)"))
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$20/hrs - $30/hrs"),
            (40_000.0, 60_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$25/hours"),
            (50_000.0, 50_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$100K total"),
            (100_000.0, 100_000.0),
        )

        # Explicit annual unit text suppresses hourly inference for avg_salary fallback
        mixed_df = pd.DataFrame([
            {"Salary Estimate": "$50/hr - $100K/yr", "avg_salary": 100.0},
            {"Salary Estimate": "$50K/yr - $70/hr", "avg_salary": 95.0},
            {"Salary Estimate": "$100K/yr (hourly bonus)", "avg_salary": 100.0},
            {"Salary Estimate": "$100K/yr", "avg_salary": 25.0, "hourly": 1},
        ])
        self.assertEqual(
            CareerDataProcessor._is_hourly_series(mixed_df).tolist(),
            [False, False, False, True],
        )
        self.assertEqual(
            CareerDataProcessor._extract_annual_salaries(mixed_df).tolist(),
            [100_000.0, 95_000.0, 100_000.0, 50_000.0],
        )

    def test_scikit_learn_space_variant_detected_in_job_description(self):
        proc = self._processor_from_rows([
            {
                "Job Title": "Applied Scientist",
                "Job Description": "Build models with Scikit learn and Pandas.",
            }
        ])
        skills = proc.get_top_skills_for_role("Applied Scientist", top_n=5)
        self.assertEqual(set(skills), {"Scikit-learn", "Pandas"})

    def test_hack_charts_use_passed_dataframe_and_handle_none_skills(self):
        hack, st_mod, plt_mod, sns_mod = self._load_hack_module()
        custom_df = pd.DataFrame([
            {
                "Job Title": "Custom Role XYZ",
                "Job Description": "Python and AWS",
                "avg_salary": 150.0,
            },
            {
                "Job Title": "Custom Role XYZ",
                "Job Description": "SQL only",
                "avg_salary": 100.0,
            },
        ])

        st_mod.pyplot.reset_mock()
        plt_mod.close.reset_mock()
        hack.skill_assessment_radar(
            {"current_role": "Custom Role XYZ", "skills": None},
            custom_df,
        )
        ax = plt_mod.created_axes[-1]
        industry_plot_y = ax.plot.call_args_list[1].args[1]
        self.assertEqual(industry_plot_y[:5], [5.0, 0.0, 0.0, 5.0, 0.0])
        st_mod.pyplot.assert_called_once()
        plt_mod.close.assert_called_once()

        st_mod.pyplot.reset_mock()
        plt_mod.close.reset_mock()
        sns_mod.barplot.reset_mock()
        hack.skills_vs_salary(
            {"current_role": "Custom Role XYZ", "skills": ["Python", "SQL"]},
            custom_df,
        )
        plotted = sns_mod.barplot.call_args.kwargs["data"]
        self.assertEqual(
            dict(zip(plotted["Skill"], plotted["Average Salary ($)"])),
            {"Python": 150_000.0, "SQL": 100_000.0},
        )
        st_mod.pyplot.assert_called_once()
        plt_mod.close.assert_called_once()

        st_mod.pyplot.reset_mock()
        hack.skills_vs_salary(
            {"current_role": "Custom Role XYZ", "skills": None},
            custom_df,
        )
        st_mod.pyplot.assert_not_called()
        hack.skills_vs_salary(
            {"current_role": "Custom Role XYZ", "skills": ["Python"]},
            None,
        )
        st_mod.pyplot.assert_not_called()

    def test_nullable_dtypes_in_flags_do_not_crash_or_drop_rows(self):
        nullable_df = pd.DataFrame({
            "Job Title": ["Dev", "Dev", "Dev"],
            "Rating": pd.Series([4.0, pd.NA, 5.0], dtype="Float64"),
            "python_yn": pd.Series([1, pd.NA, 0], dtype="Int64"),
            "hourly": pd.Series([1, pd.NA, 0], dtype="Int64"),
            "employer_provided": pd.Series([1, pd.NA, 0], dtype="Int64"),
            "avg_salary": pd.Series([50.0, 120.0, 100.0], dtype="Float64"),
            "Salary Estimate": [
                "$40-$60/hr (Employer est.)",
                "$110K-$130K (Glassdoor est.)",
                "$90K-$110K (Glassdoor est.)",
            ],
        })

        masks = CareerDataProcessor._extract_skill_masks(nullable_df)
        self.assertEqual(masks["Python"].dtype, bool)
        self.assertEqual(masks["Python"].tolist(), [True, False, False])

        is_hourly = CareerDataProcessor._is_hourly_series(nullable_df)
        self.assertEqual(is_hourly.dtype, bool)
        self.assertEqual(is_hourly.tolist(), [True, False, False])

        proc = self._processor_from_rows([], columns=["Job Title"])
        proc.df = nullable_df

        impact = proc.get_skill_salary_impact("Dev", skills=["Python"])
        self.assertEqual(
            impact["Python"],
            {
                "job_count": 1,
                "with_skill_avg": 100000.0,
                "without_skill_avg": 110000.0,
                "premium_pct": -9.09,
            },
        )

        summary = proc.get_company_profile_summary("Dev")
        self.assertEqual(summary["total_openings"], 3)
        self.assertEqual(summary["rated_openings"], 2)
        self.assertEqual(summary["avg_rating"], 4.5)
        self.assertEqual(summary["employer_provided_salaries"], 1)
        self.assertEqual(summary["glassdoor_estimated_salaries"], 2)

    def test_non_scalar_values_in_skills_column_do_not_crash(self):
        df = pd.DataFrame({
            "Job Title": ["Data Engineer", "Data Engineer"],
            "Skills": [["Python", "SQL"], None],
            "Job Description": ["Requires AWS and Docker", "Requires SQL"],
        })
        masks = CareerDataProcessor._extract_skill_masks(df)
        self.assertEqual(set(masks.keys()), {"AWS", "Docker", "SQL"})
        self.assertEqual(masks["SQL"].tolist(), [False, True])
        self.assertEqual(masks["AWS"].tolist(), [True, False])

    def test_hack_auth_hardening_save_profile_and_none_df_charts(self):
        hack, st_mod, _, _ = self._load_hack_module()

        self.assertTrue(hack.create_account("alice", "s3cr3t!"))
        stored = st_mod.session_state.users_db["alice"]["password_hash"]
        salt_hex, digest_hex = stored.split(":", 1)

        self.assertFalse(hack._verify_password(None, stored))
        self.assertFalse(hack._verify_password("s3cr3t!", f":{digest_hex}"))
        self.assertFalse(hack._verify_password("s3cr3t!", f"{salt_hex}:"))
        bad_digest = "é" * len(digest_hex)
        self.assertFalse(hack._verify_password("s3cr3t!", f"{salt_hex}:{bad_digest}"))
        self.assertFalse(hack._verify_password("s3cr3t!", f"{salt_hex}:zzzz"))
        self.assertTrue(hack._verify_password("s3cr3t!", stored))

        # save_profile guards missing/unauthenticated current_user
        self.assertFalse(
            hack.save_profile(
                "Data Scientist", 100000, "Remote", ["Python"], 3, "Master's"
            )
        )
        self.assertTrue(hack.login("alice", "s3cr3t!"))
        self.assertTrue(
            hack.save_profile(
                "Data Scientist", 100000, "Remote", ["Python"], 3, "Master's"
            )
        )
        self.assertTrue(st_mod.session_state.users_db["alice"]["profile_complete"])

        # Chart helpers handle df=None safely without AttributeError
        st_mod.pyplot.reset_mock()
        hack.location_salary_comparison({"location": "Austin, TX"}, None)
        hack.education_salary_comparison({"education": "Master's"}, None)
        st_mod.pyplot.assert_not_called()

    def test_hack_logout_clears_user_profile_state(self):
        class _DummyContext:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class _SessionState(dict):
            def __getattr__(self, name):
                if name in self:
                    return self[name]
                raise AttributeError(name)

            def __setattr__(self, name, value):
                self[name] = value

        st_mod = types.ModuleType("streamlit")
        st_mod.session_state = _SessionState({
            "users_db": {"alice": {"password_hash": "00:00", "profile_complete": True}},
            "current_user": "alice",
            "user_data": {"current_role": "Data Scientist", "current_salary": 150000},
            "profile_role": "Data Scientist",
            "profile_salary": 150000,
            "profile_location": "Remote",
            "profile_experience": 5,
            "profile_skills": ["Python"],
            "profile_education": "PhD",
        })
        st_mod.set_page_config = MagicMock()
        st_mod.sidebar = _DummyContext()
        st_mod.title = MagicMock()
        st_mod.radio = MagicMock(return_value="Login")
        st_mod.text_input = MagicMock(return_value="")
        st_mod.button = MagicMock(side_effect=lambda label, *a, **kw: label == "Logout")
        st_mod.selectbox = MagicMock(
            side_effect=lambda label, options, index=0, **kw: options[index]
        )
        st_mod.number_input = MagicMock(return_value=150000)
        st_mod.slider = MagicMock(return_value=5)
        st_mod.multiselect = MagicMock(return_value=["Python"])
        st_mod.success = MagicMock()
        st_mod.error = MagicMock()
        st_mod.warning = MagicMock()
        st_mod.pyplot = MagicMock()
        st_mod.rerun = MagicMock()
        st_mod.tabs = MagicMock(return_value=(_DummyContext(), _DummyContext()))
        st_mod.expander = MagicMock(return_value=_DummyContext())

        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = MagicMock()
        botocore_mod = types.ModuleType("botocore")
        botocore_exc = types.ModuleType("botocore.exceptions")
        botocore_exc.BotoCoreError = type("BotoCoreError", (Exception,), {})
        botocore_exc.ClientError = type("ClientError", (Exception,), {})
        plt_mod = types.ModuleType("matplotlib.pyplot")
        mpl_mod = types.ModuleType("matplotlib")
        mpl_mod.pyplot = plt_mod
        sns_mod = types.ModuleType("seaborn")

        stubs = {
            "streamlit": st_mod,
            "boto3": boto3_mod,
            "botocore": botocore_mod,
            "botocore.exceptions": botocore_exc,
            "matplotlib": mpl_mod,
            "matplotlib.pyplot": plt_mod,
            "seaborn": sns_mod,
        }
        hack_path = Path(__file__).resolve().parent.parent / "hack.py"
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("hack_logout_test", hack_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

        self.assertIsNone(st_mod.session_state.current_user)
        self.assertEqual(st_mod.session_state.user_data, {})
        for key in (
            "profile_role", "profile_salary", "profile_location",
            "profile_experience", "profile_skills", "profile_education",
        ):
            self.assertNotIn(key, st_mod.session_state)
        st_mod.rerun.assert_called_once()

    def test_monthly_article_case_insensitive_negatives_and_annual_guard(self):
        # Indefinite article monthly units must annualize by 12x, not default to annual
        self.assertEqual(
            CareerDataProcessor._classify_unit_token("a month"),
            "monthly",
        )
        self.assertEqual(
            CareerDataProcessor._classify_unit_token("a mo"),
            "monthly",
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$5,000 a month"),
            (60_000.0, 60_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$500 a month"),
            (6_000.0, 6_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$3,000 - $4,000 a month"),
            (36_000.0, 48_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$1.5K - $2K a month"),
            (18_000.0, 24_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds("$5,000 a mo"),
            (60_000.0, 60_000.0),
        )

        # Negative bounds with uppercase 'TO' must be rejected like lowercase 'to'
        for invalid in ("$50K TO -$30K", "$50K TO - $30K", "$50k to -$30k"):
            self.assertIsNone(CareerDataProcessor._parse_salary_bounds(invalid))

        # Explicit annual markers must suppress monthly/hourly fallback units
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds(
                "$100,000 - $120,000 annual (paid monthly)"
            ),
            (100_000.0, 120_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds(
                "$100,000 - $120,000 annually (paid monthly)"
            ),
            (100_000.0, 120_000.0),
        )
        self.assertEqual(
            CareerDataProcessor._parse_salary_bounds(
                "$100,000 - $120,000 annual (hourly bonus)"
            ),
            (100_000.0, 120_000.0),
        )

    def test_hack_login_restores_per_user_profile_and_isolates_users(self):
        hack, st_mod, _, _ = self._load_hack_module()
        self.assertTrue(hack.create_account("alice", "pw-alice"))
        self.assertTrue(hack.create_account("bob", "pw-bob"))

        self.assertTrue(hack.login("alice", "pw-alice"))
        alice_skills = ["Python", "SQL"]
        self.assertTrue(
            hack.save_profile(
                "Data Scientist", 140000, "Remote", alice_skills, 5, "Master's"
            )
        )
        # Mutating caller list must not mutate persisted profile
        alice_skills.append("Docker")
        alice_profile = st_mod.session_state.users_db["alice"]["profile"]
        self.assertEqual(alice_profile["skills"], ["Python", "SQL"])

        # Seed stale profile widget keys and switch directly to bob without logout
        st_mod.session_state["profile_role"] = "Data Scientist"
        st_mod.session_state["profile_salary"] = 140000
        self.assertTrue(hack.login("bob", "pw-bob"))
        self.assertEqual(st_mod.session_state.current_user, "bob")
        self.assertEqual(st_mod.session_state.user_data, {})
        self.assertNotIn("profile_role", st_mod.session_state)
        self.assertNotIn("profile_salary", st_mod.session_state)

        # Save distinct profile for bob, simulate logout, then re-login as alice
        self.assertTrue(
            hack.save_profile(
                "Data Analyst", 95000, "Austin, TX", ["Excel"], 2, "Bachelor's"
            )
        )
        st_mod.session_state.current_user = None
        st_mod.session_state.user_data = {}

        self.assertTrue(hack.login("alice", "pw-alice"))
        self.assertEqual(
            st_mod.session_state.user_data,
            {
                "current_role": "Data Scientist",
                "current_salary": 140000,
                "location": "Remote",
                "skills": ["Python", "SQL"],
                "years_experience": 5,
                "education": "Master's",
            },
        )
        # Mutating active session user_data must not corrupt stored profile
        st_mod.session_state.user_data["skills"].append("AWS")
        self.assertEqual(alice_profile["skills"], ["Python", "SQL"])

    def test_hack_chat_handles_empty_user_data_without_keyerror(self):
        class _DummyContext:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class _SessionState(dict):
            def __getattr__(self, name):
                if name in self:
                    return self[name]
                raise AttributeError(name)

            def __setattr__(self, name, value):
                self[name] = value

        st_mod = types.ModuleType("streamlit")
        st_mod.session_state = _SessionState({
            "users_db": {"alice": {"password_hash": "00:00", "profile_complete": True}},
            "current_user": "alice",
            "user_data": {},
        })
        st_mod.set_page_config = MagicMock()
        st_mod.sidebar = _DummyContext()
        st_mod.title = MagicMock()
        st_mod.radio = MagicMock(return_value="Login")
        st_mod.text_input = MagicMock(return_value="")
        st_mod.button = MagicMock(return_value=False)
        st_mod.selectbox = MagicMock(
            side_effect=lambda label, options, index=0, **kw: options[index]
        )
        st_mod.number_input = MagicMock(return_value=90000)
        st_mod.slider = MagicMock(return_value=3)
        st_mod.multiselect = MagicMock(return_value=["Python"])
        st_mod.success = MagicMock()
        st_mod.error = MagicMock()
        st_mod.warning = MagicMock()
        st_mod.header = MagicMock()
        st_mod.write = MagicMock()
        st_mod.chat_message = MagicMock(return_value=_DummyContext())
        st_mod.chat_input = MagicMock(return_value="What should I learn next?")
        st_mod.pyplot = MagicMock()
        st_mod.tabs = MagicMock(return_value=(_DummyContext(), _DummyContext()))
        st_mod.expander = MagicMock(return_value=_DummyContext())

        fake_body = MagicMock()
        fake_body.read.return_value = b'{"generation": "Focus on SQL and statistics."}'
        fake_client = MagicMock()
        fake_client.invoke_model.return_value = {"body": fake_body}

        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = MagicMock(return_value=fake_client)
        botocore_mod = types.ModuleType("botocore")
        botocore_exc = types.ModuleType("botocore.exceptions")
        botocore_exc.BotoCoreError = type("BotoCoreError", (Exception,), {})
        botocore_exc.ClientError = type("ClientError", (Exception,), {})
        plt_mod = types.ModuleType("matplotlib.pyplot")
        mpl_mod = types.ModuleType("matplotlib")
        mpl_mod.pyplot = plt_mod
        sns_mod = types.ModuleType("seaborn")

        stubs = {
            "streamlit": st_mod,
            "boto3": boto3_mod,
            "botocore": botocore_mod,
            "botocore.exceptions": botocore_exc,
            "matplotlib": mpl_mod,
            "matplotlib.pyplot": plt_mod,
            "seaborn": sns_mod,
        }
        hack_path = Path(__file__).resolve().parent.parent / "hack.py"
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("hack_chat_test", hack_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

        fake_client.invoke_model.assert_called_once()
        self.assertEqual(
            st_mod.session_state.chat_history["alice"][-1],
            {"role": "assistant", "content": "Focus on SQL and statistics."},
        )


if __name__ == "__main__":
    unittest.main()
