import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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


if __name__ == "__main__":
    unittest.main()
