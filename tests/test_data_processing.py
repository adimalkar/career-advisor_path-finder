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


if __name__ == "__main__":
    unittest.main()
