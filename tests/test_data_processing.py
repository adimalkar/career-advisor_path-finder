import unittest
import os
from data_processing import CareerDataProcessor


class TestCareerDataProcessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # eda_data.csv is present in repository root
        cls.processor = CareerDataProcessor(data_path="eda_data.csv")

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


if __name__ == "__main__":
    unittest.main()
