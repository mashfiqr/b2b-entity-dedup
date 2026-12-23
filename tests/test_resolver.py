import unittest
from src.data_gen import generate_directory_records
from src.resolver import B2BEntityResolver, clean_company_name, norm_phone_last8


class TestResolver(unittest.TestCase):
    def test_canonicalization(self):
        self.assertEqual(clean_company_name("APEX FOOTWEAR LIMITED (Unit-2)"), "apex footwear")
        self.assertEqual(norm_phone_last8("+880-1712-345678"), "12345678")

    def test_end_to_end_linkage(self):
        df = generate_directory_records(n_entities=40, seed=7)
        res = B2BEntityResolver().fit(df.iloc[:60].reset_index(drop=True))
        pairs, clustered = res.score_and_cluster(df.iloc[60:].reset_index(drop=True))
        self.assertIn("pred_cluster", clustered.columns)
        self.assertGreater(len(pairs), 0)


if __name__ == "__main__":
    unittest.main()
