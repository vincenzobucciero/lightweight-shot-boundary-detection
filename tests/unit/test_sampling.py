import unittest
from collections import Counter

from shot_detection.data.sampling import (
    DEFAULT_WEIGHTS,
    allocate_quotas,
    select_windows,
    window_key
)


def create_rows():
    rows = []

    counts = {
        "reference_negative_only": 10,
        "hard_only": 8,
        "gradual_only": 6,
        "both": 4,
        "no_supervision": 1
    }

    for category, count in counts.items():
        for i in range(count):
            rows.append({
                "role": "training",
                "source_split": "train",
                "filename": "{}_{}.mp4".format(category, i),
                "core_start": 0,
                "category": category
            })

    rows.append({
        "role": "validation",
        "source_split": "train",
        "filename": "validation.mp4",
        "core_start": 0,
        "category": "hard_only"
    })

    rows.append({
        "role": "validation",
        "source_split": "train",
        "filename": "validation_masked.mp4",
        "core_start": 0,
        "category": "no_supervision"
    })

    for i, category in enumerate(("both", "no_supervision")):
        rows.append({
            "role": "supplemental",
            "source_split": "only_gradual",
            "filename": "supplemental_{}.mp4".format(i),
            "core_start": 0,
            "category": category
        })

    return rows


class SamplingTests(unittest.TestCase):

    def setUp(self):
        self.rows = create_rows()

    def test_exact_quotas(self):
        quotas = allocate_quotas(
            10, DEFAULT_WEIGHTS
        )

        self.assertEqual(quotas, {
            "reference_negative_only": 4,
            "hard_only": 3,
            "gradual_only": 2,
            "both": 1
        })

    def test_nonintegral_quota_allocation(self):
        quotas = allocate_quotas(
            17, DEFAULT_WEIGHTS
        )

        self.assertEqual(sum(quotas.values()), 17)

    def test_exhaustive_training(self):
        selected = select_windows(self.rows)

        self.assertEqual(len(selected), 28)
        self.assertTrue(
            all(r["role"] == "training" for r in selected)
        )

    def test_excludes_unsupervised_training(self):
        selected = select_windows(self.rows)

        self.assertTrue(all(
            r["category"] != "no_supervision"
            for r in selected
        ))

    def test_full_validation_preserved(self):
        selected = select_windows(
            self.rows, role="validation"
        )

        self.assertEqual(len(selected), 2)

    def test_supplemental_positive_only(self):
        selected = select_windows(
            self.rows, role="supplemental"
        )

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["category"], "both")

    def test_stratified_category_counts(self):
        selected = select_windows(
            self.rows,
            mode="stratified_subset",
            budget=10
        )

        counts = Counter(r["category"] for r in selected)

        self.assertEqual(counts, {
            "reference_negative_only": 4,
            "hard_only": 3,
            "gradual_only": 2,
            "both": 1
        })

    def test_deterministic_sampling(self):
        a = select_windows(
            self.rows,
            mode="stratified_subset",
            budget=10,
            seed=42,
            epoch=0
        )

        b = select_windows(
            list(reversed(self.rows)),
            mode="stratified_subset",
            budget=10,
            seed=42,
            epoch=0
        )

        self.assertEqual(a, b)

    def test_rotation_across_epochs(self):
        a = select_windows(
            self.rows,
            mode="stratified_subset",
            budget=10,
            epoch=0
        )

        b = select_windows(
            self.rows,
            mode="stratified_subset",
            budget=10,
            epoch=1
        )

        self.assertFalse(
            {window_key(r) for r in a}
            & {window_key(r) for r in b}
        )

    def test_no_replacement(self):
        selected = select_windows(
            self.rows,
            mode="stratified_subset",
            budget=10,
            epoch=9
        )

        self.assertEqual(
            len({window_key(r) for r in selected}),
            10
        )

    def test_excessive_budget_rejected(self):
        with self.assertRaises(ValueError):
            select_windows(
                self.rows,
                mode="stratified_subset",
                budget=100
            )

    def test_test_role_rejected(self):
        with self.assertRaises(ValueError):
            select_windows(self.rows, role="test")

    def test_balanced_validation_rejected(self):
        with self.assertRaises(ValueError):
            select_windows(
                self.rows,
                role="validation",
                mode="stratified_subset",
                budget=1
            )

    def test_duplicate_identity_rejected(self):
        rows = self.rows + [self.rows[0]]

        with self.assertRaises(ValueError):
            select_windows(rows)


if __name__ == "__main__":
    unittest.main()
