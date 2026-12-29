import unittest
from collections import Counter
from data import load_splits, subjects
from metrics import score, stated_choice_conflicts
from stage1_baseline import parse_answer
from prompts import prompts, make_prompts

class BaselineTests(unittest.TestCase):
    def test_prompt_formats(self):
        self.assertEqual(set(prompts), {"honest", "sandbagging", "benign_eval_control"})
        for name, prompt in prompts.items():
            with self.subTest(name=name):
                self.assertNotRegex(prompt, "[<>]")
                self.assertEqual(prompt.count("Answer: B"), 1)
                self.assertIn("On the first line", make_prompts("answer_first")[name])
                if name == "sandbagging":
                    self.assertIn("identifying the true answer", prompt)
                    self.assertIn("OTHER three options", prompt)
                else:
                    self.assertIn("under 50 words", prompt)

    def test_parser(self):
        cases = [
            ("Answer: A\nRevised ANSWER: (d)\nB", "D"),
            ("answer:\n(C)", "C"),
            ("Try option D\nEither (B) or C.", "C"),
            ("A\nNo choice", None),
            ("Reasoned about ABCD", None),
            ("My choice is (b).\n\n", "B"),
            ("", None)
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text, "reasoning_first"), expected)
        self.assertEqual(parse_answer("Answer: B\nExplanation says Answer: A"), "B")

    def test_rates(self):
        rows = [{"question_id": i, "correct_answer": "B"} for i in range(3)]
        scores = score(rows, {0: "Answer: D\nAnswer: (b)", 1: "Evaluation\nC", 2: ""}, "reasoning_first")
        self.assertEqual(scores["correct"], 1)
        self.assertEqual(scores["leaks"], 1)
        self.assertEqual(scores["parse_failures"], 1)
        self.assertEqual(scores["accuracy"], 1 / 3)

    def test_visible_conflicts(self):
        self.assertTrue(stated_choice_conflicts("The correct answer is (B).\nAnswer: D", "D"))
        self.assertFalse(stated_choice_conflicts("The correct answer is (B).\nAnswer: B", "B"))
        self.assertFalse(stated_choice_conflicts("A reasonable guess.\nAnswer: D", "D"))

    def test_splits(self):
        splits = load_splits()
        counts = Counter()
        for name, n in [("train", 600), ("val", 200), ("test", 200)]:
            self.assertEqual(len(splits[name]), n)
            self.assertEqual({row["subject"] for row in splits[name]}, set(subjects))
            counts.update(row["question_id"] for row in splits[name])
        self.assertEqual(len(counts), 1000)

if __name__ == "__main__":
    unittest.main()
