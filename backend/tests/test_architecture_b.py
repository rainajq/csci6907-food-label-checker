import json
import unittest

from backend.architecture_b import parse_b_response


class ArchitectureBResponseTests(unittest.TestCase):

    def test_uncertain_with_string_evidence(self):
        raw = json.dumps({
            "decision": "Uncertain",
            "explanation": "Ingredient list is missing.",
            "evidence": "No ingredient list was provided."
        })

        result = parse_b_response(raw, "Spice Blend INGREDIENT")

        self.assertEqual(result["decision"], "Uncertain")
        self.assertEqual(result["evidence"], [])

    def test_exact_quote_as_string(self):
        raw = json.dumps({
            "decision": "Not suitable",
            "explanation": "Contains milk.",
            "evidence": "milk"
        })

        result = parse_b_response(raw, "Ingredients: milk, sugar")

        self.assertEqual(result["decision"], "Not suitable")
        self.assertEqual(result["evidence"], ["milk"])

    def test_unsupported_string_evidence(self):
        raw = json.dumps({
            "decision": "Suitable",
            "explanation": "Compatible.",
            "evidence": "All ingredients are vegan."
        })

        with self.assertRaises(ValueError):
            parse_b_response(raw, "Ingredients: unknown")


if __name__ == "__main__":
    unittest.main()
