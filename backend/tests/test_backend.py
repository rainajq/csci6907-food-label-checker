import io
import json
import unittest
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
from backend.config import verify_assets
from backend import rules, inference, service
from backend.main import app

class BackendTests(unittest.TestCase):
    def test_assets(self):
        self.assertTrue(verify_assets())

    def test_rules(self):
        cases = [
            ("milk", "vegan", "Not suitable", False, {}),
            ("milk", "vegetarian", "Suitable", False, {}),
            ("wheat flour", "gluten_free", "Not suitable", False, {}),
            ("water, salt", "vegan", "Suitable", False, {}),
            ("water, salt", "vegan", "Uncertain", False, {"warnings": ["May contain milk"]}),
            ("water, salt", "vegan", "Uncertain", False, {"panel_status": "partial"}),
            ("water, mysteryxyz", "vegan", "Uncertain", True, {}),
            ("water, mysteryxyz", "vegan", "Uncertain", True, {"warnings": ["May contain milk"]}),
            ("milk", "vegan", "Not suitable", False, {"truncated": True}),
            ("water", "vegan", "Technical failure", False, {"inference_status": "Failed"}),
        ]
        for text, req, decision, route, kw in cases:
            with self.subTest(text=text, req=req, kw=kw):
                r = rules.run_c_finalized_rules(rules.make_c_synthetic_extraction(text, **kw), req)
                self.assertEqual(r["decision"], decision)
                self.assertEqual(r["fallback_required"], route)

    def test_parsers(self):
        parsed = inference.parse_architecture_a_response(
            '{"decision":"Unclear","explanation":"Unreadable","evidence":[]}')
        self.assertEqual(parsed["decision"], "Uncertain")
        record = rules.make_c_synthetic_extraction("water")["extraction"]
        self.assertEqual(inference.parse_architecture_c_response(json.dumps(record))["extraction"], record)
        expected = [{"ingredient_id": "U001", "ingredient": "x"}]
        for bad in ('{"U001":"Compatible","U001":"Unknown"}','{}','{"U001":"Suitable"}'):
            with self.assertRaises(ValueError):
                inference.parse_c_optimized_fallback_response(bad, expected)
        parsed, _, count = inference.parse_c_optimized_fallback_response('{"U001":"compatible"}', expected)
        self.assertEqual(parsed[0]["status"], "Compatible")
        self.assertEqual(count, 1)

    def test_fallback_restrictions(self):
        for allowed, expected in [
            (["Suitable","Not suitable","Uncertain"], "Suitable"),
            (["Not suitable","Uncertain"], "Uncertain")
        ]:
            task = {"allowed_decisions": allowed}
            compatible = [{"ingredient": "x", "status": "Compatible"}]
            prohibited = [{"ingredient": "x", "status": "Prohibited"}]
            self.assertEqual(inference.aggregate_c_fallback_decision(task, compatible)["decision"], expected)
            self.assertEqual(inference.aggregate_c_fallback_decision(task, prohibited)["decision"], "Not suitable")
            self.assertEqual(inference.aggregate_c_fallback_decision(task, compatible, truncated=True)["decision"], "Uncertain")

    def test_a_recovery_orchestration(self):
        failed = {"inference_status":"Failed","generation_limit_reached":True}
        success = {"inference_status":"Success","decision":"Suitable","explanation":"Mock result",
                   "evidence":["water"],"generated_tokens":50,"generation_limit_reached":False,"parse_method":"strict_json"}
        with patch.object(inference, "initialize"), patch.object(inference, "run_architecture_a", side_effect=[failed,success]) as runner:
            result = service.analyze("unused", "vegan", "A")
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(result["decision"],"Suitable")
        self.assertTrue(result["details"]["recovery_attempted"])
        self.assertEqual(inference.A_GENERATION_CONFIG["max_new_tokens"],512)

    def test_c_orchestration(self):
        record = rules.make_c_synthetic_extraction("milk")
        record["inference_time_seconds"] = 0.1
        with patch.object(inference, "initialize"), patch.object(inference, "run_architecture_c", return_value=record), patch.object(inference, "run_c_optimized_llm_fallback") as fallback:
            result = service.analyze("unused","vegan","C")
        self.assertEqual(result["decision"],"Not suitable")
        fallback.assert_not_called()

    def test_api_validation_and_dispatch(self):
        image = io.BytesIO()
        Image.new("RGB", (20,20)).save(image, format="PNG")
        file = {"image": ("test.png", image.getvalue(), "image/png")}
        with TestClient(app) as client, patch("backend.main.analyze", return_value={"decision":"Uncertain"}) as mock:
            self.assertEqual(client.get("/health").status_code,200)
            r = client.post("/analyze", files=file, data={"approach":"A","requirement":"gluten"})
            self.assertEqual(r.status_code,200)
            self.assertEqual(mock.call_args.args[1:],("gluten_free","A"))
            r = client.post("/analyze", files=file, data={"approach":"B","requirement":"vegan"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(mock.call_args.args[1:], ("vegan", "B"))
            self.assertEqual(client.post("/analyze", files=file, data={"approach":"A","requirement":"peanut"}).status_code,422)
            self.assertEqual(client.post("/analyze", files={"image":("bad.png",b"not an image","image/png")}, data={"approach":"C","requirement":"vegan"}).status_code,400)

if __name__ == "__main__":
    unittest.main()
