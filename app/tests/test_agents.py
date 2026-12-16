"""Tests of the agents, the orchestrator and the reasoners (standard library only, no API calls).

Run from the app folder:  python -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mosaic.agents import nodule_type_from_texture
from mosaic.cases import load_cases, reference_labels
from mosaic.contracts import CaseInput, MalignancyPrediction
from mosaic.imaging.demo import DemoAttributeModel, PrecomputedModel, PrevalencePriorModel
from mosaic.model_cards import HeadCard, ModelCards
from mosaic.orchestrator import Orchestrator, review
from mosaic.rag import build_retriever
from mosaic.reasoning.claude import ClaudeReasoner
from mosaic.reasoning.rule_based import RuleBasedReasoner, guideline_rule
from mosaic.report import render_markdown

ATTRS = {"subtlety": 5.0, "internalStructure": 1.0, "calcification": 6.0, "sphericity": 3.75,
         "margin": 3.25, "lobulation": 3.0, "spiculation": 4.25, "texture": 4.75}


def demo_case(**attrs) -> CaseInput:
    return CaseInput(case_id="TEST_nodule0", patient_id="TEST", metadata={**ATTRS, **attrs})


class FixedModel:
    """Malignancy model with a fixed output and a validated card."""
    name = "fixed"

    def __init__(self, p, uncertainty=0.02, threshold=0.5):
        self.p, self.u, self.t = p, uncertainty, threshold

    def predict(self, case):
        return MalignancyPrediction(self.p, self.t, self.u, attributes=dict(ATTRS), model_name=self.name)


def cards_for(model_name: str, auc=0.9, ci_low=0.8, n_pos=30) -> ModelCards:
    return ModelCards({"malignancy": HeadCard("malignancy", model_name, "AUC", auc, ci_low, 0.95, 66, n_pos)})


class TestModelCards(unittest.TestCase):
    def test_shipped_cards(self):
        # Stage 3 cross-validation with the pessimistic labels: no head reaches the policy, malignancy included
        cards = ModelCards.load()
        usable, reason = cards.get("malignancy").reliability()
        self.assertFalse(usable, reason)
        self.assertIn("below 0.7", reason)
        for head in ("subtype", "EGFR", "KRAS", "ALK"):
            usable, reason = cards.get(head).reliability()
            self.assertFalse(usable, reason)

    def test_stage2_malignancy_card_is_usable(self):
        # the Stage 2 malignancy result (AUC 0.922 [0.830, 0.982], 30 positives) passes the policy
        self.assertTrue(cards_for("Small 3D CNN (Stage 2)", 0.922, 0.830, 30).get("malignancy").reliability()[0])

    def test_reasons(self):
        self.assertIn("not interpretable", HeadCard("ALK", "m", "AUC", 0.9, 0.8, 0.95, 20, 1).reliability()[1])
        self.assertIn("chance", HeadCard("EGFR", "m", "AUC", 0.7, 0.45, 0.9, 50, 20).reliability()[1])
        self.assertFalse(HeadCard("x", "m", "AUC", None).reliability()[0])


class TestGuidelineRules(unittest.TestCase):
    def test_fleischner_and_lungrads(self):
        cases = [({"diameter_mm": 4}, "macmahon2017fleischner#solid-lt6"),
                 ({"diameter_mm": 7}, "macmahon2017fleischner#solid-6-8"),
                 ({"diameter_mm": 8}, "macmahon2017fleischner#solid-6-8"),
                 ({"diameter_mm": 12}, "macmahon2017fleischner#solid-gt8"),
                 ({"diameter_mm": 10, "type": "part-solid"}, "macmahon2017fleischner#subsolid"),
                 ({"diameter_mm": 5, "context": "screening"}, "acr2022lungrads#cat2"),
                 ({"diameter_mm": 7, "context": "screening"}, "acr2022lungrads#cat3"),
                 ({"diameter_mm": 10, "context": "screening"}, "acr2022lungrads#cat4a"),
                 ({"diameter_mm": 20, "context": "screening"}, "acr2022lungrads#cat4b"),
                 ({}, "macmahon2017fleischner#scope")]
        for nodule, expected in cases:
            self.assertEqual(guideline_rule(nodule)[0], expected, nodule)

    def test_texture(self):
        self.assertEqual(nodule_type_from_texture(1.0), "ground-glass")
        self.assertEqual(nodule_type_from_texture(3.0), "part-solid")
        self.assertEqual(nodule_type_from_texture(5.0), "solid")


class TestOrchestrator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = build_retriever("bm25")

    def make(self, model, cards=None, demo=False, reasoner=None, tmp=None):
        return Orchestrator(model, PrevalencePriorModel(), self.retriever, reasoner or RuleBasedReasoner(),
                            cards=cards or ModelCards.load(), demo_mode=demo, runs_dir=tmp or tempfile.mkdtemp())

    def test_demo_run_cites_only_retrieved(self):
        state = self.make(DemoAttributeModel(), demo=True).run(demo_case(), {"diameter_mm": 7})
        rep = state.report
        allowed = {e.id for e in state.allowed_evidence}
        self.assertTrue(rep["recommendations"])
        for r in rep["recommendations"]:
            self.assertTrue(set(r["citations"]) <= allowed)
        self.assertIn("macmahon2017fleischner#solid-6-8", [ref["id"] for ref in rep["references"]])
        self.assertEqual(rep["quality"]["valid_citations"], 1.0)
        self.assertIn("DEMO MODE", render_markdown(rep))

    def test_unvalidated_model_is_withheld(self):
        state = self.make(DemoAttributeModel(), demo=False).run(demo_case(), {"diameter_mm": 7})
        self.assertFalse(state.findings["malignancy"]["usable"])
        self.assertEqual(state.assessment.risk_band, "indeterminate")
        self.assertIn("withheld", render_markdown(state.report))

    def test_biomarkers_abstain_and_values_hidden(self):
        state = self.make(FixedModel(0.9), cards=cards_for("fixed")).run(demo_case(), {"diameter_mm": 12})
        heads = state.findings["virtual_biopsy"]["heads"]
        self.assertTrue(all(not h["usable"] and h["value"] is None for h in heads.values()))
        self.assertTrue(any("molecular testing" in r["text"] for r in state.report["recommendations"]))

    def test_low_risk_skips_virtual_biopsy(self):
        state = self.make(FixedModel(0.05), cards=cards_for("fixed")).run(demo_case(), {"diameter_mm": 4})
        self.assertEqual(state.findings["virtual_biopsy"]["status"], "skipped")
        self.assertEqual(state.assessment.risk_band, "low")

    def test_near_threshold_requests_second_read(self):
        state = self.make(FixedModel(0.55), cards=cards_for("fixed")).run(demo_case(), {"diameter_mm": 7})
        self.assertTrue(state.assessment.needs_second_read)

    def test_image_model_failure_degrades_gracefully(self):
        class Broken:
            name = "broken"

            def predict(self, case):
                raise RuntimeError("weights not found")

        state = self.make(Broken()).run(demo_case(), {"diameter_mm": 12})
        self.assertTrue(state.errors)
        self.assertEqual(state.report["recommendations"][0]["citations"], ["macmahon2017fleischner#solid-gt8"])

    def test_save_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            orch = self.make(DemoAttributeModel(), demo=True, tmp=tmp)
            run_dir = orch.save(orch.run(demo_case(), {"diameter_mm": 7}))
            for name in ("report.json", "report.md", "trace.jsonl", "case.json"):
                self.assertTrue((run_dir / name).exists(), name)
            with self.assertRaises(ValueError):
                review(run_dir, "rejected", "Dr. Test")             # rejection needs a reason
            out = review(run_dir, "edited", "Dr. Test", "shorter interval",
                         edited_recommendations=["CT at 3 months."])
            self.assertEqual(out["final_status"], "edited")
            events = [json.loads(l)["event"] for l in (run_dir / "trace.jsonl").read_text().splitlines()]
            self.assertEqual(events[0], "start")
            self.assertEqual(events[-1], "review")


def fake_response(stop_reason, content):
    return SimpleNamespace(stop_reason=stop_reason, content=content, stop_details=None,
                           usage=SimpleNamespace(input_tokens=100, output_tokens=50))


class FakeClient:
    """Scripted stand-in for anthropic.Anthropic(): records the requests, replays the responses."""

    def __init__(self, responses):
        self.responses, self.requests = list(responses), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


class TestClaudeReasoner(unittest.TestCase):
    def setUp(self):
        self.retriever = build_retriever("bm25")
        final = {"summary": "7 mm solid nodule.", "risk_band": "intermediate", "needs_second_read": True,
                 "recommendations": [
                     {"text": "CT at 6-12 months.", "citations": ["macmahon2017fleischner#solid-6-8"]},
                     {"text": "Invented advice.", "citations": ["made-up#1"]}],
                 "caveats": ["Size measured by the radiologist."]}
        self.client = FakeClient([
            fake_response("tool_use", [SimpleNamespace(type="tool_use", id="tu_1", name="search_evidence",
                                                       input={"query": "Fleischner solid 6 to 8 mm", "k": 3})]),
            fake_response("end_turn", [SimpleNamespace(type="text", text=json.dumps(final))]),
        ])

    def test_loop_and_citation_guard(self):
        reasoner = ClaudeReasoner(client=self.client)
        orch = Orchestrator(FixedModel(0.5), PrevalencePriorModel(), self.retriever, reasoner,
                            cards=cards_for("fixed"), runs_dir=tempfile.mkdtemp())
        state = orch.run(demo_case(), {"diameter_mm": 7})

        # request shape: fallbacks on, structured output, strict tool
        req = self.client.requests[0]
        self.assertEqual(req["fallbacks"], "default")
        self.assertEqual(req["output_config"]["format"]["type"], "json_schema")
        self.assertTrue(req["tools"][0]["strict"])
        # the tool result went back in one user message after the assistant turn
        second = self.client.requests[1]["messages"]
        self.assertEqual(second[-2]["role"], "assistant")
        self.assertEqual(second[-1]["content"][0]["tool_use_id"], "tu_1")
        # the search is in the trace, the fabricated citation was removed by the guard
        self.assertTrue(any(e["event"] == "tool_call" for e in state.trace))
        self.assertEqual(len(state.report["recommendations"]), 1)
        self.assertEqual(state.report["removed_recommendations"][0]["citations"], ["made-up#1"])
        self.assertEqual(state.report["quality"]["valid_citations"], 0.5)

    def test_no_identifier_or_path_sent_to_the_model(self):
        reasoner = ClaudeReasoner(client=self.client)
        orch = Orchestrator(FixedModel(0.5), PrevalencePriorModel(), self.retriever, reasoner,
                            cards=cards_for("fixed"), runs_dir=tempfile.mkdtemp())
        case = demo_case()
        state = orch.run(case, {"diameter_mm": 7})
        state.findings["malignancy"]["saliency_path"] = f"saliency/{case.case_id}.png"
        prompt = json.dumps(self.client.requests[0]["messages"][0]["content"])
        self.assertNotIn(case.case_id, prompt)
        self.assertNotIn(case.patient_id, prompt)
        from mosaic.reasoning.claude import for_llm
        self.assertNotIn("saliency_path", json.dumps(for_llm(state.findings)))

    def test_refusal_falls_back_to_rules(self):
        client = FakeClient([SimpleNamespace(stop_reason="refusal", content=[],
                                             stop_details=SimpleNamespace(category="bio"), usage=None)])
        orch = Orchestrator(FixedModel(0.5), PrevalencePriorModel(), self.retriever,
                            ClaudeReasoner(client=client), cards=cards_for("fixed"), runs_dir=tempfile.mkdtemp())
        state = orch.run(demo_case(), {"diameter_mm": 7})
        self.assertEqual(state.assessment.reasoner, "rule-based")
        self.assertTrue(any(e["event"] == "reasoner_failed" for e in state.trace))


class TestNoduleGeometry(unittest.TestCase):
    def test_size_from_annotations_reaches_the_agents_without_labels(self):
        import argparse
        from mosaic.cases import DEFAULT_TABLE, load_cases
        from mosaic.cli import clinical_from_args
        with tempfile.TemporaryDirectory() as tmp:
            geo = Path(tmp) / "geo.csv"
            geo.write_text("patient_id,nodule_idx,readers,malignancy_median,diameter_mm,volume_mm3\n"
                           "LIDC-IDRI-0001,0,4,5.0,32.756,6989.7\n", encoding="utf-8")
            case = load_cases(DEFAULT_TABLE, geometry=geo)["LIDC-IDRI-0001_nodule0"]
        self.assertAlmostEqual(case.metadata["diameter_mm"], 32.756)
        self.assertNotIn("malignancy_median", case.metadata)                # the label stays out of the case
        args = argparse.Namespace(context="incidental", risk="low", diameter_mm=None, type=None)
        clinical = clinical_from_args(args, case)
        self.assertEqual(clinical["diameter_mm"], 32.8)
        self.assertIn("not measured by the system", clinical["size_source"])
        args.diameter_mm = 7.0                                               # the user's value wins
        self.assertEqual(clinical_from_args(args, case)["size_source"], "entered by the user")


class TestDataAndPrecomputed(unittest.TestCase):
    def test_cases_have_no_labels(self):
        cases = load_cases()
        self.assertGreater(len(cases), 400)
        case = cases["LIDC-IDRI-0001_nodule0"]
        self.assertNotIn("malignancy_mean", case.metadata)
        self.assertIn("malignancy_mean", reference_labels()["LIDC-IDRI-0001_nodule0"])

    def test_precomputed_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            path.write_text("case_id,model,p_malignant,threshold,uncertainty,attr_spiculation,sub_adenocarcinoma,"
                            "sub_squamous,sub_other / NOS,bio_EGFR,bio_KRAS,bio_ALK\n"
                            "TEST_nodule0,Small 3D CNN (Stage 2),0.8,0.42,0.05,3.1,0.7,0.2,0.1,0.3,0.2,0.01\n")
            src = PrecomputedModel(path)
            m = src.malignancy.predict(demo_case())
            self.assertEqual((m.probability, m.threshold), (0.8, 0.42))
            self.assertEqual(src.biopsy.predict(demo_case()).biomarker_probs["EGFR"], 0.3)
            # a validated card for this model name makes the head usable without demo mode
            orch = Orchestrator(src.malignancy, src.biopsy, build_retriever(), RuleBasedReasoner(),
                                cards=cards_for("Small 3D CNN (Stage 2)"), runs_dir=tmp)
            self.assertTrue(orch.run(demo_case(), {"diameter_mm": 9}).findings["malignancy"]["usable"])
            # with the shipped cards there is no card for this name, so the head abstains
            orch = Orchestrator(src.malignancy, src.biopsy, build_retriever(), RuleBasedReasoner(), runs_dir=tmp)
            self.assertFalse(orch.run(demo_case(), {"diameter_mm": 9}).findings["malignancy"]["usable"])


if __name__ == "__main__":
    unittest.main()
