"""Tests of the Stage 3 imaging code on a tiny synthetic dataset (CPU, about a minute).

They check that the code runs end to end and keeps its guarantees (no patient in two splits, every case
predicted once, checkpoints load into the app). The numbers they produce are not results.
Skipped when PyTorch, pandas or scikit-learn are not installed."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAVE_STACK = all(importlib.util.find_spec(m) for m in ("torch", "pandas", "sklearn"))
HAVE_MONAI = importlib.util.find_spec("monai") is not None


@unittest.skipUnless(HAVE_STACK, "needs torch, pandas and scikit-learn")
class NetworkTests(unittest.TestCase):
    def test_forward_shapes_and_cam_layer(self):
        import torch
        from mosaic.imaging import nets
        x = torch.rand(2, 1, 48, 48, 48)
        for name in nets.ARCHITECTURES:
            if "ResNet" in name and not HAVE_MONAI:
                continue
            for multitask in (False, True):
                try:
                    model = nets.build(name, multitask)
                except ValueError:
                    continue
                store = {}
                handle = model.cam_layer.register_forward_hook(lambda m, i, o: store.setdefault("map", o))
                out = model(x)
                handle.remove()
                if multitask:
                    self.assertEqual(tuple(out["sub"].shape), (2, 3))
                    self.assertEqual(tuple(out["bio"].shape), (2, 3))
                else:
                    self.assertEqual(tuple(out.shape), (2, 1))
                self.assertEqual(store["map"].ndim, 5, name)

    def test_deformable_points_stay_in_volume(self):
        import torch
        from mosaic.imaging import nets
        from mosaic.imaging.gradcam import deformable_points
        model = nets.build("Deformable ViT 3D")
        with torch.no_grad():   # push the offsets to their limit: points must still be inside the volume
            for blk in model.encoder.blocks:
                blk.attn.offset_net[-1].weight.fill_(5.0)
        pts = deformable_points(model, torch.rand(1, 1, 48, 48, 48))
        self.assertEqual(pts.shape[1], 3)
        self.assertTrue((pts >= 0).all() and (pts <= 47).all())

    def test_grad_cam_range(self):
        import torch
        from mosaic.imaging import nets
        from mosaic.imaging.gradcam import grad_cam
        cam = grad_cam(nets.build("ViT 3D"), torch.rand(1, 1, 48, 48, 48))
        self.assertEqual(cam.shape, (1, 48, 48, 48))
        self.assertGreaterEqual(cam.min(), 0.0)
        self.assertLessEqual(cam.max(), 1.0 + 1e-6)

    def test_stage2_checkpoint_is_recognised(self):
        import torch
        from mosaic.imaging import nets
        from mosaic.imaging.adapters import load_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small_3d_cnn.pt"
            torch.save(nets.SmallCNN3D().state_dict(), path)
            models, multitask, name, thresholds = load_checkpoint(path)
        self.assertEqual(name, "Small 3D CNN (Stage 2)")   # must match the Stage 2 model card
        self.assertFalse(multitask)
        self.assertIsNone(thresholds)


@unittest.skipUnless(HAVE_STACK, "needs torch, pandas and scikit-learn")
class CrossValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mosaic.imaging.data import PatchCache, load_table
        from mosaic.imaging.synthetic import make_synthetic_dataset
        from mosaic.imaging.train import config_for, cross_validate
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data_dir = make_synthetic_dataset(root / "data")
        cls.table = load_table(cls.data_dir)
        cls.cache = PatchCache(cls.data_dir)
        cls.table = cls.cache.filter_shape(cls.table)
        cls.out = root / "results"
        fast = dict(epochs=2, folds=3, mc_samples=3, num_workers=0, n_bootstrap=50, batch_size=8)
        cls.mal, cls.mal_oof = cross_validate("Small 3D CNN", cls.table, cls.cache, cls.out,
                                              cfg=config_for("Small 3D CNN", **fast), verbose=False)
        cls.mt, cls.mt_oof = cross_validate("Deformable ViT 3D", cls.table, cls.cache, cls.out, multitask=True,
                                            cfg=config_for("Deformable ViT 3D", **{**fast, "epochs": 1}),
                                            verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_case_predicted_once(self):
        self.assertEqual(sorted(self.mal_oof["case_id"]), sorted(self.table["case_id"]))
        self.assertEqual(sorted(self.mt_oof["case_id"]), sorted(self.table["case_id"]))
        labelled = self.mal_oof[self.mal_oof["mask_mal"] == 1]
        self.assertTrue((labelled["fold"] >= 0).all())          # labelled cases: out-of-fold predictions
        self.assertTrue((self.mal_oof.loc[self.mal_oof["mask_mal"] == 0, "fold"] == -1).all())

    def test_folds_are_patient_disjoint(self):
        scored = self.mt_oof[self.mt_oof["fold"] >= 0]
        self.assertTrue((scored.groupby("patient_id")["fold"].nunique() == 1).all())

    def test_results_and_files(self):
        self.assertIn("AUC", self.mal["malignancy"])
        self.assertEqual(self.mal["malignancy"]["n"], int(self.table["mask_mal"].sum()))
        aux = self.mt["aux"]
        self.assertIn("subtype_balanced_accuracy", aux)
        self.assertEqual(aux["EGFR"]["n_pos"] + aux["EGFR"]["n_neg"], int(self.table["mask_egfr_mut"].sum()))
        self.assertTrue((self.mt_oof["uncertainty"] >= 0).all())
        for slug in ("small_3d_cnn_stage_3_cv", "multi_task_deformable_vit_3d_stage_3_cv"):
            for f in (f"cv_{slug}.json", f"oof_{slug}.csv", f"history_{slug}.csv", f"{slug}.pt"):
                self.assertTrue((self.out / f).exists(), f)
        json.loads((self.out / "cv_small_3d_cnn_stage_3_cv.json").read_text(encoding="utf-8"))

    def test_checkpoint_runs_in_the_app(self):
        from mosaic.contracts import CaseInput
        from mosaic.imaging.adapters import TorchMalignancyModel, TorchVirtualBiopsyModel
        row = self.table.iloc[0]
        case = CaseInput(case_id=row["case_id"], patient_id=row["patient_id"],
                         patch_path=str(Path(self.data_dir) / row["patch_rel_path"]))
        mal = TorchMalignancyModel(self.out / "small_3d_cnn_stage_3_cv.pt", mc_samples=6)
        pred = mal.predict(case)
        self.assertEqual(pred.model_name, self.mal["model_name"])
        self.assertAlmostEqual(pred.threshold, sum(self.mal["fold_thresholds"]) / 3, places=3)
        self.assertTrue(0 <= pred.probability <= 1)
        bio = TorchVirtualBiopsyModel(self.out / "multi_task_deformable_vit_3d_stage_3_cv.pt", mc_samples=3)
        vb = bio.predict(case)
        self.assertAlmostEqual(sum(vb.subtype_probs.values()), 1.0, places=3)
        with self.assertRaises(ValueError):
            TorchVirtualBiopsyModel(self.out / "small_3d_cnn_stage_3_cv.pt")

    def test_export_and_model_cards(self):
        from mosaic.agents import BiomarkerAgent, CaseState, ImageAnalysisAgent
        from mosaic.contracts import CaseInput
        from mosaic.imaging.demo import PrecomputedModel
        from mosaic.imaging.train import export_predictions, update_model_cards
        from mosaic.model_cards import ModelCards
        csv_path = self.out / "predictions.csv"
        export_predictions(self.mal_oof, self.mal["model_name"], csv_path, self.mt_oof, self.mt["model_name"])
        cards_path = self.out / "model_cards.json"
        update_model_cards(self.mal, self.mt, cards_path)
        cards = ModelCards.load(cards_path)
        src = PrecomputedModel(csv_path)
        # both views carry the name of the model that produced them, so each is checked against its own card
        self.assertEqual(src.malignancy.name.removeprefix("precomputed:"), cards.get("malignancy").model)
        self.assertEqual(src.biopsy.name.removeprefix("precomputed:"), cards.get("EGFR").model)
        row = self.table[self.table["dataset"] == "NSCLC-Radiogenomics"].iloc[0]
        state = CaseState(case=CaseInput(case_id=row["case_id"], patient_id=row["patient_id"]), clinical={})
        ImageAnalysisAgent(src.malignancy, cards).run(state)
        self.assertIn("reliability", state.findings["malignancy"])
        state.findings["malignancy"]["usable"] = False          # force the biomarker agent to run
        BiomarkerAgent(src.biopsy, cards).run(state)
        heads = state.findings["virtual_biopsy"]["heads"]
        self.assertNotIn("no validation results", heads["EGFR"]["reason"])
        for head in heads.values():                               # values of unusable heads are withheld
            if not head["usable"]:
                self.assertIsNone(head["value"])


if __name__ == "__main__":
    unittest.main()
