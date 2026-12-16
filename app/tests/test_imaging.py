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
                    model = nets.build(name, multitask, pretrained=False)   # no weight download in tests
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

    @unittest.skipUnless(HAVE_MONAI, "needs monai")
    def test_resnet_variants(self):
        import torch
        from mosaic.imaging import nets
        cs = nets.build("ResNet-10 3D, cross-stitch", multitask=True)
        shares = cs.stitch_weights()
        self.assertEqual(list(shares), list(nets.RESNET_STAGES))
        self.assertAlmostEqual(shares["layer1"][0], 0.1, places=5)        # starts close to two separate columns
        ms = nets.build("ResNet-10 3D, multi-scale heads", multitask=True)
        self.assertEqual(ms.encoder(torch.rand(1, 1, 48, 48, 48)).shape[1], 128 + 256 + 512)
        mlp = nets.build("ResNet-10 3D, MLP heads", multitask=True)
        self.assertIsInstance(mlp.head_mal, torch.nn.Sequential)

    @unittest.skipUnless(HAVE_MONAI, "needs monai")
    def test_medicalnet_weights_are_loaded(self):
        from unittest import mock
        import torch
        from mosaic.imaging import nets
        source = nets.medicalnet_resnet10(load_weights=False)
        fake = {f"module.{k}": v.clone() + 1.0 for k, v in source.state_dict().items()}   # as in the checkpoint
        with mock.patch("monai.networks.nets.resnet.get_pretrained_resnet_medicalnet", return_value=fake):
            net = nets.medicalnet_resnet10(load_weights=True)
        self.assertTrue(torch.equal(net.conv1.weight, fake["module.conv1.weight"]))
        with mock.patch("monai.networks.nets.resnet.get_pretrained_resnet_medicalnet", return_value={}):
            with self.assertRaises(RuntimeError):                 # weights that do not fit must not pass silently
                nets.medicalnet_resnet10(load_weights=True)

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
class LabelAndGeometryTests(unittest.TestCase):
    def test_label_rules(self):
        import numpy as np
        import pandas as pd
        from mosaic.imaging.data import malignancy_label
        r = pd.Series([1.0, 2.5, 3.0, 3.5, 5.0, np.nan])
        np.testing.assert_array_equal(malignancy_label(r, "pessimistic"), [0, 0, 1, 1, 1, np.nan])
        np.testing.assert_array_equal(malignancy_label(r, "exclude3"), [0, 0, np.nan, 1, 1, np.nan])
        with self.assertRaises(ValueError):
            malignancy_label(r, "optimistic")

    def test_lesion_box_in_crop(self):
        import pandas as pd
        from mosaic.imaging.geometry import lesion_box_in_crop
        box = lesion_box_in_crop(pd.DataFrame({"bbox_z_mm": [10.0, 80.0], "bbox_y_mm": [4.0, 80.0],
                                               "bbox_x_mm": [6.0, 80.0]}))
        self.assertEqual(box[0].tolist(), [[19, 29], [22, 26], [21, 27]])    # centred in the 48^3 crop
        self.assertEqual(box[1].tolist(), [[0, 48]] * 3)                      # larger than the crop: clipped

    def test_rating3_summary(self):
        import numpy as np
        import pandas as pd
        from mosaic.imaging.label_check import rating3_summary
        ratings = np.array([1, 2, 2.5, 3, 3, 3, 3.5, 4, 5, 1.5, 3, 4.5])
        ids = [f"LIDC-IDRI-{i:04d}_nodule0" for i in range(len(ratings))]
        p = np.where(ratings > 3, 0.8, 0.3) + np.linspace(0, 0.01, len(ratings))   # rating 3 looks benign
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"dataset": "LIDC-IDRI", "malignancy_median": ratings,           # some paths carry the folder
                          "patch_file": [("LIDC_patches/" if i % 2 else "") + f"{c}.npz" for i, c in enumerate(ids)]}
                         ).to_csv(Path(tmp) / "master_metadata_s3.csv", index=False)
            pd.DataFrame({"case_id": ids, "patient_id": [c.split("_")[0] for c in ids], "dataset": "LIDC-IDRI",
                          "p_malignant": p}).to_csv(Path(tmp) / "oof_resnet_10_3d_stage_3_cv.csv", index=False)
            s = rating3_summary(tmp, "resnet_10_3d")
        self.assertEqual(s["n_clear"], 8)
        self.assertEqual(s["auc_clear"], 1.0)
        self.assertEqual(s["auc_malignant_vs_3"], 1.0)
        self.assertLess(s["mean_p"]["=3"], s["mean_p"][">3"])


@unittest.skipUnless(HAVE_STACK, "needs torch, pandas and scikit-learn")
class TaskSubsetTests(unittest.TestCase):
    """Same network, trained on some heads only: the single-task baselines of the multi-task comparison."""

    @classmethod
    def setUpClass(cls):
        from mosaic.imaging.data import PatchCache, load_table
        from mosaic.imaging.synthetic import make_synthetic_dataset
        from mosaic.imaging.train import config_for, cross_validate
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        data_dir = make_synthetic_dataset(root / "data", n_lidc=30, n_nsclc=18)
        cls.cache = PatchCache(data_dir)
        cls.table = cls.cache.filter_shape(load_table(data_dir))
        cls.out = root / "results"
        cfg = config_for("ViT 3D", epochs=1, folds=3, mc_samples=2, num_workers=0, n_bootstrap=20, batch_size=8)
        cls.attr, cls.attr_oof = cross_validate("ViT 3D", cls.table, cls.cache, cls.out, multitask=True, cfg=cfg,
                                                verbose=False, tasks=["attr"])
        cls.mol, _ = cross_validate("ViT 3D", cls.table, cls.cache, cls.out, multitask=True, cfg=cfg,
                                    verbose=False, tasks=("bio", "sub"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_only_trained_tasks_are_scored(self):
        self.assertEqual(self.attr["model_name"], "ViT 3D [attributes only] (Stage 3 CV)")
        self.assertNotIn("malignancy", self.attr)                      # the untrained head is not reported
        self.assertEqual(set(self.attr["aux"]), {"attribute_MAE"})
        self.assertEqual(self.mol["tasks"], ["sub", "bio"])
        self.assertNotIn("attribute_MAE", self.mol["aux"])
        self.assertIn("EGFR", self.mol["aux"])
        self.assertEqual(self.attr["label_rule"], "pessimistic")
        self.assertTrue(self.attr_oof["p_malignant"].isna().all())                # untrained head: not exported
        self.assertFalse(any(c.startswith(("sub_", "bio_")) for c in self.attr_oof.columns))

    def test_training_data_and_early_stopping(self):
        import pandas as pd
        from mosaic.imaging.train import slugify
        lidc = self.table[self.table["dataset"] == "LIDC-IDRI"]
        self.assertEqual(self.attr["n_cases"], len(lidc))                # attribute labels exist only in LIDC
        hist = pd.read_csv(self.out / f"history_{slugify(self.attr['model_name'])}.csv")
        self.assertIn("val_loss", hist.columns)                          # no malignancy AUC to stop on

    def test_app_refuses_untrained_heads(self):
        from mosaic.imaging.adapters import TorchMalignancyModel, TorchVirtualBiopsyModel
        from mosaic.imaging.train import slugify
        with self.assertRaises(ValueError):
            TorchMalignancyModel(self.out / f"{slugify(self.attr['model_name'])}.pt", device="cpu")
        with self.assertRaises(ValueError):
            TorchVirtualBiopsyModel(self.out / f"{slugify(self.attr['model_name'])}.pt", device="cpu")
        TorchVirtualBiopsyModel(self.out / f"{slugify(self.mol['model_name'])}.pt", device="cpu")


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

    def test_same_folds_for_every_model(self):
        # single-task and multi-task models put each patient in the same fold (paired comparisons)
        a = self.mal_oof[self.mal_oof["fold"] >= 0].set_index("case_id")["fold"]
        b = self.mt_oof[self.mt_oof["fold"] >= 0].set_index("case_id")["fold"]
        self.assertGreater(len(a), 0)
        self.assertTrue((a == b.loc[a.index]).all())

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
