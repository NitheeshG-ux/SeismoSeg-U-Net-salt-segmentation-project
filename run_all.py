"""
Master End-to-End Orchestrator for SeismoSeg.
Executes the full machine learning lifecycle sequentially:
  1. Dataset synthesis & stratified splits verification
  2. Model training and checkpoint saving
  3. Independent test set evaluation & publication plot generation
  4. Full automated test suite verification
  5. Application launch
"""

import sys
import os
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

def main():
    parser = argparse.ArgumentParser(description="SeismoSeg Master Pipeline Orchestrator")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training and use existing checkpoint")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--launch-app", action="store_true", help="Launch web UI dashboard upon pipeline completion")
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"  SEISMOSEG: DEEP LEARNING FRAMEWORK FOR SALT DEPOSIT DETECTION")
    print(f"  Department of Computer Science & Engineering - Final Year Project")
    print(f"{'='*70}\n")

    # Step 1: Dataset Check
    from src.download_kaggle import check_existing_dataset
    from src.generator import generate_full_dataset
    from src.dataset import prepare_splits

    if not check_existing_dataset():
        print("[Step 1/4] Generating geophysically authentic seismic dataset...")
        generate_full_dataset(num_samples=600)
    else:
        print("[Step 1/4] Verified existing raw seismic dataset.")

    prepare_splits()

    # Step 2: Training
    if not args.skip_train:
        print(f"\n[Step 2/4] Executing U-Net Model Training ({args.epochs} epochs)...")
        from src.train import run_training
        run_training(epochs=args.epochs, batch_size=args.batch_size, base_filters=16, target_size=(64, 64))
    else:
        print("\n[Step 2/4] Skipping model training (--skip-train specified).")

    # Step 3: Evaluation
    print("\n[Step 3/4] Running Independent Test Set Evaluation & Generating Figures...")
    from src.evaluate import evaluate_test_set
    metrics = evaluate_test_set()

    # Step 4: Verification Tests
    print("\n[Step 4/4] Executing Automated Unit & Integration Tests...")
    import unittest
    from tests.test_all import TestSeismoSegPipeline
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSeismoSegPipeline)
    runner = unittest.TextTestRunner(verbosity=1)
    res = runner.run(suite)

    if not res.wasSuccessful():
        print("[Warning] One or more unit tests failed.")
    else:
        print("\nAll automated tests PASSED successfully!")

    print(f"\n{'='*70}")
    print(f"  PIPELINE EXECUTION COMPLETE")
    print(f"  - Test Set IoU: {metrics['iou']*100:.2f}%")
    print(f"  - Test Set Dice: {metrics['dice']*100:.2f}%")
    print(f"  - Test Set Pixel Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  - ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  - Report Artifacts: {PROJECT_ROOT / 'reports'}")
    print(f"{'='*70}\n")

    if args.launch_app:
        from run_app import main as start_server
        start_server()

if __name__ == "__main__":
    main()
