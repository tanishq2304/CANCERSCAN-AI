# Breast Cancer Model Analysis Scripts

## Included
- `evaluate_breast_classification.py`: prints per-model classification reports and saves metrics.
- `plot_breast_confusion_matrix.py`: prints and saves per-model confusion matrices.
- `analyze_breast_pooling_layers.py`: hooks pooling modules and saves activation plots/shapes.
- `analyze_breast_hidden_layers.py`: hooks convolutional, linear and pooling modules and saves activation plots/shapes.
- `breast_analysis_common.py`: shared loading, preprocessing, inference and hook helpers.

## Expected test dataset structure
The test dataset must contain actual cancer labels:
```
breast_test/
  BENIGN/
  MALIGNANT/
```
Do NOT use `mammogram/` and `non_mammogram/` validator folders for cancer classification metrics.

## Run from the CancerScan-AI project root
First activate the project's venv and install dependencies if missing:
```
pip install scikit-learn matplotlib pillow
```

Then:
```
python evaluate_breast_classification.py --data ".\PATH_TO_BREAST_TEST"
python plot_breast_confusion_matrix.py --data ".\PATH_TO_BREAST_TEST"
python analyze_breast_pooling_layers.py --data ".\PATH_TO_BREAST_TEST"
python analyze_breast_hidden_layers.py --data ".\PATH_TO_BREAST_TEST"
```

Optional arguments:
- `--model resnet50_ivaf`
- `--model densenet121_multiview`
- `--model focal_densenet`
- `--model-dir ".\saved_models\breast"`
- `--out ".\outputs\breast_model_analysis"`

## Important implementation notes
- Checkpoint filenames and loader keys follow the current project architecture details:
  `breast_resnet50_ivaf_stage3_improved_best.pth` (`r50`),
  `breast_densenet121_multiview_512_best.pth` (`d512`),
  `breast_roi_lesion_classifier_best.pth` (`roi`).
- The two dual-view models are called with the same single image for both view inputs, matching the app's single-image behavior described in the project context. This is not equivalent to having separate CC and MLO mammogram views.
- The scripts assume `load_breast_models()` returns the three model objects under keys `r50`, `d512`, and `roi`, and that the project is importable from its root.
- Validate model input preprocessing against the exact training transforms before interpreting metrics. Current scripts use ImageNet normalization and resize to 224/512/256 respectively, based on the known app pipeline.
- Classification metrics are meaningful only if the test labels are genuine BENIGN/MALIGNANT labels and the test set was not used for training or model selection.
- Hook plots show raw layer activations; they are visual diagnostics, not clinical localization or validated explanations.
