"""
TEMPLATE ONLY: rename this file to breast_model_adapter.py after implementing it.

Use the exact model classes, preprocessing, class mapping, multiview construction,
ROI input construction, and ensemble inference code from your CancerScan AI project.
Do not guess or substitute torchvision models for custom IVAF/multiview networks.
"""

def load_breast_models(checkpoints, device):
    """
    Return:
      {
        "resnet50_ivaf": model_loaded_with_checkpoints["resnet50_ivaf"],
        "densenet121_multiview": model_loaded_with_checkpoints["densenet121_multiview"],
        "roi_lesion_classifier": model_loaded_with_checkpoints["roi_lesion_classifier"]
      }
    Each model must be in eval mode.
    """
    raise NotImplementedError("Import and instantiate the actual trained model classes.")

def get_visualization_input():
    """Return a representative preprocessed breast image tensor [C,H,W]."""
    raise NotImplementedError("Use the exact breast training preprocessing.")

def load_breast_ensemble(checkpoints, device):
    """
    Return an object exposing:
      predict_proba(inputs, device=device) -> tensor/array [batch,2]
    Must reproduce the exact ensemble inference used by your application.
    """
    raise NotImplementedError("Connect the actual ensemble inference pipeline.")

def get_breast_test_loader():
    """
    Return a DataLoader for the real breast cancer classification test split.
    Each batch: {"inputs": model_inputs, "labels": integer tensor}
    Labels must be 0=Benign, 1=Malignant.
    Do not use breast image-validator datasets here.
    """
    raise NotImplementedError("Connect the real breast cancer test dataset and transforms.")
