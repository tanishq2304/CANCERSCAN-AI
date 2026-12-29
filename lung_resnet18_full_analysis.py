from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from PIL import Image

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "saved_models" / "lung" / "resnet18_224_best.pth"
TEST_DIR = ROOT / "lung_xray_224" / "lung_xray_clean_512" / "test"
OUT = ROOT / "outputs" / "lung_resnet18_224_analysis"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["Cancer", "NORMAL"]

class ResizeWithPadding:
    def __call__(self, image):
        image = image.convert("RGB")
        image.thumbnail((200, 200), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (224, 224), (0, 0, 0))
        canvas.paste(image, ((224-image.width)//2, (224-image.height)//2))
        return canvas

transform = transforms.Compose([
    ResizeWithPadding(),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
])

def load_model():
    if not CHECKPOINT.is_file(): raise FileNotFoundError(CHECKPOINT)
    if not TEST_DIR.is_dir(): raise FileNotFoundError(TEST_DIR)
    try:
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    except TypeError:
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    if isinstance(ckpt, dict):
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt.get("model", ckpt)))
        saved_classes = ckpt.get("classes", ckpt.get("class_names"))
    else:
        state, saved_classes = ckpt, None
    if not isinstance(state, dict): raise TypeError("No valid state_dict in checkpoint.")
    state = {(k[7:] if k.startswith("module.") else k):v for k,v in state.items()}
    ds = datasets.ImageFolder(TEST_DIR, transform=transform)
    if ds.classes != CLASSES: raise ValueError(f"Expected {CLASSES}, found {ds.classes}")
    if saved_classes is not None and list(saved_classes) != ds.classes:
        raise ValueError(f"Checkpoint classes {list(saved_classes)} != dataset classes {ds.classes}")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    return model, ds, loader

def architecture_image():
    labels = [
        ("Input","224 × 224"),("Conv1 + BN + ReLU","64 × 112 × 112"),
        ("MaxPool","64 × 56 × 56"),("Layer 1","2 residual blocks\n64 channels"),
        ("Layer 2","2 residual blocks\n128 channels"),("Layer 3","2 residual blocks\n256 channels"),
        ("Layer 4","2 residual blocks\n512 channels"),("Adaptive AvgPool","512 × 1 × 1"),
        ("Flatten + FC","2 outputs"),("Prediction","Cancer / NORMAL")
    ]
    fig, ax = plt.subplots(figsize=(16,5))
    ax.set_xlim(0,16); ax.set_ylim(0,5); ax.axis("off")
    xs = np.linspace(.9,15.1,len(labels))
    for i, (name, detail) in enumerate(labels):
        ax.text(xs[i],2.7,f"{name}\n\n{detail}",ha="center",va="center",fontsize=8,
                bbox=dict(boxstyle="round,pad=.5",fc="white",ec="black"))
        if i < len(labels)-1:
            ax.annotate("",(xs[i+1]-.55,2.7),(xs[i]+.55,2.7),arrowprops=dict(arrowstyle="->"))
    ax.text(8,4.4,"ResNet18 Lung X-ray Classifier – 224 × 224",ha="center",fontsize=14,weight="bold")
    fig.tight_layout(); fig.savefig(OUT/"resnet18_architecture.png",dpi=220); plt.close(fig)

def capture_activations(model, image):
    saved, handles = {}, []
    for name in ["layer1","layer2","layer3","layer4","avgpool"]:
        module = getattr(model,name)
        handles.append(module.register_forward_hook(
            lambda m, inp, out, n=name: saved.__setitem__(n,out.detach().cpu())
        ))
    try:
        with torch.inference_mode(): model(image.unsqueeze(0).to(DEVICE))
    finally:
        for h in handles: h.remove()
    return saved

def save_layer_images(saved):
    names=["layer1","layer2","layer3","layer4"]
    fig, axes=plt.subplots(4,8,figsize=(16,9))
    for r,name in enumerate(names):
        tensor=saved[name][0]
        for c in range(8):
            ax=axes[r,c]; ax.axis("off")
            if c < tensor.shape[0]:
                ax.imshow(tensor[c].numpy(),cmap="viridis")
                if r==0: ax.set_title(f"Channel {c}",fontsize=8)
        axes[r,0].set_ylabel(f"{name}\n{tuple(tensor.shape)}",rotation=0,labelpad=65,va="center")
    fig.suptitle("ResNet18 Hidden Layer Feature Maps – First Test Image",fontsize=14)
    fig.tight_layout(rect=[.04,0,1,.95])
    fig.savefig(OUT/"hidden_layer_feature_maps.png",dpi=220); plt.close(fig)

    pooled=saved["avgpool"][0].flatten().numpy()
    fig, axes=plt.subplots(2,1,figsize=(14,7))
    axes[0].bar(np.arange(len(pooled)),pooled,width=1)
    axes[0].set_title("Adaptive Average Pooling Output – 512 Features")
    axes[0].set_xlabel("Feature index"); axes[0].set_ylabel("Feature value")
    axes[1].imshow(pooled.reshape(1,-1),aspect="auto",cmap="viridis")
    axes[1].set_title("Pooling Output Heatmap"); axes[1].set_xlabel("Feature index"); axes[1].set_yticks([])
    fig.tight_layout(); fig.savefig(OUT/"pooling_layer_output.png",dpi=220); plt.close(fig)
    np.savetxt(OUT/"pooling_layer_values.csv",pooled,delimiter=",",header="feature_value",comments="")
    dimensions="\n".join(f"{k}: {tuple(v.shape)}" for k,v in saved.items())
    (OUT/"layer_dimensions.txt").write_text(
        "Captured activations for one 224x224 test image\n"+dimensions+
        f"\nFlattened avgpool: {pooled.shape}\n",encoding="utf-8")

def evaluate(model, ds, loader):
    actual=[]; predicted=[]; cancer_probs=[]
    with torch.inference_mode():
        for x,y in loader:
            probs=torch.softmax(model(x.to(DEVICE)),dim=1)
            actual.extend(y.tolist())
            predicted.extend(probs.argmax(1).cpu().tolist())
            cancer_probs.extend(probs[:,0].cpu().tolist())
    cm=confusion_matrix(actual,predicted,labels=[0,1])
    report=classification_report(actual,predicted,labels=[0,1],target_names=CLASSES,digits=4,zero_division=0)
    accuracy=accuracy_score(actual,predicted)
    try: auc=roc_auc_score((np.array(actual)==0).astype(int),cancer_probs)
    except ValueError: auc=None

    print("\n"+"="*65)
    print("LUNG CANCER CLASSIFICATION REPORT – RESNET18 224x224")
    print("="*65)
    print("Checkpoint:",CHECKPOINT)
    print("Device:",DEVICE)
    print("Test images:",len(ds))
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("ROC-AUC:",f"{auc:.4f}" if auc is not None else "Unavailable")
    print("\nCLASSIFICATION REPORT\n",report)
    print("CONFUSION MATRIX (rows actual [Cancer,NORMAL]; columns predicted)")
    print(cm)
    print("\nCancer-positive counts: TP =",int(cm[0,0]),"FN =",int(cm[0,1]),
          "FP =",int(cm[1,0]),"TN =",int(cm[1,1]))

    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(cm,cmap="Blues"); fig.colorbar(im,ax=ax)
    ax.set_xticks([0,1],CLASSES); ax.set_yticks([0,1],CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("ResNet18 Lung Cancer Confusion Matrix")
    for r in range(2):
        for c in range(2): ax.text(c,r,str(cm[r,c]),ha="center",va="center",fontsize=14)
    fig.tight_layout(); fig.savefig(OUT/"confusion_matrix.png",dpi=220); plt.close(fig)

    (OUT/"classification_report.txt").write_text(
        f"Checkpoint: {CHECKPOINT}\nTest images: {len(ds)}\nAccuracy: {accuracy:.4f}\nROC-AUC: {auc}\n\n{report}\nConfusion matrix:\n{cm}\n",
        encoding="utf-8")
    np.savetxt(OUT/"confusion_matrix.csv",cm,delimiter=",",fmt="%d")
    (OUT/"evaluation_metrics.json").write_text(json.dumps({
        "checkpoint":str(CHECKPOINT),"test_images":len(ds),"classes":CLASSES,
        "accuracy":float(accuracy),"roc_auc":float(auc) if auc is not None else None,
        "confusion_matrix":cm.tolist()
    },indent=4),encoding="utf-8")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    print("Loading model and test data...")
    model,ds,loader=load_model()
    print("Class mapping:",ds.class_to_idx)
    print("Test images:",len(ds))
    if len(ds)!=876: print("WARNING: Expected 876 images from your folder listing.")
    activations=capture_activations(model,ds[0][0])
    architecture_image()
    save_layer_images(activations)
    evaluate(model,ds,loader)
    print("\nSaved all outputs in:",OUT)
    print("Images: resnet18_architecture.png, hidden_layer_feature_maps.png, pooling_layer_output.png, confusion_matrix.png")
    print("Reports: classification_report.txt, confusion_matrix.csv, evaluation_metrics.json, layer_dimensions.txt, pooling_layer_values.csv")

if __name__=="__main__":
    main()
