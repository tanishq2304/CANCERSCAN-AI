"""Train a binary mammogram image-type validator.

Expected folders:
 data/breast_validator/{train,val,test}/{non_mammogram,mammogram}/image files
The mammogram class should contain genuine mammograms from a permitted dataset.
The non_mammogram class should include diverse negatives, especially chest X-rays,
other medical images, screenshots/documents, and natural photographs.
"""
from pathlib import Path
import argparse, copy, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score

MEAN, STD = [0.5], [0.25]
CLASSES = ["non_mammogram", "mammogram"]

def make_model():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    old = m.conv1
    m.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                        stride=old.stride, padding=old.padding, bias=False)
    with torch.no_grad():
        m.conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/breast_validator')
    ap.add_argument('--output', default='saved_models/breast_image_validator.pth')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--image-size', type=int, default=512)
    args = ap.parse_args()
    root=Path(args.data)
    train_tf=transforms.Compose([transforms.Grayscale(1), transforms.Resize((args.image_size,args.image_size)),
        transforms.RandomRotation(5), transforms.ToTensor(), transforms.Normalize(MEAN,STD)])
    eval_tf=transforms.Compose([transforms.Grayscale(1), transforms.Resize((args.image_size,args.image_size)),
        transforms.ToTensor(), transforms.Normalize(MEAN,STD)])
    sets={s:datasets.ImageFolder(root/s, transform=(train_tf if s=='train' else eval_tf)) for s in ['train','val','test']}
    for s,d in sets.items():
        if d.classes != CLASSES: raise ValueError(f'{s} classes are {d.classes}; expected {CLASSES}')
        if len(d)==0: raise ValueError(f'{s} split is empty')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaders={s:DataLoader(d,batch_size=args.batch_size,shuffle=(s=='train'),num_workers=0,
                          pin_memory=(device.type=='cuda')) for s,d in sets.items()}
    # Inverse-frequency weights help if classes are not perfectly balanced.
    counts=torch.bincount(torch.tensor(sets['train'].targets), minlength=2).float()
    weights=(counts.sum()/(2*counts)).to(device)
    model=make_model().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    best=-1; best_state=None
    for epoch in range(args.epochs):
        model.train(); total=correct=loss_sum=0
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
            loss_sum += loss.item()*y.size(0); correct += (logits.argmax(1)==y).sum().item(); total += y.size(0)
        model.eval(); ys=[]; ps=[]
        with torch.inference_mode():
            for x,y in loaders['val']:
                p=model(x.to(device)).argmax(1).cpu(); ys.extend(y.tolist()); ps.extend(p.tolist())
        score=balanced_accuracy_score(ys,ps)
        print(f'Epoch {epoch+1}/{args.epochs} train_loss={loss_sum/total:.4f} train_acc={correct/total:.4f} val_bal_acc={score:.4f}')
        if score>best: best=score; best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); model.eval()
    ys=[]; probs=[]
    with torch.inference_mode():
        for x,y in loaders['test']:
            probs.extend(torch.softmax(model(x.to(device)),1)[:,1].cpu().tolist()); ys.extend(y.tolist())
    # Choose threshold on validation set for balanced accuracy; no test-set tuning.
    val_y=[]; val_p=[]
    with torch.inference_mode():
        for x,y in loaders['val']:
            val_p.extend(torch.softmax(model(x.to(device)),1)[:,1].cpu().tolist()); val_y.extend(y.tolist())
    candidates=[i/100 for i in range(50,100)]
    threshold=max(candidates,key=lambda t: balanced_accuracy_score(val_y,[int(p>=t) for p in val_p]))
    pred=[int(p>=threshold) for p in probs]
    print('Test threshold:',threshold)
    print(classification_report(ys,pred,target_names=CLASSES,digits=4))
    print('Confusion matrix:\n',confusion_matrix(ys,pred))
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model_state_dict':model.state_dict(),'class_names':CLASSES,'image_size':args.image_size,
        'mean':MEAN,'std':STD,'accept_threshold':threshold,'validation_balanced_accuracy':best},out)
    print('Saved:',out)
if __name__=='__main__': main()
