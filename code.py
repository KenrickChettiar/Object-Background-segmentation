import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
import os
from util import load_dataset, store_predictions
from util import visualize
import torchvision.models.segmentation as seg_models

#using GPU
try:
    from google.colab import drive
    drive.mount('/content/drive')
    colabMode = True
    print("Running on Colab - Google Drive mounted")
except ImportError:
    colabMode = False
    print("Running locally - not on Colab")

if colabMode:
    datasetPath = "/content/drive/MyDrive/Challenge"  # Adjust this to your folder path
    sys.path.append(datasetPath)
else:
    datasetPath = "Challenge"

def getModel(device):
    """Load the model"""
    model = seg_models.deeplabv3_mobilenet_v3_large(weights=None)
    
    # Modify output to 1 channel for binary segmentation
    model.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    
    model = model.to(device)
    return model


def calculateIoU(pred, gt):
    """
    Calculate Intersection over Union (IoU) for binary segmentation
    
    Args:
        pred: predictions (binary) - shape (N, H, W)
        gt: ground truth (binary) - shape (N, H, W)
    
    Returns:
        mIoU: mean IoU for both classes (background and object)
    """
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred).float()
    if isinstance(gt, np.ndarray):
        gt = torch.from_numpy(gt).float()
    
    pred = pred.flatten()
    gt = gt.flatten()
    
    # Class 0 (Background)
    intersection0 = ((pred == 0) & (gt == 0)).sum().float()
    union0 = ((pred == 0) | (gt == 0)).sum().float()
    iou0 = intersection0 / (union0 + 1e-8)
    
    # Class 1 (Object)
    intersection1 = ((pred == 1) & (gt == 1)).sum().float()
    union1 = ((pred == 1) | (gt == 1)).sum().float()
    iou1 = intersection1 / (union1 + 1e-8)
    
    # Mean IoU
    mIoU = (iou0 + iou1) / 2.0
    
    return mIoU.item(), iou0.item(), iou1.item()


if __name__ == "__main__":
    # Set device (GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load training data
    print("Loading training data...")
    trainPath = os.path.join(datasetPath, "dataset/train")
    imagesTrain, scribbleTrain, gtTrain, fnamesTrain, palette = load_dataset(
        trainPath, "images", "scribbles", "ground_truth"
    )
    
    # Create model
    print("Loading DeepLabv3 pretrained model...")
    model = getModel(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    lossFn = nn.BCEWithLogitsLoss()  # For binary segmentation
    
    # Convert to torch tensors and normalize images
    imagesTensor = torch.from_numpy(imagesTrain).float().permute(0, 3, 1, 2) / 255.0
    gtTensor = torch.from_numpy(gtTrain).float().unsqueeze(1)
    
    dataset = TensorDataset(imagesTensor, gtTensor)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Train
    print("Training...")
    model.train()
    for epoch in range(20):
        totalLoss = 0
        for imgBatch, gtBatch in dataloader:
            imgBatch = imgBatch.to(device)
            gtBatch = gtBatch.to(device)
            
            # Forward pass
            output = model(imgBatch)          
            pred = output['out']
            
            loss = lossFn(pred, gtBatch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            totalLoss += loss.item()
        
        avgLoss = totalLoss / len(dataloader)
        
        # calculating the MIOU
        with torch.no_grad():
            allEpochPreds = []
            batchSize = 4
            for i in range(0, imagesTensor.shape[0], batchSize):
                batch = imagesTensor[i:i+batchSize].to(device)
                output = model(batch)
                batchPred = output['out'].squeeze(1).cpu().numpy()
                allEpochPreds.append(batchPred)
            
            trainPred = np.concatenate(allEpochPreds, axis=0)
            trainPredBinary = (trainPred > 0.5).astype(np.uint8)
            gtBinary = gtTrain.astype(np.uint8)
            
            mIoU, iouBg, iouObj = calculateIoU(trainPredBinary, gtBinary)
            torch.cuda.empty_cache()  # Clear GPU memory
        
        print(f"Epoch {epoch+1}/20, Loss: {avgLoss:.4f}, mIoU: {mIoU:.4f}, IoU_BG: {iouBg:.4f}, IoU_OBJ: {iouObj:.4f}")
    
    # Predictions on the training data
    print("Predicting on training set...")
    model.eval()
    allPreds = []
    
    with torch.no_grad():
        # Processing in batches due to limited resources
        batchSize = 4
        for i in range(0, imagesTensor.shape[0], batchSize):
            batch = imagesTensor[i:i+batchSize].to(device)
            output = model(batch)
            batchPred = output['out'].squeeze(1).cpu().numpy()
            allPreds.append(batchPred)
        
        predTrain = np.concatenate(allPreds, axis=0)
        predTrain = (predTrain > 0.5).astype(np.uint8) * 255
        
        # Calculate final training mIoU
        predTrainBinary = predTrain // 255
        gtTrainBinary = gtTrain.astype(np.uint8)
        finalMiou, finalIouBg, finalIouObj = calculateIoU(predTrainBinary, gtTrainBinary)
        print(f"\nFinal Training mIoU: {finalMiou:.4f}, IoU_BG: {finalIouBg:.4f}, IoU_OBJ: {finalIouObj:.4f}\n")
        torch.cuda.empty_cache()  # Clear GPU memory      
    
    store_predictions(predTrain, trainPath, "deeplabv3_predictions", fnamesTrain, palette)
    
    # Visualize
    visIndex = np.random.randint(imagesTrain.shape[0])
    visualize(
        imagesTrain[visIndex], scribbleTrain[visIndex],
        gtTrain[visIndex], predTrain[visIndex]
    )
    
    # Load and predict on test set
    print("Loading test data...")
    testPath = os.path.join(datasetPath, "dataset/test1")
    imagesTest, scribbleTest, fnamesTest = load_dataset(
        testPath, "images", "scribbles"
    )
    
    print("Predicting on test set...")
    with torch.no_grad():
        imagesTestTensor = torch.from_numpy(imagesTest).float().permute(0, 3, 1, 2) / 255.0
        
        # Process in batches to avoid memory issues
        allTestPreds = []
        batchSize = 4
        for i in range(0, imagesTestTensor.shape[0], batchSize):
            batch = imagesTestTensor[i:i+batchSize].to(device)
            output = model(batch)
            batchPred = output['out'].squeeze(1).cpu().numpy()
            allTestPreds.append(batchPred)
        
        predTest = np.concatenate(allTestPreds, axis=0)
        predTest = (predTest > 0.5).astype(np.uint8) * 255
        torch.cuda.empty_cache()  # Clear GPU memory
    
    store_predictions(predTest, testPath, "deeplabv3_predictions", fnamesTest, palette)
    
    print("Done!")
