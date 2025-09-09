import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import cv2
from PIL import Image
import os
import json
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

# ============= GLOBAL CONFIGURATION =============
class GlobalConfig:
    """Global configuration for dynamic model adaptation"""
    
    # Device configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data settings
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    # Training settings
    EPOCHS = 50
    LEARNING_RATE = 0.001
    EARLY_STOPPING_PATIENCE = 10
    
    # Model settings
    MODEL_TYPE = 'cnn'  # 'cnn', 'svm', 'knn'
    CNN_ARCHITECTURE = 'resnet50'  # 'resnet50', 'vgg16', 'densenet121', 'custom'
    PRETRAINED = True
    FREEZE_BACKBONE = False
    
    # Dataset settings
    NUM_CLASSES = None  # Will be set dynamically
    CLASS_NAMES = None  # Will be set dynamically
    DATA_PATH = './data'
    
    # Preprocessing
    AUGMENTATION = True
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    
    @classmethod
    def update(cls, **kwargs):
        """Dynamically update configuration"""
        for key, value in kwargs.items():
            if hasattr(cls, key):
                setattr(cls, key, value)

# ============= DATA HANDLING =============
class FlexibleSkinDataset(Dataset):
    """Flexible dataset that can handle various classification scenarios"""
    
    def __init__(self, data_path: str, mode: str = 'train', 
                 classification_type: Optional[str] = 'binary',
                 transform=None, unsupervised: bool = False):
        """
        Args:
            data_path: Path to dataset
            mode: 'train', 'val', or 'test'
            classification_type: 'binary', 'multiclass', or None for unsupervised
            transform: Image transformations
            unsupervised: If True, returns images without labels
        """
        self.data_path = data_path
        self.mode = mode
        self.classification_type = classification_type
        self.transform = transform
        self.unsupervised = unsupervised
        
        self.images = []
        self.labels = []
        self.class_to_idx = {}
        
        self._load_data()
        
    def _load_data(self):
        """Load data dynamically based on directory structure"""
        mode_path = os.path.join(self.data_path, self.mode)
        
        if self.unsupervised:
            # Load all images without labels
            for root, _, files in os.walk(mode_path):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(root, file))
                        self.labels.append(-1)  # No label
        else:
            # Load images with class labels from folder structure
            classes = sorted([d for d in os.listdir(mode_path) 
                            if os.path.isdir(os.path.join(mode_path, d))])
            
            if self.classification_type == 'binary' and len(classes) > 2:
                # Group classes into benign/malignant for binary classification
                #todo: Create a more expandable classification (not only "cancer-notcancer", nevus type etc)
                benign_keywords = ['benign', 'nevus', 'normal']
                malignant_keywords = ['malignant', 'melanoma', 'cancer']
                
                self.class_to_idx = {'benign': 0, 'malignant': 1}
                
                for class_name in classes:
                    class_path = os.path.join(mode_path, class_name)
                    label = 0 if any(k in class_name.lower() for k in benign_keywords) else 1
                    
                    for img_name in os.listdir(class_path):
                        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                            self.images.append(os.path.join(class_path, img_name))
                            self.labels.append(label)
            else:
                # Multiclass classification
                self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
                
                for class_name in classes:
                    class_path = os.path.join(mode_path, class_name)
                    label = self.class_to_idx[class_name]
                    
                    for img_name in os.listdir(class_path):
                        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                            self.images.append(os.path.join(class_path, img_name))
                            self.labels.append(label)
        
        # Update global config
        if not self.unsupervised:
            GlobalConfig.NUM_CLASSES = len(self.class_to_idx)
            GlobalConfig.CLASS_NAMES = list(self.class_to_idx.keys())
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        if self.unsupervised:
            return image, img_path
        
        label = self.labels[idx]
        return image, label

# ============= PREPROCESSING =============
class PreprocessingPipeline:
    """Advanced preprocessing with hair removal and segmentation"""
    
    @staticmethod
    def remove_hair(image: np.ndarray) -> np.ndarray:
        """Remove hair artifacts using morphological operations"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        
        ret, thresh = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
        inpaint = cv2.inpaint(image, thresh, 1, cv2.INPAINT_TELEA)
        
        return inpaint
    
    @staticmethod
    def segment_lesion(image: np.ndarray) -> np.ndarray:
        """Segment skin lesion using Otsu's method"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Apply mask to original image
        result = cv2.bitwise_and(image, image, mask=mask)
        return result

def get_transforms(mode: str = 'train', preprocess_advanced: bool = False):
    """Get appropriate transforms for different modes"""
    
    if preprocess_advanced:
        # Advanced preprocessing with hair removal and segmentation
        class AdvancedTransform:
            def __call__(self, img):
                img_np = np.array(img)
                img_np = PreprocessingPipeline.remove_hair(img_np)
                img_np = PreprocessingPipeline.segment_lesion(img_np)
                return Image.fromarray(img_np)
        
        base_transform = [AdvancedTransform()]
    else:
        base_transform = []
    
    if mode == 'train' and GlobalConfig.AUGMENTATION:
        transform = transforms.Compose(base_transform + [
            transforms.Resize((GlobalConfig.IMAGE_SIZE, GlobalConfig.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(GlobalConfig.NORMALIZE_MEAN, GlobalConfig.NORMALIZE_STD)
        ])
    else:
        transform = transforms.Compose(base_transform + [
            transforms.Resize((GlobalConfig.IMAGE_SIZE, GlobalConfig.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(GlobalConfig.NORMALIZE_MEAN, GlobalConfig.NORMALIZE_STD)
        ])
    
    return transform

# ============= MODEL ARCHITECTURES =============
class CustomCNN(nn.Module):
    """Custom CNN architecture as described in the paper"""
    
    def __init__(self, num_classes: int):
        super(CustomCNN, self).__init__()
        
        #todo: Break down the layers
        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 28 * 28, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class ModelFactory:
    """Factory for creating different model architectures"""
    
    @staticmethod
    def create_cnn_model(architecture: str, num_classes: int, pretrained: bool = True):
        """Create CNN model based on architecture choice"""
        
        if architecture == 'custom':
            return CustomCNN(num_classes)
        
        elif architecture == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
            
        elif architecture == 'vgg16':
            model = models.vgg16(pretrained=pretrained)
            num_features = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(num_features, num_classes)
            
        elif architecture == 'densenet121':
            model = models.densenet121(pretrained=pretrained)
            num_features = model.classifier.in_features
            model.classifier = nn.Linear(num_features, num_classes)
            
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        return model
    
    @staticmethod
    def create_traditional_model(model_type: str, **kwargs):
        """Create traditional ML models (SVM, KNN)"""
        
        if model_type == 'svm':
            return SVC(kernel=kwargs.get('kernel', 'rbf'),
                      C=kwargs.get('C', 1.0),
                      probability=True)
        
        elif model_type == 'knn':
            return KNeighborsClassifier(n_neighbors=kwargs.get('n_neighbors', 5),
                                       weights=kwargs.get('weights', 'uniform'))
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")

# ============= TRAINING AND EVALUATION =============
class Trainer:
    """Unified trainer for all model types"""
    
    def __init__(self, model, model_type: str = 'cnn'):
        self.model = model
        self.model_type = model_type
        self.device = GlobalConfig.DEVICE
        
        if model_type == 'cnn':
            self.model = self.model.to(self.device)
            self.criterion = nn.CrossEntropyLoss()
            self.optimizer = optim.Adam(self.model.parameters(), lr=GlobalConfig.LEARNING_RATE)
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', patience=5, factor=0.5
            )
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def train_epoch_cnn(self, dataloader):
        """Train CNN for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_cnn(self, dataloader):
        """Validate CNN model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        
        # Calculate additional metrics
        precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        
        return epoch_loss, epoch_acc, precision, recall, f1
    
    def train_traditional_model(self, X_train, y_train, X_val=None, y_val=None):
        """Train traditional ML models (SVM, KNN)"""
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate on training set
        train_pred = self.model.predict(X_train_scaled)
        train_acc = accuracy_score(y_train, train_pred)
        
        val_acc = None
        if X_val is not None and y_val is not None:
            X_val_scaled = scaler.transform(X_val)
            val_pred = self.model.predict(X_val_scaled)
            val_acc = accuracy_score(y_val, val_pred)
        
        return train_acc, val_acc, scaler
    
    def train(self, train_loader, val_loader=None, epochs=None):
        """Main training loop"""
        epochs = epochs or GlobalConfig.EPOCHS
        
        if self.model_type == 'cnn':
            best_val_acc = 0
            patience_counter = 0
            
            for epoch in range(epochs):
                # Training
                train_loss, train_acc = self.train_epoch_cnn(train_loader)
                self.train_losses.append(train_loss)
                self.train_accuracies.append(train_acc)
                
                # Validation
                if val_loader:
                    val_loss, val_acc, precision, recall, f1 = self.validate_cnn(val_loader)
                    self.val_losses.append(val_loss)
                    self.val_accuracies.append(val_acc)
                    
                    # Learning rate scheduling
                    self.scheduler.step(val_loss)
                    
                    # Early stopping
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        patience_counter = 0
                        # Save best model
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'val_acc': val_acc,
                        }, 'best_model.pth')
                    else:
                        patience_counter += 1
                    
                    print(f"Epoch [{epoch+1}/{epochs}] - "
                          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, "
                          f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
                    
                    if patience_counter >= GlobalConfig.EARLY_STOPPING_PATIENCE:
                        print(f"Early stopping triggered at epoch {epoch+1}")
                        break
                else:
                    print(f"Epoch [{epoch+1}/{epochs}] - "
                          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        else:
            # Traditional ML training
            # Extract features from data loaders
            X_train, y_train = self._extract_features_from_loader(train_loader)
            X_val, y_val = None, None
            
            if val_loader:
                X_val, y_val = self._extract_features_from_loader(val_loader)
            
            train_acc, val_acc, self.scaler = self.train_traditional_model(
                X_train, y_train, X_val, y_val
            )
            
            print(f"{self.model_type.upper()} - Train Acc: {train_acc:.2f}%")
            if val_acc:
                print(f"{self.model_type.upper()} - Val Acc: {val_acc:.2f}%")
    
    def _extract_features_from_loader(self, dataloader):
        """Extract features from DataLoader for traditional ML"""
        features = []
        labels = []
        
        for images, lbls in dataloader:
            # Flatten images or extract specific features
            batch_features = images.view(images.size(0), -1).numpy()
            features.append(batch_features)
            labels.extend(lbls.numpy())
        
        return np.vstack(features), np.array(labels)

# ============= INFERENCE =============
class Inference:
    """Inference engine for all model types"""
    
    def __init__(self, model, model_type: str = 'cnn', scaler=None):
        self.model = model
        self.model_type = model_type
        self.device = GlobalConfig.DEVICE
        self.scaler = scaler
        
        if model_type == 'cnn':
            self.model = self.model.to(self.device)
            self.model.eval()
    
    def predict_single_image(self, image_path: str, transform=None):
        """Predict single image"""
        if transform is None:
            transform = get_transforms('test')
        
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0)
        
        if self.model_type == 'cnn':
            image = image.to(self.device)
            with torch.no_grad():
                outputs = self.model(image)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
            
            return {
                'prediction': predicted.item(),
                'class_name': GlobalConfig.CLASS_NAMES[predicted.item()],
                'probabilities': probabilities.cpu().numpy()[0]
            }
        else:
            # Traditional ML
            features = image.view(1, -1).numpy()
            if self.scaler:
                features = self.scaler.transform(features)
            
            prediction = self.model.predict(features)[0]
            
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features)[0]
            else:
                probabilities = None
            
            return {
                'prediction': prediction,
                'class_name': GlobalConfig.CLASS_NAMES[prediction],
                'probabilities': probabilities
            }
    
    def predict_batch(self, dataloader):
        """Batch prediction"""
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        if self.model_type == 'cnn':
            with torch.no_grad():
                for images, labels in dataloader:
                    images = images.to(self.device)
                    outputs = self.model(images)
                    probabilities = torch.softmax(outputs, dim=1)
                    _, predicted = torch.max(outputs.data, 1)
                    
                    all_predictions.extend(predicted.cpu().numpy())
                    all_probabilities.extend(probabilities.cpu().numpy())
                    all_labels.extend(labels.numpy())
        else:
            # Traditional ML
            X, y = self._extract_features_from_loader(dataloader)
            if self.scaler:
                X = self.scaler.transform(X)
            
            all_predictions = self.model.predict(X)
            all_labels = y
            
            if hasattr(self.model, 'predict_proba'):
                all_probabilities = self.model.predict_proba(X)
        
        return {
            'predictions': all_predictions,
            'probabilities': all_probabilities,
            'labels': all_labels
        }
    
    def _extract_features_from_loader(self, dataloader):
        """Extract features from DataLoader"""
        features = []
        labels = []
        
        for images, lbls in dataloader:
            batch_features = images.view(images.size(0), -1).numpy()
            features.append(batch_features)
            labels.extend(lbls.numpy())
        
        return np.vstack(features), np.array(labels)

# ============= MAIN EXECUTION =============
def main():
    """Main execution function"""
    
    # Example usage - can be modified based on requirements
    print(f"Using device: {GlobalConfig.DEVICE}")
    
    # Update configuration as needed
    GlobalConfig.update(
        MODEL_TYPE='cnn',
        CNN_ARCHITECTURE='resnet50',
        EPOCHS=30,
        BATCH_SIZE=16,
        LEARNING_RATE=0.0001
    )
    
    # Create datasets
    train_dataset = FlexibleSkinDataset(
        data_path=GlobalConfig.DATA_PATH,
        mode='train',
        classification_type='binary',
        transform=get_transforms('train')
    )
    
    val_dataset = FlexibleSkinDataset(
        data_path=GlobalConfig.DATA_PATH,
        mode='val',
        classification_type='binary',
        transform=get_transforms('val')
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=GlobalConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=GlobalConfig.NUM_WORKERS
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=GlobalConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=GlobalConfig.NUM_WORKERS
    )
    
    print(f"Number of classes detected: {GlobalConfig.NUM_CLASSES}")
    print(f"Class names: {GlobalConfig.CLASS_NAMES}")
    
    # Create model
    if GlobalConfig.MODEL_TYPE == 'cnn':
        model = ModelFactory.create_cnn_model(
            GlobalConfig.CNN_ARCHITECTURE,
            GlobalConfig.NUM_CLASSES,
            GlobalConfig.PRETRAINED
        )
    else:
        model = ModelFactory.create_traditional_model(
            GlobalConfig.MODEL_TYPE
        )
    
    # Train model
    trainer = Trainer(model, GlobalConfig.MODEL_TYPE)
    trainer.train(train_loader, val_loader)
    
    # Inference example
    if GlobalConfig.MODEL_TYPE == 'cnn':
        # Load best model for inference
        checkpoint = torch.load('best_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
    
    inference_engine = Inference(model, GlobalConfig.MODEL_TYPE, 
                                getattr(trainer, 'scaler', None))
    
    # Test on validation set
    results = inference_engine.predict_batch(val_loader)
    
    # Calculate final metrics
    accuracy = accuracy_score(results['labels'], results['predictions'])
    precision = precision_score(results['labels'], results['predictions'], 
                               average='weighted', zero_division=0)
    recall = recall_score(results['labels'], results['predictions'], 
                        average='weighted', zero_division=0)
    f1 = f1_score(results['labels'], results['predictions'], 
                 average='weighted', zero_division=0)
    
    print("\n" + "="*50)
    print("FINAL TEST RESULTS")
    print("="*50)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(results['labels'], results['predictions'])
    print(f"\nConfusion Matrix:\n{cm}")

if __name__ == "__main__":
    main()