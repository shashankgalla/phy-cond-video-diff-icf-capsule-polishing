"""YOLO Model Training Module.

This module provides functionality for training YOLO models with custom datasets.
"""

import yaml
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from ultralytics import YOLO


class YOLOTrainer:
    """YOLO model trainer with dataset preparation and validation."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize YOLO trainer.
        
        Args:
            config: Training configuration dictionary with keys:
                - model_size: YOLO model size (e.g., 'yolo11n.pt')
                - dataset_dir: Path to dataset directory
                - img_size: Input image size
                - batch_size: Training batch size
                - epochs: Number of training epochs
                - device: Training device ('cuda:0', 'cuda:1', 'cpu')
                - patience: Early stopping patience
                - save_period: Save checkpoint every N epochs
                - output_dir: Directory to save trained models
        """
        self.config = config
        self.model = None
        self.trained_model_path = None
        
    def collect_dataset_classes(self, dataset_root: Path) -> List[int]:
        """Collect all unique class IDs from dataset labels.
        
        Args:
            dataset_root: Root directory of the dataset
            
        Returns:
            Sorted list of class IDs found in dataset
        """
        class_ids = set()
        for split in ("train", "val", "test"):
            label_dir = dataset_root / split / "labels"
            if label_dir.exists():
                for txt_file in label_dir.glob("*.txt"):
                    with open(txt_file, 'r') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                class_id = int(line.split()[0])
                                class_ids.add(class_id)
        return sorted(class_ids)
    
    def verify_dataset_structure(self, dataset_root: Path) -> List[str]:
        """Verify dataset has correct YOLO structure.
        
        Args:
            dataset_root: Root directory of the dataset
            
        Returns:
            List of missing directories (empty if all exist)
        """
        required_dirs = ['train/images', 'train/labels', 'val/images', 'val/labels']
        missing_dirs = []
        
        for dir_path in required_dirs:
            full_path = dataset_root / dir_path
            if not full_path.exists():
                missing_dirs.append(dir_path)
        
        return missing_dirs
    
    def count_dataset_samples(self, dataset_root: Path) -> Dict[str, Dict[str, int]]:
        """Count images and labels in dataset splits.
        
        Args:
            dataset_root: Root directory of the dataset
            
        Returns:
            Dictionary with counts for each split
        """
        counts = {}
        for split in ['train', 'val', 'test']:
            img_dir = dataset_root / split / "images"
            lbl_dir = dataset_root / split / "labels"
            
            img_count = 0
            if img_dir.exists():
                img_count = (len(list(img_dir.glob("*.jpg"))) + 
                           len(list(img_dir.glob("*.png"))))
            
            lbl_count = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
            
            counts[split] = {'images': img_count, 'labels': lbl_count}
        
        return counts
    
    def prepare_dataset(self, 
                       dataset_dir: Path,
                       workspace_dir: Path,
                       class_names: Optional[List[str]] = None) -> Tuple[Path, int, List[str]]:
        """Prepare dataset and create data.yaml file.
        
        Args:
            dataset_dir: Path to dataset directory
            workspace_dir: Path to workspace directory
            class_names: Optional list of class names (default: auto-generate)
            
        Returns:
            Tuple of (yaml_path, num_classes, class_names)
        """
        print("📂 PREPARING CUSTOM DATASET")
        print("=" * 30)
        
        # Verify dataset structure
        print("🔍 Verifying dataset structure...")
        missing_dirs = self.verify_dataset_structure(dataset_dir)
        if missing_dirs:
            print(f"❌ Missing directories: {missing_dirs}")
            print("💡 Please ensure dataset follows YOLO format: train/val/images and train/val/labels")
            raise ValueError(f"Dataset structure incomplete: missing {missing_dirs}")
        
        print("✅ Dataset structure verified")
        
        # Count samples
        sample_counts = self.count_dataset_samples(dataset_dir)
        print(f"\n📊 Dataset Statistics:")
        total_images = 0
        total_labels = 0
        for split, counts in sample_counts.items():
            if counts['images'] > 0:
                print(f"   {split}: {counts['images']} images, {counts['labels']} labels")
                total_images += counts['images']
                total_labels += counts['labels']
        
        print(f"   Total: {total_images} images, {total_labels} labels")
        
        # Collect classes
        print(f"\n🏷️  Collecting class information...")
        classes = self.collect_dataset_classes(dataset_dir)
        if not classes:
            print("❌ No classes found in dataset labels!")
            classes = [0]  # Default single class
        
        num_classes = len(classes)
        
        # Use provided class names or generate generic ones
        if class_names is None:
            class_names = [f"class_{i}" for i in classes]
        
        print(f"✅ Found {num_classes} classes: {classes}")
        print(f"📝 Class names: {class_names}")
        
        # Create data.yaml file
        data_yaml = {
            "train": str(dataset_dir / "train" / "images"),
            "val": str(dataset_dir / "val" / "images"), 
            "test": str(dataset_dir / "val" / "images"),  # Use val for test if no test split
            "nc": num_classes,
            "names": class_names
        }
        
        yaml_path = workspace_dir / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.safe_dump(data_yaml, f, default_flow_style=False)
        
        print(f"\n💾 Created data.yaml:")
        print(f"   Path: {yaml_path}")
        print(f"   Classes: {num_classes}")
        print(f"   Train images: {data_yaml['train']}")
        print(f"   Val images: {data_yaml['val']}")
        print("\n✅ Dataset preparation complete!")
        
        return yaml_path, num_classes, class_names
    
    def train(self,
              yaml_path: Path,
              resume: bool = False,
              pretrained_model: Optional[Path] = None) -> Path:
        """Train YOLO model on prepared dataset.
        
        Args:
            yaml_path: Path to data.yaml file
            resume: Whether to resume training from checkpoint
            pretrained_model: Path to pretrained model (if resuming)
            
        Returns:
            Path to best trained model weights
        """
        print("🤖 TRAINING YOLO MODEL")
        print("=" * 40)
        
        # Check for existing trained model
        output_dir = Path(self.config.get('output_dir', './'))
        existing_model = output_dir / "best.pt"
        
        if existing_model.exists() and not resume:
            print(f"🔄 Found existing trained model: {existing_model}")
            try:
                self.model = YOLO(str(existing_model))
                self.trained_model_path = existing_model
                print("✅ Loaded existing trained model")
                return self.trained_model_path
            except Exception as e:
                print(f"❌ Error loading existing model: {e}")
                print("🔄 Will train new model")
        
        # Load base model or resume from checkpoint
        if resume and pretrained_model and pretrained_model.exists():
            print(f"🔄 Resuming training from: {pretrained_model}")
            self.model = YOLO(str(pretrained_model))
        else:
            model_size = self.config.get('model_size', 'yolo11n.pt')
            print(f"📥 Loading base model: {model_size}")
            self.model = YOLO(model_size)
        
        # Training parameters
        epochs = self.config.get('epochs', 50)
        batch_size = self.config.get('batch_size', 16)
        img_size = self.config.get('img_size', 640)
        device = self.config.get('device', 'cuda:0')
        patience = self.config.get('patience', 10)
        save_period = self.config.get('save_period', 10)
        
        print(f"🎯 Starting training...")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Image size: {img_size}")
        print(f"   Device: {device}")
        
        try:
            # Train model
            results = self.model.train(
                data=str(yaml_path),
                epochs=epochs,
                imgsz=img_size,
                batch=batch_size,
                project=str(output_dir),
                name="uncertainty_yolo_training",
                device=device,
                patience=patience,
                save_period=save_period,
                val=True,
                verbose=True
            )
            
            # Get best weights path
            self.trained_model_path = Path(self.model.trainer.best)
            print(f"✅ Training completed successfully!")
            print(f"💾 Best weights saved to: {self.trained_model_path}")
            
            # Copy best weights to output directory for future use
            best_copy = output_dir / "best.pt"
            shutil.copy2(self.trained_model_path, best_copy)
            print(f"💾 Best weights copied to: {best_copy}")
            self.trained_model_path = best_copy
            
            # Reload best model
            self.model = YOLO(str(self.trained_model_path))
            
            return self.trained_model_path
            
        except Exception as e:
            print(f"❌ Training failed: {e}")
            raise
    
    def validate(self, yaml_path: Path) -> Dict[str, Any]:
        """Validate trained model.
        
        Args:
            yaml_path: Path to data.yaml file
            
        Returns:
            Validation results dictionary
        """
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        
        print("📊 VALIDATING MODEL")
        print("=" * 30)
        
        results = self.model.val(data=str(yaml_path))
        
        print(f"✅ Validation complete")
        print(f"   mAP50: {results.box.map50:.4f}")
        print(f"   mAP50-95: {results.box.map:.4f}")
        
        return {
            'map50': results.box.map50,
            'map50_95': results.box.map,
            'precision': results.box.mp,
            'recall': results.box.mr
        }
    
    def save_model_info(self, output_path: Path, num_classes: int, class_names: List[str]):
        """Save model training information.
        
        Args:
            output_path: Path to save model info JSON
            num_classes: Number of classes
            class_names: List of class names
        """
        import json
        
        model_info = {
            'model_size': self.config.get('model_size', 'yolo11n.pt'),
            'num_classes': num_classes,
            'class_names': class_names,
            'trained_path': str(self.trained_model_path) if self.trained_model_path else None,
            'img_size': self.config.get('img_size', 640),
            'epochs': self.config.get('epochs', 50),
            'batch_size': self.config.get('batch_size', 16),
            'training_completed': self.trained_model_path is not None
        }
        
        with open(output_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"💾 Model info saved to: {output_path}")
    
    def get_model(self) -> YOLO:
        """Get trained model instance.
        
        Returns:
            Trained YOLO model
        """
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        return self.model
    
    def get_model_path(self) -> Optional[Path]:
        """Get path to best trained model.
        
        Returns:
            Path to trained model weights
        """
        return self.trained_model_path
