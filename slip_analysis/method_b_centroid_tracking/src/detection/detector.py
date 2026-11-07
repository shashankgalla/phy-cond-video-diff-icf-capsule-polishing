"""YOLO detector wrapper."""

from ultralytics import YOLO
from pathlib import Path
from typing import Optional


class YOLODetector:
    """Wrapper for YOLO model with training capabilities."""
    
    def __init__(self, model_path: str = 'yolo11n.pt', device: str = 'cuda:0'):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to YOLO model weights
            device: Device to run inference on
        """
        self.model_path = model_path
        self.device = device
        self.model = YOLO(model_path)
        
    def train(self, data_yaml: str, epochs: int = 50, batch_size: int = 16,
             img_size: int = 640, project: Optional[str] = None,
             name: Optional[str] = None, **kwargs):
        """
        Train YOLO model on custom dataset.
        
        Args:
            data_yaml: Path to data.yaml file
            epochs: Number of training epochs
            batch_size: Batch size
            img_size: Input image size
            project: Project directory
            name: Experiment name
            **kwargs: Additional training arguments
        """
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            project=project,
            name=name,
            device=self.device,
            patience=10,
            save_period=10,
            val=True,
            verbose=True,
            **kwargs
        )
        return results
    
    def __call__(self, image, conf=0.25, verbose=False):
        """Run inference on image."""
        return self.model(image, conf=conf, verbose=verbose)
