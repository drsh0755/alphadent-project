from ultralytics import YOLO
import os

class AlphaDentYOLO:
    """
    Wrapper for Ultralytics YOLOv8-seg model.
    """
    def __init__(self, model_name='yolov8n-seg.pt'):
        """
        Args:
            model_name (str): Name of the model to load (e.g., 'yolov8n-seg.pt', 'yolov8s-seg.pt').
                              Can also be a path to a checkpoint.
        """
        self.model = YOLO(model_name)
    
    def train(self, data_config, epochs=100, batch_size=16, imgsz=640, project='runs/train', name='exp', device=None, **kwargs):
        """
        Train the model.
        
        Args:
            data_config (str): Path to data.yaml file.
            epochs (int): Number of epochs.
            batch_size (int): Batch size.
            imgsz (int): Image size.
            project (str): Directory to save results.
            name (str): Name of the experiment.
            device (str, optional): Device to run on (e.g., 'cuda', 'mps').
            **kwargs: Additional arguments for YOLO training.
        """
        results = self.model.train(
            data=data_config,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            project=project,
            name=name,
            patience=10, # Early stopping
            save=True,
            exist_ok=True,
            device=device,
            **kwargs
        )
        return results
    
    def predict(self, source, conf=0.25):
        """
        Run inference on a source.
        """
        return self.model.predict(source, conf=conf)
