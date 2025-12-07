import argparse
import os
import sys
import glob
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))

from models.yolo import AlphaDentYOLO

def main():
    parser = argparse.ArgumentParser(description='Run Inference for AlphaDent')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model weights (.pt)')
    parser.add_argument('--source', type=str, required=True, help='Path to test images directory')
    parser.add_argument('--output', type=str, default='submission.csv', help='Path to save submission CSV')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    
    args = parser.parse_args()
    
    print(f"Loading model from {args.model}...")
    model = AlphaDentYOLO(model_name=args.model)
    
    image_files = sorted(glob.glob(os.path.join(args.source, '*.jpg')))
    print(f"Found {len(image_files)} images in {args.source}")
    
    results_list = []
    row_id = 0
    
    print("Running inference...")
    for img_path in tqdm(image_files):
        # Patient ID is the filename without extension
        patient_id = os.path.splitext(os.path.basename(img_path))[0]
        
        # Run prediction
        # stream=True is recommended for large datasets to avoid OOM
        preds = model.predict(img_path, conf=args.conf)
        
        for result in preds:
            if result.masks is None:
                continue
            
            # Get image dimensions for normalization
            h, w = result.orig_shape
            
            # Iterate through detected instances
            for i, mask in enumerate(result.masks.xy):
                # mask is a numpy array of shape (N, 2) with pixel coordinates
                if len(mask) == 0:
                    continue
                
                # Normalize coordinates
                # x / w, y / h
                norm_mask = mask.copy()
                norm_mask[:, 0] /= w
                norm_mask[:, 1] /= h
                
                # Flatten to space-separated string: x1 y1 x2 y2 ...
                poly_str = ' '.join([f"{x:.6f} {y:.6f}" for x, y in norm_mask])
                
                class_id = int(result.boxes.cls[i].item())
                confidence = float(result.boxes.conf[i].item())
                
                results_list.append({
                    'id': row_id,
                    'patient_id': patient_id,
                    'class_id': class_id,
                    'confidence': confidence,
                    'poly': poly_str
                })
                row_id += 1
                
    # Create DataFrame
    df = pd.DataFrame(results_list)
    
    # If no predictions, create empty dataframe with columns
    if df.empty:
        df = pd.DataFrame(columns=['id', 'patient_id', 'class_id', 'confidence', 'poly'])
        
    # Save to CSV
    df.to_csv(args.output, index=False)
    print(f"Submission saved to {args.output}")

if __name__ == '__main__':
    main()
