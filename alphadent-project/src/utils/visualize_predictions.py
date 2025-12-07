import argparse
import os
import sys
import random
import glob
import cv2
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description='Visualize AlphaDent Predictions')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model weights (.pt)')
    parser.add_argument('--source', type=str, required=True, help='Path to images directory')
    parser.add_argument('--output', type=str, default='vis_results', help='Directory to save visualizations')
    parser.add_argument('--count', type=int, default=10, help='Number of images to visualize')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = YOLO(args.model)
    
    # Get image files
    image_files = sorted(glob.glob(os.path.join(args.source, '*.jpg')))
    
    if not image_files:
        print(f"No images found in {args.source}")
        return
        
    # Select random images
    selected_files = random.sample(image_files, min(args.count, len(image_files)))
    
    print(f"Visualizing {len(selected_files)} images...")
    
    for img_path in selected_files:
        basename = os.path.basename(img_path)
        print(f"Processing {basename}...")
        
        # Run inference
        results = model.predict(img_path, conf=args.conf)
        
        for result in results:
            # Plot results on image
            # boxes=True, masks=True, probs=False
            im_array = result.plot()  # plot a BGR numpy array of predictions
            
            # Save image
            save_path = os.path.join(args.output, f"pred_{basename}")
            cv2.imwrite(save_path, im_array)
            
    print(f"Done! Visualizations saved to {os.path.abspath(args.output)}")

if __name__ == '__main__':
    main()
