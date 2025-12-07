from ultralytics import YOLO
import cv2
import os

# Absolute Path to the discovered weights
model_path = '/Users/drsh0755/Documents/George Washington University/Fall25/Introduction to Computer Vision_CSCI_6527/Final Project/weights/optimization_run_cpu/weights/best.pt'
output_dir = 'visualization_output/blog_examples'
os.makedirs(output_dir, exist_ok=True)

# Candidate Files identifying specific scenarios
# p015_M_53_001: Contains Caries 4 (Class 7), Crown (Class 2), Filling (Class 1) -> Perfect for Failure/Confusion
# p001_F_51_002: Contains Filling (Class 1) -> Perfect for Success
candidates = [
    'data/raw/AlphaDent/images/valid/p015_M_53_001.jpg',
    'data/raw/AlphaDent/images/valid/p001_F_51_002.jpg'
]

print(f"Loading model from {model_path}...")
try:
    model = YOLO(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

for img_path in candidates:
    if not os.path.exists(img_path):
        print(f"Warning: {img_path} not found.")
        continue
        
    basename = os.path.basename(img_path)
    print(f"Processing {basename}...")
    
    # Run inference
    results = model.predict(img_path, conf=0.25)
    
    for result in results:
        # Plot results
        im_array = result.plot()
        
        # Save
        save_path = os.path.join(output_dir, f"blog_{basename}")
        cv2.imwrite(save_path, im_array)
        print(f"Saved to {save_path}")

print(f"Done! Blog examples generated in {os.path.abspath(output_dir)}")
