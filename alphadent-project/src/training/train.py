import argparse
import os
import sys

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))

from models.yolo import AlphaDentYOLO

def main():
    parser = argparse.ArgumentParser(description='Train AlphaDent YOLOv8 Model')
    parser.add_argument('--config', type=str, required=True, help='Path to dataset config file (yaml)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--model', type=str, default='yolov8n-seg.pt', help='Model variant')
    parser.add_argument('--name', type=str, default='baseline', help='Experiment name')
    parser.add_argument('--device', type=str, default=None, help='Device to run on (e.g., mps, cuda, cpu)')
    parser.add_argument('--smoke-test', action='store_true', help='Run a quick smoke test (1 epoch, minimal data)')
    
    args = parser.parse_args()
    
    print(f"Initializing model: {args.model}")
    model = AlphaDentYOLO(model_name=args.model)
    
    epochs = 1 if args.smoke_test else args.epochs
    name = 'smoke_test' if args.smoke_test else args.name
    
    print(f"Starting training for {epochs} epochs...")
    model.train(
        data_config=args.config,
        epochs=epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        project='../weights', # Save weights in the weights directory
        name=name,
        device=args.device,
        amp=False, # Disable AMP to prevent MPS shape mismatch errors
        half=False # Disable half precision to prevent MPS shape mismatch errors
    )
    print("Training complete.")

if __name__ == '__main__':
    main()
