import argparse
import os
from PIL import Image
import torch
from torchvision import transforms
from model import CustomCNN

def predict_image(image_path, weights_path="custom_model.pth", normalize=True, use_softmax=False):
    # 1. Verify files exist
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Trained model weights not found at: {weights_path}. Please train the model first.")

    # 2. Set device to CPU (matching our training process)
    device = torch.device("cpu")
    
    # 3. Initialize model and load trained weights
    model = CustomCNN(use_softmax=use_softmax)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval() # Set model to evaluation mode (disables dropout)

    # 4. Preprocess the input image
    preprocess_list = [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ]
    if normalize:
        preprocess_list.append(
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        )
    preprocess = transforms.Compose(preprocess_list)

    try:
        # Load image and convert to RGB (to ignore transparency channels if present)
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # Apply preprocessing transform. Shape will be: [Channels=3, Height=128, Width=128]
    input_tensor = preprocess(image)
    
    # In PyTorch, models expect a 4D batch dimension: [Batch Size, Channels, Height, Width].
    input_batch = input_tensor.unsqueeze(0).to(device)

    # 5. Run inference (disable gradients)
    with torch.no_grad():
        output = model(input_batch)
        if use_softmax:
            # Apply softmax to raw logits to get class probabilities
            probs = torch.softmax(output, dim=1).squeeze(0)
            prob_real = probs[0].item()
            prob_ai = probs[1].item()
            prediction_idx = output.argmax(dim=1).item()
        else:
            probability = output.item() # Extract the single float value
            prediction_idx = 1 if probability >= 0.5 else 0

    # 6. Interpret Predictions
    if prediction_idx == 1:
        prediction = "AI-Generated Art"
        confidence = prob_ai * 100 if use_softmax else probability * 100
    else:
        prediction = "Real/Human-made Art"
        confidence = prob_real * 100 if use_softmax else (1.0 - probability) * 100

    print("\n" + "=" * 45)
    print(f"File:       {os.path.basename(image_path)}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2f}%")
    if use_softmax:
        print(f"Probabilities: Real = {prob_real:.6f}, AI = {prob_ai:.6f}")
    else:
        print(f"Raw Prob:   {probability:.6f} (closer to 1.0 = AI, closer to 0.0 = Real)")
    print("=" * 45 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Classify a single image as AI or Real Art")
    parser.add_argument('--image', type=str, required=True, help='Path to the image to classify')
    parser.add_argument('--weights', type=str, default='custom_model.pth', help='Path to the trained weights file (.pth)')
    parser.add_argument('--no-normalize', action='store_true', help='Disable image normalization during prediction')
    parser.add_argument('--use-softmax', action='store_true', help='Model is configured with softmax output layer')
    args = parser.parse_args()

    # Determine default weights filename based on model type if default was left
    weights = args.weights
    if weights == 'custom_model.pth':
        if args.use_softmax:
            weights = 'custom_model_softmax_decay.pth'
        else:
            weights = 'custom_model_sigmoid_baseline.pth'

    predict_image(args.image, weights, normalize=not args.no_normalize, use_softmax=args.use_softmax)
