import torch
import torch.nn as nn

class CustomCNN(nn.Module):
    """
    A custom Convolutional Neural Network (CNN) built from scratch.
    
    In PyTorch, a model is defined by inheriting from nn.Module and implementing:
    1. __init__: Instantiates all the layers we need.
    2. forward: Defines how data flows from input to output.
    """
    def __init__(self, use_softmax=False):
        super(CustomCNN, self).__init__()
        
        # --- FEATURE EXTRACTOR ---
        # Conv layers detect features (edges, textures, shapes).
        # Input shape expected: [Batch, 3, 128, 128] (3 color channels: R, G, B)
        
        # Block 1
        # Conv2d: 3 input channels -> 16 output channels. Kernel size = 3x3, Stride = 1, Padding = 1.
        # Output spatial H & W: ((128 - 3 + 2*1) / 1) + 1 = 128.
        # Shape after Conv1: [Batch, 16, 128, 128]
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16) # Stabilizes training by normalizing layer outputs
        self.relu1 = nn.ReLU() # Activation function: replaces all negative pixel values with 0
        
        # MaxPool2d: Kernel size = 2x2, Stride = 2. Downsamples H & W by half.
        # Shape after Pool1: [Batch, 16, 64, 64]
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2
        # Shape after Conv2: [Batch, 32, 64, 64]
        # Shape after Pool2: [Batch, 32, 32, 32]
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 3
        # Shape after Conv3: [Batch, 64, 32, 32]
        # Shape after Pool3: [Batch, 64, 16, 16]
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 4
        # Shape after Conv4: [Batch, 128, 16, 16]
        # Shape after Pool4: [Batch, 128, 8, 8]
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # --- CLASSIFIER ---
        # Flat features = Channels * Height * Width = 128 * 8 * 8 = 8192
        self.fc1 = nn.Linear(in_features=128 * 8 * 8, out_features=128)
        self.relu5 = nn.ReLU()
        
        # Dropout randomly zeroes out 50% of the neurons during training.
        # This prevents the network from relying too heavily on specific nodes, reducing overfitting.
        self.dropout = nn.Dropout(p=0.5)
        
        # Use Softmax or Sigmoid output layers
        self.use_softmax = use_softmax
        if self.use_softmax:
            # For Softmax, we output 2 values (unnormalized log-probabilities/logits for Real Art and AI Art).
            self.fc2 = nn.Linear(in_features=128, out_features=2)
        else:
            # For Sigmoid, the output layer maps to 1 value (probability that the image is AI art).
            self.fc2 = nn.Linear(in_features=128, out_features=1)
            # Sigmoid squashes the output value to a probability range between [0, 1].
            self.sigmoid = nn.Sigmoid()

    def forward(self, x, debug=False):
        """
        Calculates the forward pass of the neural network.
        If debug=True, it prints out the shape of the tensor at every step.
        """
        if debug: print(f"Input shape: {x.shape}")
        
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        if debug: print(f"After Conv1 Block: {x.shape}")
        x = self.pool1(x)
        if debug: print(f"After MaxPool1: {x.shape}")
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        if debug: print(f"After Conv2 Block: {x.shape}")
        x = self.pool2(x)
        if debug: print(f"After MaxPool2: {x.shape}")
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        if debug: print(f"After Conv3 Block: {x.shape}")
        x = self.pool3(x)
        if debug: print(f"After MaxPool3: {x.shape}")

        # Block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        if debug: print(f"After Conv4 Block: {x.shape}")
        x = self.pool4(x)
        if debug: print(f"After MaxPool4: {x.shape}")
        
        # Flatten: [Batch, 128, 8, 8] -> [Batch, 8192]
        # We keep the batch dimension intact (dim 0), but flatten all other dimensions.
        x = x.view(x.size(0), -1)
        if debug: print(f"After Flatten: {x.shape}")
        
        # Classification Head
        x = self.fc1(x)
        x = self.relu5(x)
        x = self.dropout(x)
        if debug: print(f"After FC1 & Dropout: {x.shape}")
        
        x = self.fc2(x)
        if self.use_softmax:
            if debug: print(f"Output shape (logits after FC2): {x.shape}")
        else:
            x = self.sigmoid(x)
            if debug: print(f"Output shape (after Sigmoid): {x.shape}")
        
        return x

if __name__ == '__main__':
    # Debug runner to visualize the architecture data flow
    print("Initializing Custom CNN architecture (Sigmoid)...")
    model_sigmoid = CustomCNN(use_softmax=False)
    
    # Create a mock batch of 4 RGB images of size 128x128
    # [Batch Size = 4, Channels = 3, Height = 128, Width = 128]
    mock_batch = torch.randn(4, 3, 128, 128)
    
    print("\n--- Visualizing Forward Pass Shape Transitions (Sigmoid) ---")
    out_sigmoid = model_sigmoid(mock_batch, debug=True)
    
    print("\nInitializing Custom CNN architecture (Softmax logits)...")
    model_softmax = CustomCNN(use_softmax=True)
    print("\n--- Visualizing Forward Pass Shape Transitions (Softmax) ---")
    out_softmax = model_softmax(mock_batch, debug=True)
    
    print("\nModel verification successful!")
