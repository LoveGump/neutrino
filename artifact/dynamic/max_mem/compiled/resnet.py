import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import FakeData
from torch.utils.data import DataLoader
import time

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load ResNet-50 model from torchvision
model = models.resnet50(pretrained=True).to(device)
model.eval()  # Set the model to evaluation mode

# Compile the model using torch.compile for optimization
compiled_model = torch.compile(model)

# Convert the model to FP16
compiled_model.half()

# Create a random dataset for testing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Create a fake dataset and DataLoader
dataset = FakeData(size=1000, transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

# Measure performance with FP16
def test_performance_fp16(model, dataloader):
    total_time = 0
    with torch.no_grad():  # Disable gradient computation
        for images, _ in dataloader:
            images = images.to(device).half()  # Convert images to FP16

            start_time = time.time()
            _ = model(images)  # Forward pass
            end_time = time.time()

            total_time += end_time - start_time

    average_time = total_time / len(dataloader)
    return average_time

# Run the performance test with FP16
average_time_fp16 = test_performance_fp16(compiled_model, dataloader)
print(f"Average time per batch (FP16): {average_time_fp16:.6f} seconds")