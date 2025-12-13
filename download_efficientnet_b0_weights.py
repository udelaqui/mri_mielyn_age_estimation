import torch
import timm
import os

# Where to save the weights
os.makedirs("weights", exist_ok=True)
out_path = "weights/efficientnet_b0_imagenet.pth"

print("Creating EfficientNet-b0 (3-channel) with pretrained=True...")
model_3ch = timm.create_model(
    "efficientnet_b0",
    pretrained=True,  # this will download from the internet ONCE
    num_classes=0,    # we only care about the feature extractor
    in_chans=3,
)

state_dict = model_3ch.state_dict()
torch.save(state_dict, out_path)
print(f"Saved pretrained EfficientNet-b0 weights to {out_path}")
