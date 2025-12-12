import os
from huggingface_hub import hf_hub_download

# Create checkpoints folder if it doesn't exist
os.makedirs("checkpoints", exist_ok=True)

print("Downloading LinCIR Large model... (This may take a minute)")
file_path = hf_hub_download(
    repo_id="navervision/zeroshot-cir-models",
    filename="phi_large.pt",  # The filename in the repo is likely phi_large.pt or lincir_large.pt
    local_dir="checkpoints",
    local_dir_use_symlinks=False
)
print(f"✅ Model downloaded to: {file_path}")