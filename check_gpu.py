import torch
import sys

print("="*60)
print("🔍 PyTorch GPU Check")
print("="*60)

try:
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available:  {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU Name:        {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version:    {torch.version.cuda}")
        x = torch.rand(5, 3).cuda()
        print(f"\n✅ GPU Test: Success! Tensor loaded on {x.device}")
        print("\nYou are ready to train! Run:")
        print("python train_pytorch.py")
    else:
        print("\n❌ GPU Not Detected.")
        print("Please ensure you installed PyTorch with CUDA support.")
        
except Exception as e:
    print(f"\n❌ Error: {e}")

print("="*60)
