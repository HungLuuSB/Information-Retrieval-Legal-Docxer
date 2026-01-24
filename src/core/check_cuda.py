import sys
import torch

def check_cuda_status() -> None:
    """
        Check the system for CUDA support. 
    """
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"PyTorch Version: {torch.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"\nCUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"Device Count:   {torch.cuda.device_count()}")
        print(f"Current Device: {torch.cuda.current_device()}")
        print(f"Device Name:    {torch.cuda.get_device_name(0)}")
    else:
        print("Running on CPU.")

if __name__ == "__main__":
    check_cuda_status()
