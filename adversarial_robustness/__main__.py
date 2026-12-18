import os

# Set before CUDA work begins when deterministic algorithms are requested.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from .cli import main

if __name__ == "__main__":
    main()
