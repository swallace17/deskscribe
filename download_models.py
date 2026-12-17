"""Seed the persistent HF cache with the weights of each backend in this image."""
from backends import enabled_backends

if __name__ == "__main__":
    for backend in enabled_backends():
        backend.load().download()
        print(f"{backend.model_id} weights are cached")
