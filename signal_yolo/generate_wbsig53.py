#!/usr/bin/env python3
"""
Generate 25MB of WidebandSig53 (WBSig53) data using TorchSig.
"""

import os
import sys
import numpy as np
from pathlib import Path

# Ensure Rust/Cargo is in PATH if needed
cargo_env = Path.home() / ".cargo" / "env"
if cargo_env.exists():
    # Source cargo env if available
    import subprocess
    env_file = cargo_env.read_text()
    for line in env_file.split('\n'):
        if line.startswith('export PATH='):
            path_val = line.split('export PATH=')[1].strip().strip('"').strip("'")
            os.environ['PATH'] = path_val + os.pathsep + os.environ.get('PATH', '')

# Add torchsig directory to path if it exists locally
script_dir = Path(__file__).parent
torchsig_dir = script_dir / "torchsig"
if torchsig_dir.exists():
    sys.path.insert(0, str(torchsig_dir))

try:
    from torchsig.datasets.datasets import TorchSigIterableDataset
    from torchsig.utils.writer import DatasetCreator, default_collate_fn
    from torchsig.datasets.dataset_metadata import DatasetMetadata
    from torch.utils.data import DataLoader
except ImportError as e:
    print(f"TorchSig import error: {e}")
    print("Please ensure TorchSig is installed. If building from source, Rust is required.")
    import traceback
    traceback.print_exc()
    sys.exit(1)


def generate_wbsig53_dataset(target_size_mb=25, output_dir="wbsig53_data"):
    """
    Generate WidebandSig53 dataset of approximately target_size_mb MB.
    
    Args:
        target_size_mb: Target dataset size in MB
        output_dir: Directory to save the dataset
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {target_size_mb}MB of WidebandSig53 data...")
    print(f"Output directory: {output_path.absolute()}")
    
    # WidebandSig53 typically has 4096 IQ samples per signal
    # Each IQ sample is complex64 (8 bytes: 4 bytes real + 4 bytes imaginary)
    iq_samples_per_signal = 4096
    bytes_per_signal = iq_samples_per_signal * 8  # complex64 = 8 bytes per sample
    
    # Calculate number of signals needed
    target_bytes = target_size_mb * 1024 * 1024
    num_signals_needed = int(target_bytes / bytes_per_signal)
    
    # Add buffer for metadata and overhead (labels, file structure, etc.)
    num_signals_needed = int(num_signals_needed * 1.15)  # 15% overhead
    
    print(f"Estimated signals needed: {num_signals_needed}")
    print(f"IQ samples per signal: {iq_samples_per_signal}")
    print(f"Bytes per signal: {bytes_per_signal}")
    
    # Try using TorchSig 2.0 unified API for synthetic generation
    # WidebandSig53 is a detection dataset (multiple signals in wideband)
    try:
        print("\nUsing TorchSig 2.0 synthetic generation API...")
        # FFT size for spectrogram generation (typical for wideband: 1024 or 2048)
        fft_size = 1024
        metadata = DatasetMetadata(
            num_iq_samples_dataset=iq_samples_per_signal,
            fft_size=fft_size,
            num_signals_max=3,  # Multiple signals for wideband detection
        )
        
        # Create dataset without target_labels to get Signal objects
        dataset = TorchSigIterableDataset(
            metadata,
            target_labels=None  # Returns Signal objects instead of tuples
        )
        
        # Create DataLoader for batch processing
        batch_size = 32
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=0,  # Set to 0 to avoid multiprocessing issues
            collate_fn=lambda x: x,  # Simple collate for Signal objects
        )
        
        # Create DatasetCreator with dataset_length
        creator = DatasetCreator(
            dataloader=dataloader,
            dataset_length=num_signals_needed,
            root=str(output_path),
            overwrite=True,
        )
        
        print("Generating dataset (this may take a while)...")
        creator.create()
        
    except Exception as e:
        print(f"TorchSig 2.0 API failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    # Check actual size
    total_size = sum(f.stat().st_size for f in output_path.rglob('*') if f.is_file())
    size_mb = total_size / (1024 * 1024)
    
    print(f"\nDataset generation complete!")
    print(f"Actual dataset size: {size_mb:.2f} MB")
    print(f"Dataset saved to: {output_path.absolute()}")
    
    return output_path


if __name__ == "__main__":
    # Get the script directory
    script_dir = Path(__file__).parent
    output_dir = script_dir / "wbsig53_data"
    
    try:
        generate_wbsig53_dataset(target_size_mb=25, output_dir=str(output_dir))
    except Exception as e:
        print(f"Error generating dataset: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

