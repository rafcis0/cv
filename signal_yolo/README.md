# WidebandSig53 Data Generation

This directory contains scripts to generate WidebandSig53 (WBSig53) data using TorchSig.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Or install TorchSig directly:

```bash
pip install torchsig
```

## Usage

Generate 25MB of WidebandSig53 data:

```bash
python generate_wbsig53.py
```

The generated dataset will be saved in the `wbsig53_data/` directory within this folder.

## Script Details

The `generate_wbsig53.py` script:
- Uses TorchSig 2.0's unified dataset API to generate synthetic WidebandSig53 signals
- Generates approximately 25MB of data (configurable)
- Creates wideband detection datasets with multiple signals
- Includes wireless channel impairments for realistic data
- Saves the dataset to disk with proper structure

## Dataset Format

WidebandSig53 is a detection dataset format that contains:
- Multiple signals per sample (wideband detection)
- 4096 IQ samples per signal (complex64 format)
- 53 different signal classes
- Realistic channel impairments

## References

- TorchSig GitHub: https://github.com/torchdsp/torchsig
- TorchSig Documentation: https://torchsig.readthedocs.io/

