# MLiteBart for Text-to-Gloss Translation

This project fine-tunes mBART-50 with adapter layers for German text-to-sign language gloss translation, incorporating an auxiliary gloss length prediction task.

## Installation

```bash
conda create -n mska python==3.10.13
conda activate mska
# Please install PyTorch according to your CUDA version
pip install -r requirements.txt
