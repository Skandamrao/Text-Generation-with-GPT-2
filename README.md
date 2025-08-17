# Text Generation with GPT-2
Project to fine-tune GPT-2 on a custom text dataset and generate text based on prompts.
Includes scripts for training locally/Colab and for inference.

## Contents
- `train.py` - Training script using Hugging Face Transformers `Trainer` API.
- `generate.py` - Simple inference script to generate text from a fine-tuned model.
- `sample_data.txt` - Small example dataset to test the pipeline.
- `requirements.txt` - Python package requirements.
- `gpt2_finetune_colab.ipynb` - Google Colab notebook to run the project easily.
- `README.md` - This file.

## Quick start (Colab recommended)
1. Open `gpt2_finetune_colab.ipynb` in Google Colab.
2. Run the first cell to install dependencies.
3. Upload your dataset (one or multiple text files or a single `.txt` file with plain text).
4. Run the training cells. Training on Colab with free GPU is limited; for real fine-tuning use a GPU with sufficient VRAM or use smaller models like `gpt2-small`.
5. Use `generate.py` or the notebook inference cell to generate text from the fine-tuned model.

## Notes
- This project uses the Hugging Face `transformers` library.
- The training script uses a simple line-based dataset loader suitable for small datasets. For larger datasets, adapt to `datasets` library or streaming data.
- You need internet access in Colab/local machine to download pre-trained GPT-2 from Hugging Face the first time.