# Hindi-GPT: Character-Level Hindi Language Model

This project is an adaptation of Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) trained on the **IIT Bombay Hindi Corpus**. It demonstrates how to train a GPT-2 class model (124M parameters) on Indic languages using a character-level tokenizer.

## 🚀 Key Adaptations & Changes

Unlike the original repository which focuses on Shakespeare (English), this fork implements the following specific changes for Hindi generation:

### 1. Dataset & Tokenization
* **Source:** Uses the `cfilt/iitb-english-hindi` dataset (approx. 1.6M Hindi sentences).
* **Extraction:** Implements a custom extraction logic to isolate Hindi text from the translation pairs.
* **Tokenizer:** Uses a **Character-level tokenizer** (vocab size: ~524) instead of BPE. This is simpler and effective for learning Devanagari script patterns without complex preprocessing.

### 2. Model Architecture (GPT-2 Small)
* **Parameters:** ~85M - 124M (Variable due to smaller vocab size).
* **Layers:** 12
* **Heads:** 12
* **Embedding Dim:** 768
* **Context Length:** 1024 tokens (Standard GPT-2 window).

### 3. Training Optimization (Colab T4 Compatible)
To fit a 124M model on a standard Tesla T4 (16GB) without OOM errors, the configuration was specifically tuned:
* **Batch Size:** Reduced to `4` (to fit VRAM).
* **Gradient Accumulation:** Increased to `120` to maintain a healthy effective batch size (480 samples/step).
* **Compilation:** Disabled (`compile = False`) to avoid T4 compatibility warnings and overhead.

---

## 📂 Project Structure

Files added or modified for this project:

```text
nanoGPT/
├── data/
│   └── hindi/              # Stores the processed binary data
│       ├── train.bin
│       └── val.bin
├── config/
│   └── train_hindi_large.py # Custom training config for Hindi
├── prepare_hindi.py         # Script to download & tokenize IITB data
└── train.py                 # (Standard nanoGPT training script)
````

## 🛠️ Quick Start

### 1\. Install Dependencies

```bash
pip install torch numpy datasets tqdm
```

### 2\. Prepare the Data

Run the custom script to download the dataset, extract Hindi text, and tokenize it.

```bash
python prepare_hindi.py
```

*Output: Saves `train.bin` and `val.bin` to `data/hindi/`.*

### 3\. Train the Model

Run the training using the custom configuration file.

```bash
python train.py config/train_hindi_large.py
```

### 4\. Generate Text (Inference)

Once trained, you can sample from the model:

```bash
python sample.py --out_dir=out-hindi-large
```

-----

## 📊 Performance Notes

  * **Hardware:** Trained on NVIDIA Tesla T4 (Google Colab).
  * **Training Time:** \~4-5 hours for initial convergence.
  * **Loss:** Typical validation loss starts around 6.6 and should drop below 3.0 for coherent Hindi text generation.

-----

## 📚 Citations

This project utilizes the **IIT Bombay English-Hindi Parallel Corpus**. If you use this code or the associated models for your research, please cite the corpus as follows:

**Standard Citation:**

> Anoop Kunchukuttan, Pratik Mehta, Pushpak Bhattacharyya. The IIT Bombay English-Hindi Parallel Corpus. Language Resources and Evaluation Conference. 2018.

**BibTeX:**

```bibtex
@inproceedings{kunchukuttan-etal-2018-iit,
    title = "The {IIT} {B}ombay {E}nglish-{H}indi Parallel Corpus",
    author = "Kunchukuttan, Anoop  and
      Mehta, Pratik  and
      Bhattacharyya, Pushpak",
    booktitle = "Proceedings of the Eleventh International Conference on Language Resources and Evaluation ({LREC} 2018)",
    month = may,
    year = "2018",
    address = "Miyazaki, Japan",
    publisher = "European Language Resources Association (ELRA)",
    url = "[https://aclanthology.org/L18-1548](https://aclanthology.org/L18-1548)",
}
```

## 🙏 Acknowledgements

  * [Andrej Karpathy](https://github.com/karpathy) for the elegant nanoGPT codebase.
  * [IIT Bombay](https://www.cfilt.iitb.ac.in/iitb_parallel/) for the English-Hindi Parallel Corpus.