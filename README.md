# Text Summarizer

A web application that summarizes informal conversations using a fine-tuned T5-small model. The project combines Hugging Face Transformers, PyTorch, FastAPI, and a lightweight HTML interface.

Users can enter a chat or dialogue, and the application generates a concise summary through a REST API.

## Overview

The model was fine-tuned on the SAMSum dataset for dialogue summarization. A FastAPI backend loads the saved model and tokenizer, processes the submitted text, and returns the generated summary.

The project includes:

- A fine-tuned T5-small model
- A FastAPI web server
- A browser-based interface
- Data preparation and training code
- ROUGE evaluation results
- Interactive API documentation

## Features

- Summarizes English conversations and chat-style text
- Provides a simple web interface
- Supports REST API requests
- Cleans HTML, URLs, line breaks, and extra whitespace
- Uses CUDA automatically when available
- Includes Swagger and ReDoc documentation

## Technology

- Python
- PyTorch
- Hugging Face Transformers
- T5-small
- FastAPI
- Uvicorn
- Pydantic
- HTML, CSS, and JavaScript
- SAMSum dataset
- ROUGE evaluation

## Model Evaluation

The fine-tuned model was evaluated on the cleaned SAMSum test data.

| Metric | F-measure |
| --- | ---: |
| ROUGE-1 | 48.42 |
| ROUGE-2 | 24.30 |
| ROUGE-L | 40.04 |

## Project Structure

```text
text-summarizer/
├── app.py
├── index.html
├── requirements.txt
├── README.md
├── data/
│   ├── samsum-train.csv
│   ├── samsum-validation.csv
│   └── samsum-test.csv
├── models/
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── src/
    ├── main.ipynb
    └── results/
```

## Requirements

- Python 3.9 or later
- Python virtual environment
- Pip
- Internet connection during initial dependency installation
- CUDA GPU is optional

## Installation

Clone the repository:

```bash
git clone https://github.com/CodeByAzeem/text-summarizer.git
cd text-summarizer
```

Create a virtual environment:

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The fine-tuned model is already stored in the `models` directory.

## Running the Application

From the project root, start the server:

```bash
uvicorn app:app --reload
```

Then open:

- Web interface: http://127.0.0.1:8000
- Swagger documentation: http://127.0.0.1:8000/docs
- ReDoc documentation: http://127.0.0.1:8000/redoc

## API

### Summarize a Dialogue

**Endpoint**

```text
POST /summarize
```

**Request body**

```json
{
  "dialogue": "Amanda: I baked cookies. Do you want some?\nJerry: Sure!\nAmanda: I'll bring you some tomorrow."
}
```

**Response**

```json
{
  "summary": "Amanda baked cookies and will bring Jerry some tomorrow."
}
```

**cURL example**

```bash
curl -X POST http://127.0.0.1:8000/summarize \
  -H "Content-Type: application/json" \
  -d "{\"dialogue\":\"Amanda: I baked cookies. Do you want some?\\nJerry: Sure!\"}"
```

## Training

The training notebook is located at [`src/main.ipynb`](src/main.ipynb).

The notebook:

1. Loads the SAMSum train, validation, and test CSV files.
2. Removes rows containing missing dialogue or summary values.
3. Removes HTML tags, URLs, replacement characters, line breaks, and extra spaces.
4. Removes validation and test dialogues that appear in the training set.
5. Adds the `summarize: ` prefix to each dialogue.
6. Tokenizes dialogues with a maximum length of 512 tokens.
7. Tokenizes summaries with a maximum length of 128 tokens.
8. Fine-tunes T5-small using `Seq2SeqTrainer`.
9. Keeps the checkpoint with the lowest validation loss.
10. Generates summaries using four-beam search.
11. Calculates and reports ROUGE scores.
12. Saves the model and tokenizer in the `models` directory.

The cleaned and filtered dataset contains:

| Split | Number of samples |
| --- | ---: |
| Training | 14,731 |
| Validation | 769 |
| Test | 776 |

## Training Configuration

| Parameter | Value |
| --- | --- |
| Base model | T5-small |
| Epochs | 6 |
| Learning rate | 3e-4 |
| Scheduler | Linear |
| Warmup steps | 500 |
| Weight decay | 0.01 |
| Training batch size | 16 |
| Evaluation batch size | 16 |
| Seed | 42 |
| Maximum input length | 512 |
| Maximum target length | 128 |
| Number of beams | 4 |

## Summarization Process

The application:

1. Loads the model and tokenizer from `models/`.
2. Uses CUDA if available, otherwise uses CPU.
3. Cleans the input dialogue.
4. Adds the T5 summarization prefix.
5. Truncates input text longer than 512 tokens.
6. Generates a summary using beam search.
7. Returns the decoded text in JSON format.

## Retraining the Model

Open [`src/main.ipynb`](src/main.ipynb) in Jupyter Notebook or VS Code and run all cells.

Make sure the SAMSum CSV files are present in the `data` directory. The notebook saves the retrained model and tokenizer to `models/`.

To open the notebook with Jupyter:

```bash
cd src
jupyter notebook main.ipynb
```

## Limitations

- T5-small may miss details in long or complex conversations.
- Input longer than 512 tokens is truncated.
- The model is trained primarily on English informal dialogue.
- Generated summaries can be incomplete or contain inaccuracies.
- CPU inference is slower than GPU inference.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for the full license text.

## Author

[CodeByAzeem](https://github.com/CodeByAzeem)
