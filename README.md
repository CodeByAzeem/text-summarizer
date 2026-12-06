# Text Summarizer (T5-small + SAMSum)

A dialogue summarizer built by fine-tuning `t5-small` on the SAMSum dataset. It takes a chat conversation and generates a short summary. The model is served with a FastAPI backend and a simple web page.

## Details

- **Model:** t5-small
- **Dataset:** SAMSum
- **Training:** PyTorch, Hugging Face Transformers (`Seq2SeqTrainer`)
- **Backend:** FastAPI
- **Evaluation:** ROUGE-1, ROUGE-2, ROUGE-L

## Results

Test set scores:

| Metric  | Score |
|---------|-------|
| ROUGE-1 | 48.42 |
| ROUGE-2 | 24.30 |
| ROUGE-L | 40.04 |

## Project Structure

```
text-summarizer/
├── models/             # fine-tuned T5-small model and tokenizer
├── app.py              # FastAPI app (loads the model, serves the page and API)
├── index.html          # web page where you paste a conversation
├── requirements.txt    # Python dependencies
├── .gitattributes
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/CodeByAzeem/text-summarizer.git
cd text-summarizer
pip install -r requirements.txt
```

## Run the App

```bash
uvicorn app:app --reload
```

Open http://127.0.0.1:8000 in your browser, paste a conversation and click summarize.

FastAPI's interactive API docs are available at http://127.0.0.1:8000/docs.

## API

### `POST /summarize`

**Request**

```json
{
  "dialogue": "Amanda: I baked cookies. Do you want some?\nJerry: Sure!\nAmanda: I'll bring you tomorrow :-)"
}
```

**Response**

```json
{
  "summary": "Amanda baked cookies and will bring Jerry some tomorrow."
}
```

**Example with curl**

```bash
curl -X POST http://127.0.0.1:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"dialogue": "Amanda: I baked cookies. Do you want some?\nJerry: Sure!"}'
```

> The summary above is an example. Replace it with a real output from your model.

## How the Model Was Trained

1. Cleaned the SAMSum data (removed missing values, HTML tags, URLs and extra spaces) and removed validation/test dialogues that also appear in the train set.
2. Added the prefix `summarize: ` to each dialogue and tokenized it (max length 512 for input, 128 for summary).
3. Fine-tuned `t5-small` with `Seq2SeqTrainer` and kept the best checkpoint (lowest validation loss).
4. Evaluated on the test set with beam search (4 beams) and ROUGE.

| Setting | Value |
|---------|-------|
| Epochs | 6 |
| Learning rate | 3e-4 (linear scheduler) |
| Warmup steps | 500 |
| Weight decay | 0.01 |
| Batch size | 16 |
| Seed | 42 |

## Limitations

- `t5-small` is a small model, so summaries of long or complex chats can miss details.
- Inputs longer than 512 tokens are truncated.
- Trained only on English, informal chat conversations.

## Author

[CodeByAzeem](https://github.com/CodeByAzeem)
