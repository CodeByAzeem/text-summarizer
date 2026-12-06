from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title='Text Summarizer', description='Text Summarization using T5', version='1.0')

model = T5ForConditionalGeneration.from_pretrained(r'./models')
tokenizer = T5Tokenizer.from_pretrained(r'./models')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

templates = Jinja2Templates(directory='.')

class DialogueInput(BaseModel):
    dialogue: str

def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.replace('\ufffd', ' ').replace('\r\n', ' ').replace('\n', ' ')
    text = re.sub(r'<[^>]*>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

def summarize_dialogue(dialogue: str) -> str:

    dialogue = clean_text(dialogue)

    inputs = tokenizer(
        'summarize: ' + dialogue,
        padding='max_length',
        max_length=512,
        truncation=True,
        return_tensors='pt'
    ).to(model.device)

    targets = model.generate(
        **inputs,
        max_new_tokens=100,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3
    )

    summary = tokenizer.decode(
        targets[0],
        skip_special_tokens=True
    )

    return summary

# API Endpoints
@app.get('/', response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name='index.html')

@app.post('/summarize')
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {'summary': summary}