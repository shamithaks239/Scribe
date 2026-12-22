# Scribe
Scribe: ask questions about any YouTube video. A RAG pipeline (transcript, FAISS, MiniLM embeddings) feeds a Llama 3.2 3B model, LoRA fine-tuned with Unsloth to answer from context or say "I don't know". Streamlit UI.


# Scribe: Your YouTube videos doubt solver

Paste a YouTube link, ask a question, and get an answer based only on that video's transcript. Scribe combines **Retrieval-Augmented Generation (RAG)** with a **LoRA fine-tuned Llama 3.2 3B** model, and runs entirely on a free Google Colab GPU with no API keys.

This is a beginner project to learn how RAG and fine-tuning work together.

## How it works

```
YouTube link -> transcript -> split into chunks -> embed (MiniLM) -> FAISS index
                                                                        |
Question -> retrieve top 4 chunks -> prompt + chunks -> fine-tuned Llama -> answer
```

| Part | What it does |
|---|---|
| **RAG** | Fetches the transcript, splits it (1000 chars, 200 overlap), embeds the chunks with `all-MiniLM-L6-v2`, stores them in FAISS, and retrieves the 4 most similar chunks per question |
| **LLM** | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit`, an open-weight model run locally in 4-bit |
| **Fine-tuning** | LoRA (r=16) with Unsloth and TRL's `SFTTrainer`, trained only on the assistant's answers |
| **UI** | A simple Streamlit app served from Colab through a Cloudflare tunnel |

## Why fine-tune?

RAG supplies the *knowledge* (the video). Fine-tuning shapes the *behaviour*: answer only from the given context, and say **"I don't know based on this video."** when the answer isn't there. The model does not memorise any video.

**Training data (about 2,500 examples)**
- 2,000 answerable examples from [`neural-bridge/rag-dataset-12000`](https://huggingface.co/datasets/neural-bridge/rag-dataset-12000)
- 500 unanswerable examples from [`rajpurkar/squad_v2`](https://huggingface.co/datasets/rajpurkar/squad_v2), relabelled with the refusal answer
- 100 examples held out for testing

## Results

Evaluated on 30 held-out examples (a small sample, so treat this as indicative only).

| Model | Correct refusals | Wrong refusals |
|---|---|---|
| Base Llama 3.2 3B | <X/Y> | <X/Y> |
| Fine-tuned | <X/Y> | <X/Y> |

## Run it

1. Open `scribe_colab.ipynb` in Google Colab.
2. Set **Runtime > Change runtime type > T4 GPU**.
3. Run all cells through Part 3. This builds the RAG pipeline, fine-tunes the model, compares before and after, and saves the adapter to `scribe_lora/`.
4. Run the `%%writefile app.py` cell, then **Runtime > Restart session** to free GPU memory.
5. Run the last two cells and open the `trycloudflare.com` link they print.

`app.py` needs a GPU and the saved `scribe_lora/` folder, so it will not run on a laptop without an NVIDIA GPU.

## Project structure

```
scribe_colab.ipynb   # RAG, fine-tuning, evaluation, app launcher
app.py               # Streamlit app
scribe_lora/         # LoRA adapter (created by the notebook)
```

## Tech stack

Python, LangChain, FAISS, Hugging Face (Transformers, Datasets, sentence-transformers), Unsloth, TRL, Streamlit

## Limitations

- Broad requests like "summarize the video" work poorly, because only 4 chunks reach the model.
- YouTube often blocks caption requests from Colab. The app lets you upload a `.txt` transcript as a fallback.
- Only English captions are fetched, and the embedding model is mainly suited to English.
- A 3B model is much weaker than large hosted models and can still make mistakes.
- The evaluation set is small, and refusals are detected by a simple phrase match.

## Possible improvements

- Add a reranker or a larger `k`, and map-reduce summarisation for whole-video summaries
- Show timestamps for the retrieved chunks
- Evaluate on questions written about real videos
- Support more languages

## Acknowledgements

- [CampusX](https://www.youtube.com/@campusx-official) RAG tutorials, which this project builds on
- [Unsloth](https://github.com/unslothai/unsloth)
- Dataset authors at Neural Bridge and the SQuAD team
