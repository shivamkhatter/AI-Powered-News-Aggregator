# AI-Powered News Aggregator

An intelligent news aggregation platform that fetches real-time news articles, generates multi-perspective summaries, and enables users to ask follow-up questions using Retrieval-Augmented Generation (RAG).

## Features

- Real-time news fetching using NewsAPI
- API response caching to reduce API usage
- Left, Right, and Neutral news summaries
- RAG-powered follow-up questioning
- Prompt engineering for improved responses
- Fake news detection using fine-tuned DistilBERT

## Tech Stack

- Python
- NewsAPI
- Hugging Face Transformers
- RAG
- NLP
- Streamlit

## Project Structure

- `news_analysis_app.py` - Main application
- `Finetuning/` - Fine-tuning experiments and tokenizer files
- `config_example.yaml` - Example configuration

## Future Improvements

- Personalized recommendations
- Multi-language support
- Enhanced fact-checking
