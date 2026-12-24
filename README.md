# Ollama apps - local serving and inference

A local Ollama project with a minimal Python chat demo and a Streamlit app for managing and searching a personal race calendar. Both use Gemma 4 E2B (`gemma4:e2b`) running on your machine.

## Setup

Install [Ollama](https://ollama.com/download) and start it. Then run these commands from the project folder:

```bash
ollama pull gemma4:e2b
python3 -m venv .venv
.venv/bin/python -m pip install -U ollama streamlit
```

Downloading the model and installing dependencies require internet access. Once set up, the apps run locally without an Ollama API key or web search.

## Run the terminal demo with building an application

```bash
.venv/bin/python app.py
```

Enter a question at the prompt. The script sends it to your local Ollama server, prints the reply, and exits.

## Run the race finder custom app that uses tool calling

```bash
.venv/bin/python -m streamlit run race_app.py --server.address 127.0.0.1
```

Open the local address printed in the terminal.

- **My Races:** Add a race or select a saved race to edit or delete it. Deletion requires confirmation. The form validates fields before saving. Dates can be entered as `YYYY-MM-DD`, `YYYY-MM`, or `YYYY`, or left blank. Distance accepts values like `Half`, `13.1 mi`, `10K`, or `12K or 15K`. Bare numbers mean miles; enter the actual distance for an ultra, such as `50K`.
- **Race Chat:** Ask “When is my next half marathon?” or “What half marathons do I have in New York City in 2027?” The app routes the question and gets lookup filters from Gemma when needed. Python calls `find_races` against the saved list and formats the results. Expand **Tool calls** to inspect the filters and matches. General questions, like “How long is a marathon?”, go to Gemma without a race lookup.

Race Chat only searches saved entries. It cannot discover or verify live race listings.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Minimal one-question Ollama demo |
| `race_app.py` | Streamlit interface, chat routing, validation, and race lookup |
| `races.json` | Local race list; the app starts with an empty list if this file is missing |
| `.streamlit/config.toml` | Streamlit theme settings |

If you share this project, review `races.json` first and leave out any personal race plans you want to keep private.
