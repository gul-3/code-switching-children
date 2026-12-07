# Code-switching in bilingual children's speech

Course project for Cognitive Models of Language Learning. Team: Gül Karabaş, Violeta Sandu, Sofia Sinisalmi.

We classify each child utterance as `same` (language of the context), `other` (whole utterance in the other language) or `mixed` (both languages), and compare lexical and grammatical features.

## Running it

The corpora are not included. Download Hoff, FerFuLice, Deuchar and Pérez-Bazán from the CHILDES Bilingual collection on TalkBank and unzip them into `data/` (`data/Hoff/`, `data/FerFuLice/`, `data/Deuchar/`, `data/Perez/`).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python scripts/build_dataset.py
.venv/bin/python scripts/make_split.py
.venv/bin/python scripts/tag_pos.py
.venv/bin/python scripts/run_models.py
.venv/bin/python scripts/error_analysis.py
.venv/bin/python scripts/direction_analysis.py
```
