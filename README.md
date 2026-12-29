# AI rate matching for bills of quantities

Construction items are worded differently in every BOQ. This app finds the matching item in your rate dataset, converts the unit and writes the rate into your Excel file.

## Setup (Python 3.11)
    python3.11 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cd rate-matching-system/backend
    echo "OPENAI_API_KEY=your-key" > .env
    uvicorn server:app --port 8000     # then open http://127.0.0.1:8000

Matching calls the OpenAI API, which is paid. Never commit `.env`.

## Usage
1. Upload a rate dataset (Excel or CSV with `description`, `unit`, `rate`).
2. Upload a BOQ (`.xlsx` with `description`, `unit`; `rate` optional).
3. Download the file with rates filled in.

## How a line is matched
Descriptions are normalised, scored as 0.7 × embedding similarity (all-MiniLM-L6-v2) + 0.3 × fuzzy text score, and the best few go to `gpt-3.5-turbo`, which picks one or none. Answers are cached.

## Tests
    pip install pytest && pytest tests

The OpenAI call is stubbed, so tests cost nothing. They check the plumbing, unit conversion and error messages, **not** matching accuracy.

## Limitations
- No labelled evaluation set, so matching accuracy is unknown.
- Units convert only within area (sqm, sft), length (mtr, rft) and volume (cum, cft). Otherwise the rate is left blank.
- No sign-in. Run it on your own computer only.
