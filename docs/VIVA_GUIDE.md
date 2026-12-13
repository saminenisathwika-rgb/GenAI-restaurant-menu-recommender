# Viva guide: how to explain this project

## 30-second pitch
"Customers describe what they want in one sentence. The app extracts diet, budget, spice, cuisine and allergies as
JSON using the Groq LLM, lets the customer correct them, filters the menu **with pandas before the AI**, and then the
AI only chooses among the already-safe dishes. Every dish id it returns is verified against the menu, so it can
never show an invented dish or an allergen the customer avoided. Everything is stored in MongoDB."

## Demo script (3 minutes)
1. Open the app → **Use the sample menu** → show the preview and metrics (calculated by pandas).
2. Type: `I have a nut allergy, non-veg under 400` → **Understand my request** → show the extracted preferences and the raw JSON.
3. Press **Find dishes** → show cards, combo, and the "How the menu was filtered" table.
4. Type `My budget is 20 rupees` → show the clear "no dish fits" message with the cheapest option.
5. Upload a wrong CSV → show the validation error.
6. Open **History (MongoDB)** → show the logged requests, including blocked/invented ids.

## Likely questions
**Why filter before the AI?** Safety and cost. If the AI never sees a nut dish it cannot recommend one, and we send far fewer tokens.

**How do you stop invented dishes?** The AI returns only `item_id`s. Each must be in the candidate set that we built; otherwise it is rejected and logged, and a real filtered dish replaces it. A final pandas check re-verifies what is displayed.

**What if the AI misses an allergy in the sentence?** A regex safety net (`src/allergens.py`) adds allergens found in phrases like "no nuts", "nut allergy", "allergic to X and Y". The user can also correct the preferences in the UI.

**What if allergen data is missing in the CSV?** Blank = "unknown", which is treated as unsafe and hidden when an allergy is declared.

**Why not let the LLM compute totals?** LLMs make arithmetic mistakes. Counts, prices, combo totals and averages are always pandas.

**Hard vs soft filters?** Diet, allergens and budget are never relaxed. Spice and cuisine are relaxed with a visible notice if they leave fewer than 3 dishes.

**Why MongoDB?** Menus are semi-structured documents; we store menus, dishes, request history (with blocked ids), feedback and test runs. It is optional at runtime, the app degrades gracefully.

**How did you test?** 36 offline pytest tests (including a fake LLM that tries to return nut dishes), plus 12 live inputs through the real model recorded in `test-log.md` for two prompt versions.

**What did the prompt change do?** Added 4 few-shot examples. The result is reported honestly in `test-log.md` (helped / same / worse).

**Limitations?** Allergen info is only as good as the CSV; vegan is approximate; budget is treated as the maximum for a single dish and for the main + side combo; 12 live tests is a small sample.

**Security?** Keys only in `.env` / Secrets, `.gitignore` blocks them, no PII stored, Atlas credentials never in code.

## Suggested commit history
1. `chore: project skeleton, requirements, .gitignore, .env.example`
2. `feat: sample menu (64 dishes) and CSV validation`
3. `feat: pandas filters for diet, allergens, budget`
4. `feat: Groq client and preference-extraction prompt`
5. `feat: recommendation pipeline with item_id validation and combo`
6. `feat: Streamlit UI with editable preferences and cards`
7. `feat: MongoDB storage for menus, history and feedback`
8. `test: offline pytest suite and live test runner`
9. `feat(prompts): v2 extraction prompt with worked examples`
10. `docs: README, test log, viva guide`
