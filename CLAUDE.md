# AI Engineering Project

A job-postings pipeline that finds AI PM roles and judges how well each one fits its owner. What it does and how far it goes are in `PROJECT.md`. What counts as a fit is defined in `FIT_RUBRIC.md`.

## Information controls

This repository is on GitHub, so treat everything committed as public. The owner's **personal data** lives only on this machine:

| Personal data                                   | Where it lives                    | Committed stand-in                       |
| ----------------------------------------------- | --------------------------------- | ---------------------------------------- |
| Career profile: employers, outcomes, preferences | `profile.md` (gitignored)         | `profile.example.md`, with placeholders  |
| Salary floor                                    | `SALARY_FLOOR` in `.env` (gitignored) | An empty `SALARY_FLOOR=` in `.env.example` |
| API keys                                        | `.env`                            | Empty values in `.env.example`           |

Rules for personal data:

- **Read it at runtime.** Code loads `profile.md` and `SALARY_FLOOR` when it runs. Source files, prompts kept in the repo, docs and commit messages refer to them by name and never quote their values.
- **Committed examples use placeholders or made-up data.** This covers test fixtures, eval sample outputs, README snippets and `profile.example.md`. Tests use fakes for Claude, OpenAI and Pinecone, and a fake profile, so they run offline without keys.
- **The Anthropic API is the only place it goes.** The fit check sends the profile to Claude, and nowhere else receives it. Log request metadata such as status codes, timing and token counts, never the prompt text, profile or salary.
- **Ingest only job postings.** `/ingest` sends document text to OpenAI for embeddings and stores it in Pinecone or Chroma. Never ingest `profile.md`, the salary floor or anything containing them.
- **Eval artifacts hold scores, labels and posting IDs.** Saved eval runs record verdicts, metrics and prompt versions, without the profile text or salary floor.
- **Check before every commit.** Run `git status` and confirm that `profile.md`, `.env` and any file containing their contents are absent from what's being committed. If a new kind of personal data appears, add it to the table above and to `.gitignore` in the same change.

## Checking changes that depend on Claude's answers

- **One run proves nothing.** Run any check of what Claude answers (refuse, answer, cite) at least 3 times before calling a prompt or retrieval change fixed. Single runs flip.
- **Debug the Streamlit page with its own request.** Send `/ask` exactly the JSON `demo_page.py` sends, or run the page with Streamlit's `AppTest` against the live `API_URL`, and ask for the page's "Raw JSON response" before guessing.
