# Fit Rubric

This defines what "fit" means for the `/ask` fit check. Claude uses this rubric to judge each posting, and my hand-labeled postings are scored against it. If Claude and I disagree on a posting, either the rubric or the prompt needs to change.

> **Draft.** Items marked **TODO** are decisions I still need to make.

## Who is being matched

A product manager with 3 years of PM experience and 5+ years in data analysis and compliance, moving into AI product management. The full background is in `profile.md`. The committed template is `profile.example.md`.

## Verdicts

### Good

All of these are true:

- **It's a product management role.** The person owns the problem, the requirements, the roadmap and the outcomes. Judge the duties, not the title.
- **There's a real AI, ML or data angle.** The product is AI-powered, the team builds ML or data products, or the role owns AI features, AI platforms or AI governance.
- **The seniority is reachable.** The posting asks for about my level of experience or less, or the requirements are clearly flexible.
- **My background covers most of the must-haves.**
- **There are no deal-breakers.**

### Maybe

The role is worth reading, but something is uncertain:

- It's a real PM role with only a light AI angle, such as a data or analytics product that is starting to add AI features.
- It's an AI PM role with one or two gaps I could reasonably argue around, such as "LLM product experience preferred."
- The seniority is one step above my level, such as a Senior PM role.
- Important information is missing or unclear, such as salary, location or whether the role is remote.

### No

Any of these:

- There's a deal-breaker.
- It isn't a product management role, judged by the duties. Examples include project coordination, sales engineering and pure analyst roles.
- The core of the role requires experience I can't credibly claim, such as a PhD or hands-on ML research.

## Deal-breakers

Any one of these makes the verdict **No**:

- An internship, apprenticeship or unpaid role
- A stated salary whose top end is below my floor (`SALARY_FLOOR` in `.env`)
- A role that is really ML or software engineering under a PM title, where writing production code or training models is a core duty
- A location requirement I can't meet. **TODO:** list the places I can work and say whether hybrid is acceptable.
- Seniority well above reach, such as Director, VP or "8+ years of product management"
- **TODO:** decide whether contract roles and contract-to-hire roles are deal-breakers.
- **TODO:** decide whether a required security clearance is a deal-breaker.

## Signals that raise fit

- A regulated industry, such as fintech, healthcare, insurance or government, where my compliance background is an advantage
- AI governance, responsible AI, risk or trust and safety product roles
- Data products, analytics platforms or internal data tooling
- Explicit openness to career changers or transferable experience

## Signals that lower fit

- "Must have shipped LLM or GenAI products" as a hard requirement
- A heavy emphasis on technical depth over product judgment, such as "must be able to fine-tune models"
- A deeply consumer-growth focus with no data, AI or regulatory angle

## Rules for unclear cases

- **Missing salary:** don't penalize it. Note it under `gaps` so I can check it.
- **Title and duties disagree:** go by the duties.
- **Torn between two verdicts:** choose the better one, so Maybe over No and Good over Maybe. Missing a good role costs me more than reading one extra posting. This is a product decision, so revisit it if the digest gets too noisy.

## What each output field must contain

| Field          | Contents                                                                                                                     |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `verdict`      | `good`, `maybe` or `no`, following the definitions above                                                                     |
| `summary`      | One sentence explaining the verdict                                                                                          |
| `matches`      | Specific places where my background meets a stated requirement. Each one must point to something in both the posting and my profile. |
| `gaps`         | Requirements I don't clearly meet, plus missing information that matters, such as salary                                    |
| `dealbreakers` | Only items from the deal-breaker list above. Leave it empty if there are none. Never invent new ones.                        |
