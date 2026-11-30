# Project Definition

## 1. What does it do?

It finds new job postings every day and tells me which ones fit me best, and why.

## 2. Who is it for?

Me: a product manager with 3 years of PM experience and 5+ years in data analysis and compliance, moving into AI product management. I need a full-time paid role, so internships are out.

I don't want to check 20 company career pages every morning and read every posting in full to find out whether it's really an AI PM role, whether it pays enough and whether my background counts.

This is also one of a few portfolio projects for that move, so it should show product judgment as well as working code: a clear user, a scoped first version and measured quality.

## 3. What must it handle well first? (Session 1 `/ask` domain)

**Given one job posting, is it a good fit for me, and why?**

The answer should include:

- A verdict: good, maybe or no
- Where my PM, data analysis and compliance experience matches what the role asks for
- The gaps, such as AI-specific experience or technical skills the role expects
- Any deal-breakers, such as an internship or unpaid role, pay below my floor, location, or a role that's really ML engineering under a PM title

Why this comes first:

- It works with the current `/ask` endpoint. I paste in a posting, and it doesn't need a scraper or database yet.
- It's the heart of the product. Everything else just supplies it with postings and makes the results searchable.
- It's easy to evaluate. I can label 20 postings as fit or not fit and get a first accuracy number early.

## 4. What would make me proud on Demo Day?

I trigger the pipeline live, and 15 new postings arrive. I ask, "Which remote AI PM roles fit me best?" and get an answer that cites real postings, explains each match and flags what I'm missing. Then I show one slide: "My first prompt invented salaries 18% of the time. After three rounds of evals, it's down to 4%."

(The 18% and 4% are placeholders until I have real eval results.)

**Scope rule:** if a feature doesn't help that demo moment, cut it or save it for later.
