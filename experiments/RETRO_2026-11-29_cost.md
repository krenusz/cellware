# Retro 2026-11-29: token burn (process retro)

Bence: "thats a really huge mistake you did with the token burn!!!! do a retro and put pc to sleep"

Scope: how the session spent the plan budget, not the science. A process retro, so lit_gap.py was not run.

## What happened
- **Usage:** the weekly limit reached 59% (Pro plan). This Opus session reached 407k tokens of context, the Sonnet peer session 672k, and the Haiku lookup agent 643k-685k per resume.
- **The work it bought:**
  - QS6-C2 from S0b to a sealed, pre-registered S1;
  - a novelty re-check;
  - a 2,138-line S1 script (not yet committed, not run).

## Causes, largest first
1. **Advisor before every step.** About 15 advisor calls, each forwarding the whole transcript (300-400k tokens) to a stronger model. Several were for routine commits and logs.
2. **One long Opus session.** Every turn re-processed about 400k tokens; dozens of turns.
3. **A long-lived Sonnet peer session.** Six round-trips on one script, each re-reading 600k+ tokens of history. Open questions came back one round at a time (30 choices, then 4 more, then 3 more).
4. **A resumed Haiku agent.** One agent was resumed 8 times for small lookups, each resume carrying about 650k tokens of history.
5. **Raw material read by Opus.** A 290 KB literature dump (about 75k tokens), and long lane reports kept verbatim in context.
6. **Design churn after the script existed.** Three amendments (k rule, validity, m = 5 branch) were found only during script review; a fuller S1 design pass before dispatch would have caught them at once.

## Changes (adopted unless marked)
- **Advisor only at real decision points:** pre-registrations, amendments that change a test, verdicts, sealed looks. Not before routine commits, logs or status reports. Pending Bence's OK, since it narrows his standing rule.
- **Fresh short sessions.** Opus sessions are compacted or restarted at about 150k tokens. Each lookup gets a new Haiku agent, never a resumed one. The Sonnet lane restarts from a one-page brief when its history passes about 200k.
- **No raw dumps into Opus.** Lookup lanes summarise to DOIs plus one line each; Opus reads only matched sentences on request.
- **Batched lane rounds.** A script dispatch asks the lane to return every open choice at once, and design gaps get one full pass before code is written.
- **Cost check:** get_usage at the start of each long task and after every 10 turns, reported in one line.

## State left
- QS6-C2: sealed (2366fd4); S1 pre-registered (12eedc3) with amendments 1-3 (2c48ed3, 37bac03, 38b3928).
- Script, sweep files and workflow edits sit uncommitted in the working tree. The script would now run real stages, held only by approvals.
- Pending with Bence: the cost cuts, and the 11.3 MB cycling-list zip.

Coverage check: 5ea5a9a09ed3 OK
