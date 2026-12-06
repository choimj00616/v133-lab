"""LLM research assistants of the lab (2026-12-06, user request "use AI more in the lab").

Jobs (``python -m lab.ai.run <job>``), all **advisory**: they write documents to ``docs/`` and post a
short note to the comms board; none of them changes an engine, a gate, a ledger or a cost.

  postmortem   (4-5) weekly forward-paper attribution of the old system's 1d books + LLM analysis
  literature   (6)   weekly paper scout (web search) -> testable hypotheses for our ingredients
  ingredients  (4)   weekly new-ingredient proposals (spec only; adding one needs pre-registration)
  diagnose     (7)   every 30 min: new problems (lab watchdog, old-system cycle errors, failed
                     units) -> LLM diagnosis note (never applied automatically)
  report       (8)   weekly performance PDF to docs/ (served by the lab dashboard /docs)

What the model sees: formulas, selection-region / forward-paper aggregates, logs.  Never the
holdout, the sealed region, US validation numbers, credentials or personal data.
"""
