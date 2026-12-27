# PauseUPI
Detects payments that may be made under a scammer's pressure (authorised push payment fraud).

## Run
    pip install -r requirements.txt
    python core.py          # train and print results
    streamlit run app.py    # dashboard

## Concepts
- Fintech: UPI payments, payee age, fixed deposits, cooling-off friction, false-alarm budget
- AI/ML: imbalanced classification, three model comparison, train/validation/test split,
  PR-AUC, threshold selection, simple feature-replacement explanations

## How it works
Synthetic payments -> 3 models -> best one by validation PR-AUC -> threshold set for about
2% false alarms -> risk score, reasons and action (allow / ask / pause).

## Limitations (say these in your viva)
- All data is synthetic and the scam patterns are hand-written, so scores are optimistic.
- A real app may not be allowed to read call status. This needs user consent.
- The risk score is not a calibrated probability.
- Genuine emergencies can look like scams, so the system adds friction and does not block forever.

## Future work
Real anonymised data, payee network (mule account) graph features, user testing of warnings.
## Terminal version
If scikit-learn is unavailable, run:

    python pauseupi_terminal.py

This version uses logistic regression written with NumPy and has no dashboard.
