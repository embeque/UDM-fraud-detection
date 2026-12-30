# Ethics, fairness and limitations

This note supports Section 11 of `reports/report.md`. All numbers below come from
files written by the project code in `reports/results/` or from the frozen
artifacts in `models/`; no real customer, bank or card data was used.

## 1. The main ethical risk: false positives

A false positive is a legitimate transaction sent to **Review** or **Block**. A
blocked genuine transaction can stop an urgent family transfer, a rent or fee
payment or a cash-out when the customer needs money. A review delays the
transaction and costs staff time even when the transaction is later approved.
Repeated false positives can also make customers distrust the wallet.

The cost table in `src/config.py` states these assumptions in PKR:

| Actual class | Decision | Assumed cost (PKR) |
|---|---|---:|
| Fraud | Approve | transaction amount |
| Fraud | Review | 100 |
| Fraud | Block | 0 |
| Legitimate | Approve | 0 |
| Legitimate | Review | 100 |
| Legitimate | Block | 500 |

On the held-out test split (`reports/results/test_decision_comparison.csv`), the
frozen combined system sent **314 of 5,880 legitimate rows** to Review or Block
(5.34% false-positive rate): 302 were sent to Review and 12 were blocked. It
sent 356 of 6,000 rows to Review (5.93%) and blocked 74 (1.23%) overall. On
validation the combined system had a 6.27% review rate and 1.13% block rate.
The combined system caught 116 of 120 test fraud rows (recall 0.9667), compared
with 114 for model only.

The validation threshold search chose `t_review = 0.09` and `t_block = 0.64` to
minimise total cost under the stated assumptions. Under those assumptions,
model only was slightly cheaper on test (PKR 60,397 versus PKR 62,817 for model
plus rules), while the rules caught two more fraud rows and caused more false
positives. This trade-off is reported openly rather than hidden behind accuracy.

## 2. Human review, appeal and transparency

- **Review is a human decision, not an automatic accusation.** A reviewer should
  check identity and context before taking action. A customer should be able to
  contact support, verify a transaction or confirm a genuine emergency.
- **Blocked transactions need a clear appeal route.** The project cannot build a
  full production appeal system, but it demonstrates the necessary explanation:
  every row, including Approved rows, gets a plain-English `reason` listing the
  model score against both thresholds and every fired rule.
- **Explainability for staff and customers.** `predict.py` and the Streamlit
  dashboard call the same scoring function and show `fraud_score`, `decision`,
  `rules_fired` and `reason`, so the same explanation can be used in an audit
  log or support conversation.
- **Human oversight.** Rules can only escalate a model decision; the final
  decision and reason are visible. A real deployment should log who reviewed or
  overrode each decision and monitor outcomes over time.

## 3. Fairness across groups

The synthetic data has no gender, income or other protected attribute. Fairness
is therefore checked on available proxy groups: city, channel and account age.
`scripts/fairness_fpr.py` applied the frozen model and thresholds to the
held-out test split without changing them. The false-positive rate (FPR) is the
share of legitimate rows in a group that were flagged as Review or Block. The
full table is saved in `reports/results/test_fairness_fpr.csv`.

| Dimension | Group | Legitimate rows | Legitimate flagged | False-positive rate |
|---|---|---:|---:|---:|
| City | Bahawalpur | 728 | 31 | 4.26% |
| City | Faisalabad | 498 | 32 | 6.43% |
| City | Gujranwala | 351 | 14 | 3.99% |
| City | Hyderabad | 338 | 23 | 6.80% |
| City | Islamabad | 389 | 24 | 6.17% |
| City | Karachi | 741 | 41 | 5.53% |
| City | Lahore | 1,248 | 66 | 5.29% |
| City | Multan | 407 | 31 | 7.62% |
| City | Peshawar | 252 | 9 | 3.57% |
| City | Quetta | 252 | 14 | 5.56% |
| City | Rawalpindi | 282 | 7 | 2.48% |
| City | Sialkot | 332 | 19 | 5.72% |
| City | missing | 62 | 3 | 4.84% |
| Channel | agent | 1,632 | 54 | 3.31% |
| Channel | app | 3,507 | 211 | 6.02% |
| Channel | missing | 59 | 4 | 6.78% |
| Channel | ussd | 682 | 45 | 6.60% |
| Account age | new (<7 days) | 34 | 5 | 14.71% |
| Account age | established (>=7 days) | 5,846 | 309 | 5.29% |

Interpretation and limits:

- City assignments in Experiment A are synthetic, not real customer locations.
  The missing-city and missing-channel rows are kept as separate labels so raw
  missingness is visible, while the pipeline imputes them before scoring.
- City FPR ranges from 2.48% to 7.62% and channel FPR from 3.31% to 6.60%.
  Several groups are small, so these differences are noisy and descriptive only.
- New accounts have a much higher FPR (14.71%, 5 of 34 legitimate new-account
  test rows) than established accounts (5.29%). This is a real fairness concern:
  rule R08 and the model both treat new accounts cautiously. With only 34
  legitimate new-account test rows, the estimate is uncertain, but it should be
  monitored and mitigated in a real deployment.
- No group-specific threshold was tuned on test. Any mitigation must be chosen on
  validation data and justified by the business, not tuned to the held-out test.

## 4. Privacy and data protection

- **Experiment A** is entirely synthetic and contains no personal data.
- **Experiment B (PaySim)** is a public, simulated dataset under CC BY-SA 4.0,
  cited in the report and README. No real customer data was downloaded or
  stored.
- The saved history snapshot (`models/history_snapshot.csv`) is label-free, but
  in production transaction histories, device IDs and receiver IDs would still
  be personal data. A real system would need access control, encryption,
  retention limits, data minimisation and an audit log.
- The dashboard and `predict.py` do not send data to external services; they
  score locally with the saved model and snapshot.

## 5. Limitations and synthetic-data risks

- **Synthetic data is easier than reality.** The generator encodes five fraud
  patterns and realistic overlap, but real fraud is more varied. The Experiment A
  test PR-AUC of 0.8142 should not be treated as expected performance on a real
  mobile wallet.
- **Random split can mix bursts.** The required random stratified split can put
  parts of one burst or mule episode into different splits. The split is kept as
  required, but this is a limitation; a time-based out-of-time evaluation should
  be added in future work.
- **Cost assumptions are hypothetical.** Review cost 100 PKR and legitimate block
  cost 500 PKR are stated assumptions. The sensitivity analysis
  (`reports/results/review_cost_sensitivity.csv`) gives validation cost PKR
  31,500 at review cost 50, PKR 50,911 at 100 and PKR 87,411 at 200, with the
  chosen thresholds changing.
- **Rule coverage.** R09 never fired on the generated data (the maximum
  new-receiver `amount_to_balance` was 0.8972, below 0.9) and R08 fired once on
  test. Both stay as unit-tested safety rules and this gap is reported honestly.
- **PaySim benchmark is weaker.** Test PR-AUC was 0.4985 with the four balance
  columns excluded as required. The committed 10,000-row sample contains no
  `isFlaggedFraud` rows, so demo mode shows zeros for that baseline while the
  full run reports 3 validation flags and 0 test flags.
- **Dashboard verification.** The Streamlit app is tested with `AppTest` and a
  headless health check. Manual screenshots remain student tasks and are
  placeholders until replaced; the report must not be marked final while any
  placeholder remains.
- **Student responsibilities.** Confirm instructor approval of PaySim and the
  scenario/Level 2 choice, add the repository link, record the final code commit
  hash, take real screenshots and rehearse the viva.
