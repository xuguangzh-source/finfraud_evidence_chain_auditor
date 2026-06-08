# Limitations

1. **Synthetic data only.** The repository does not use real company filings, banking transactions, investor data, or customer data.
2. **Simplified fraud mechanisms.** Fraud labels are generated from hidden synthetic risk patterns. Real fraud behavior is more adaptive and may involve strategic concealment.
3. **Simplified text features.** Disclosure indicators are numeric proxies rather than features extracted from full filings or audit reports.
4. **Static network features.** The current prototype uses aggregated transaction-network indicators and does not model temporal graph evolution.
5. **Illustrative audit utility.** The cost-sensitive utility function is designed for research comparison and should not be treated as a universal financial-risk objective.
6. **No production deployment.** The repository omits authentication, privacy controls, model monitoring, secure data pipelines, and compliance review.

# Future work

- Replace synthetic disclosure indicators with features extracted from public filings.
- Add temporal graph features to capture changes in counterparty networks.
- Add drift detection for changing fraud patterns.
- Compare against unsupervised anomaly detection and semi-supervised methods.
- Add local explanation reports for each alert.
- Validate the budgeted audit policy using domain-specific cost assumptions.
