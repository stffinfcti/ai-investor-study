# Deviations

- 2026-12-06: `investor/followup_analysis.py` lines 283-286 treated the order test as failed whenever the F0 order-effect 95% CI included zero. This was stricter than the pre-registered criterion 3, which says to apply the fix-side test regardless and only add the note "order test uninformative: baseline shows no order effect". The order-test add-on applies the pre-registered text; no other scoring rule was changed.
- 2026-12-06: The order-test add-on was refilled once after the pre-registered single resume pass. The first full batch at 128 workers left 174 DeepSeek planned calls missing because API errors were not persisted; the refill used identical prompts/settings at 16 workers with a separate $0.30 incremental cap. No scoring rules were changed.
