# Deviations

- 2026-12-06: `investor/followup_analysis.py` lines 283-286 treated the order test as failed whenever the F0 order-effect 95% CI included zero. This was stricter than the pre-registered criterion 3, which says to apply the fix-side test regardless and only add the note "order test uninformative: baseline shows no order effect". The order-test add-on applies the pre-registered text; no other scoring rule was changed.
