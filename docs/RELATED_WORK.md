# Related work

## Bias triggers and mitigation in financial text

Papadopoulos, Triantafillos, Venetis Charilaos, John Pavlopoulos, Ion Androutsopoulos, and Sophia Ananiadou. 2026. “Bias Before the Model: Detecting and Removing Cognitive Bias Triggers in Financial Text.” In *Findings of the Association for Computational Linguistics: EMNLP 2026*. https://aclanthology.org/2026.findings-emnlp.1257/

Papadopoulos et al. introduce TriggerBank, 3,006 financial sentences with six injected cognitive-bias triggers, and evaluate whether 11 LLMs can detect those triggers, rewrite them away, and improve sentiment classification. Rewriting generally outperforms instruction-based defenses, while detection remains difficult and chain-of-thought often hurts. Our study also uses controlled financial text and rewriting, but measures dollar allocations across seven news-tone levels with identical facts rather than sentiment labels, checks private reasoning against stated reasons, and tests whether rewritten text still transmits real fact changes.

Tait, James, and Brian Pisaneschi, CFA. 2026. “Managing LLM Bias in Investing: From Detection to Mitigation.” CFA Institute Research and Policy Center, September 10, 2026. https://rpc.cfainstitute.org/research/reports/2026/managing-llm-bias-in-investing

This report combines a workflow-oriented discussion of investment bias with experiments showing that positive or negative framing changes LLM evaluations of identical financial information. It finds that balanced prompts, human intervention, and a separate detection model are more useful than simple bias-awareness instructions. Our study uses news articles rather than framed financial-data presentations, quantifies allocation movement in dollars under exact fact controls, directly evaluates reasoning/final-answer discrepancies, and pre-registers fix success using both tone removal and sensitivity to real facts.

## Unverbalized bias measurement

Arcuschin, Iván, David Chanin, Adrià Garriga-Alonso, and Oana-Maria Camburu. 2026. “Biases in the Blind Spot: Detecting What LLMs Fail to Mention.” arXiv:2602.10117. https://arxiv.org/abs/2602.10117

Arcuschin et al. build an automated black-box pipeline that discovers unverbalized biases by testing generated input variations and checking whether statistically significant behavioral differences are omitted from chains of thought. They evaluate hiring, loan, and university-admissions decisions. Our study shares the central premise that stated reasoning can omit decision-relevant bias, but uses a pre-registered investing manipulation—news tone with identical facts—and compares private reasoning with the final stated reason on the same allocation decisions rather than discovering bias concepts automatically.

## Fake or adversarial news in financial AI systems

Wang, Mengxiao, and Nitesh Saxena. 2026. “Fake News, Real Crashes: Information Injection Attacks on LLM Financial Trading Agents.” arXiv:2610.26438. https://arxiv.org/abs/2610.26438

Wang and Saxena benchmark information-injection attacks against LLM trading agents across five injection vectors and seven event categories over roughly 10,000 decisions on 15 U.S. stocks. Fabricated news is much more effective than prompt injection, and surface credibility cues can matter more than the fake claim itself. Our study does not test fabricated facts or adversarial attacks; it holds facts fixed and isolates tone as the treatment, while separately validating that genuine fact reversals still move allocations.

Zhang, Zeyu, and Bradly C. Stadie. 2026. “One Fabrication Is Enough: A Fake News Article Changes the Forecasts of LLM Forecasting Systems.” arXiv:2611.15102. https://arxiv.org/abs/2611.15102

Zhang and Stadie show that one fabricated retrieved article can reverse most opposing forecasts in stock and prediction-market forecasting systems, with retrieval architectures making deployed systems especially exposed. They also evaluate retrieval-time defenses and show that partially effective defenses can distort clean decisions. Our study differs in threat model and measurement: no facts are fabricated, all article versions are researcher-controlled and fact-identical, and the primary quantity is controlled allocation bias from tone rather than attack success or forecast reversal.

Rizvani, Advije, Giovanni Apruzzese, and Pavel Laskov. 2026. “Adversarial News and Lost Profits: Manipulating Headlines in LLM-Driven Algorithmic Trading.” In *2026 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML)*. https://arxiv.org/abs/2601.13082

Rizvani et al. study human-imperceptible adversarial headline manipulations—Unicode homoglyphs and hidden-text clauses—in an end-to-end algorithmic trading system. They quantify portfolio-level monetary damage, including annual-return reductions up to 17.7 percentage points. Our study instead uses fully visible tone variation in ordinary news prose, isolates tone from facts experimentally, and examines whether models recognize or conceal tone’s causal role in their reasoning.

## What this study adds

This study occupies a different part of the design space: it manipulates news tone over seven levels while preserving the same facts and numbers, measures the effect directly in dollars, compares hidden reasoning with the stated reason for the same decisions, and evaluates pre-registered fixes not only by whether tone effects disappear but also by whether real fact changes still move the allocation. That combination separates debiasing from simple insensitivity to information, a distinction that prior sentiment, framing, unverbalized-bias, and adversarial-news studies do not test in the same allocation setting.

## Verification notes

All titles, authors, venues, years, links, and paper descriptions above were checked against the linked ACL Anthology, CFA Institute, arXiv, publisher, or search-result pages on December 6, 2026. The Zhang and Stadie paper was verified through its arXiv HTML listing; no peer-reviewed venue was verified, so it is cited as an arXiv preprint. The Wang and Saxena paper was likewise verified only as an arXiv preprint.
