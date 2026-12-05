# Holm family (20 McNemar comparisons)

All exact McNemar tests corrected together with Holm in the paper (Sec. 3.6). Produced by Part 10 of updated_Experiment.ipynb.
Not in the family (reported as secondary/exploratory, labelled in the text): S4L vs S4, S5R vs S4L, S5R vs S5, description-only vs no retrieval, all TOST tests, and the answer-present subset tests.

| # | Domain | Comparison | A-only / B-only | p | Holm p |
|---|---|---|---|---|---|
| 1 | biomedical | Node2Vec vs S1 (BFS GraphRAG) | 5 / 148 | 1.2e-37 | 2.4e-36 |
| 2 | biomedical | semantic+structural vs S1 (BFS GraphRAG) | 6 / 150 | 4.1e-37 | 7.9e-36 |
| 3 | biomedical | S5 corrupted vs S1 (BFS GraphRAG) | 8 / 80 | 4.6e-16 | 8.3e-15 |
| 4 | citation | S1 (BFS GraphRAG) vs relation-enriched text (fact sheets) | 57 / 5 | 3.1e-12 | 5.2e-11 |
| 5 | biomedical | S1 (BFS GraphRAG) vs relation-enriched text (fact sheets) | 72 / 13 | 4.6e-11 | 7.4e-10 |
| 6 | biomedical | S5R wrong label vs S1 (BFS GraphRAG) | 5 / 43 | 1.4e-08 | 2.1e-07 |
| 7 | biomedical | S4 entities vs S1 (BFS GraphRAG) | 11 / 48 | 1.2e-06 | 1.7e-05 |
| 8 | biomedical | S4L generic label vs S1 (BFS GraphRAG) | 10 / 42 | 9.1e-06 | 0.00012 |
| 9 | biomedical | +thinking mode vs S1 (BFS GraphRAG) | 30 / 7 | 0.00019 | 0.0023 |
| 10 | biomedical | GraphRAG + text (BFS + passages) vs S1 (BFS GraphRAG) | 10 / 27 | 0.0076 | 0.084 |
| 11 | legal | GraphRAG + text (BFS + passages) vs S1 (BFS GraphRAG) | 16 / 4 | 0.012 | 0.12 |
| 12 | biomedical | +self-consistency vs S1 (BFS GraphRAG) | 21 / 10 | 0.071 | 0.64 |
| 13 | biomedical | +CoT vs S1 (BFS GraphRAG) | 19 / 11 | 0.2 | 1 |
| 14 | biomedical | S2 triples vs S1 (BFS GraphRAG) | 4 / 7 | 0.55 | 1 |
| 15 | citation | S5R wrong label vs S1 (BFS GraphRAG) | 4 / 7 | 0.55 | 1 |
| 16 | biomedical | S3 sentences vs S1 (BFS GraphRAG) | 12 / 9 | 0.66 | 1 |
| 17 | legal | S1 (BFS GraphRAG) vs relation-enriched text (fact sheets) | 10 / 11 | 1 | 1 |
| 18 | citation | S4L generic label vs S1 (BFS GraphRAG) | 3 / 3 | 1 | 1 |
| 19 | legal | S4L generic label vs S1 (BFS GraphRAG) | 4 / 3 | 1 | 1 |
| 20 | legal | S5R wrong label vs S1 (BFS GraphRAG) | 2 / 1 | 1 | 1 |
