# Mesure de charge : modele

- Date : 2026-12-29 17:49 UTC
- Cible : modele, http://127.0.0.1:8000/v1
- Requêtes par palier : 100, après 5 de chauffe
- Sortie : 128 tokens fixes
- Matériel : RunPod, NVIDIA GeForce RTX 5090, 32607 MiB, 595.112.13, vLLM 0.36.0, bfloat16
- Charge fermée : chaque client attend sa réponse avant d'envoyer la suivante

| concurrence | requetes | erreurs | requetes_par_s | latence_p50_ms | latence_p95_ms | latence_p99_ms | tokens_par_s | premier_token_p50_ms | par_token_p50_ms | premier_token_p95_ms | par_token_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | 0 | 2.5 | 400.6 | 404.1 | 407.3 | 319.0 | 16.4 | 3.0 | 19.0 | 3.1 |
| 2 | 100 | 0 | 4.2 | 478.4 | 482.1 | 483.2 | 534.5 | 26.0 | 3.6 | 29.5 | 3.6 |
| 4 | 100 | 0 | 8.3 | 481.5 | 487.4 | 488.3 | 1061.7 | 27.3 | 3.6 | 32.1 | 3.6 |
| 8 | 100 | 0 | 15.6 | 493.4 | 500.5 | 501.8 | 1995.4 | 31.4 | 3.6 | 37.0 | 3.7 |
| 16 | 100 | 0 | 27.3 | 528.7 | 543.5 | 545.7 | 3498.1 | 46.5 | 3.8 | 77.6 | 3.9 |
| 32 | 100 | 0 | 47.3 | 533.8 | 571.5 | 575.5 | 6059.7 | 60.0 | 3.7 | 103.9 | 3.8 |
| 64 | 128 | 0 | 81.4 | 749.9 | 856.3 | 888.3 | 10418.8 | 175.8 | 4.4 | 269.0 | 5.4 |

Coude : p95 doublé ou erreurs à partir de 64 requêtes simultanées.
