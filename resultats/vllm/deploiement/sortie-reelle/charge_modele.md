# Mesure de charge : modele

- Date : 2026-12-29 17:49 UTC
- Cible : modele, http://127.0.0.1:8000/v1
- Requêtes par palier : 100, après 5 de chauffe
- Sortie : JSON contraint
- Matériel : RunPod, NVIDIA GeForce RTX 5090, 32607 MiB, 595.112.13, vLLM 0.36.0, bfloat16
- Charge fermée : chaque client attend sa réponse avant d'envoyer la suivante

| concurrence | requetes | erreurs | requetes_par_s | latence_p50_ms | latence_p95_ms | latence_p99_ms | tokens_par_s | premier_token_p50_ms | par_token_p50_ms | premier_token_p95_ms | par_token_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | 0 | 8.4 | 121.8 | 125.4 | 127.5 | 285.4 | 18.3 | 3.0 | 21.7 | 3.1 |
| 2 | 100 | 0 | 8.8 | 142.2 | 674.8 | 1106.4 | 509.3 | 17.4 | 3.6 | 22.4 | 3.7 |
| 4 | 100 | 0 | 16.1 | 148.3 | 1112.4 | 1161.7 | 967.6 | 20.8 | 3.7 | 30.2 | 3.9 |
| 8 | 100 | 0 | 26.7 | 162.4 | 760.8 | 1236.9 | 1641.7 | 26.6 | 3.9 | 37.6 | 4.2 |
| 16 | 100 | 0 | 39.3 | 186.1 | 869.8 | 1245.1 | 2279.5 | 35.2 | 4.3 | 58.1 | 4.7 |
| 32 | 100 | 0 | 53.2 | 226.6 | 1344.7 | 1433.7 | 3748.3 | 53.2 | 4.6 | 101.2 | 5.7 |
| 64 | 128 | 0 | 68.4 | 353.3 | 1189.5 | 1544.7 | 4487.2 | 115.5 | 6.3 | 277.1 | 7.5 |

Coude : p95 doublé ou erreurs à partir de 2 requêtes simultanées.
