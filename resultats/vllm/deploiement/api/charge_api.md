# Mesure de charge : api

- Date : 2026-12-29 17:50 UTC
- Cible : api, http://127.0.0.1:8080
- Requêtes par palier : 100, après 5 de chauffe
- Sortie : réponse complète de l API
- Matériel : RunPod, NVIDIA GeForce RTX 5090, 32607 MiB, 595.112.13, vLLM 0.36.0, bfloat16
- Charge fermée : chaque client attend sa réponse avant d'envoyer la suivante

| concurrence | requetes | erreurs | requetes_par_s | latence_p50_ms | latence_p95_ms | latence_p99_ms |
|---|---|---|---|---|---|---|
| 1 | 100 | 0 | 5.5 | 127.5 | 375.9 | 407.3 |
| 2 | 100 | 0 | 9.4 | 147.4 | 475.5 | 553.6 |
| 4 | 100 | 0 | 18.6 | 154.2 | 444.9 | 513.3 |
| 8 | 100 | 0 | 33.4 | 167.6 | 468.2 | 508.3 |
| 16 | 100 | 0 | 50.7 | 204.9 | 578.9 | 611.8 |
| 32 | 100 | 0 | 69.9 | 252.3 | 656.1 | 717.8 |
| 64 | 128 | 0 | 105.4 | 359.8 | 919.2 | 986.0 |

Coude : p95 doublé ou erreurs à partir de 64 requêtes simultanées.
