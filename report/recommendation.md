# Recommandation : configuration d'inférence sous SLO

## 1. Cible
- Modèle : Qwen2.5-1.5B-Instruct, 512 tokens en entrée, 128 en sortie
- SLO : TTFT p95 <= 500 ms et ITL p95 <= 50 ms
- Marge de qualité : perte moyenne <= 1 point (acc_norm)
- Matériel : RTX A1000 8 Go (WSL2), prix de référence 0,35 $/h (GPU) et 0,30 $/h (CPU), supposés

## 2. Conclusion

**Aucune variante quantisée 4 bits n'est démontrée conforme à la marge de qualité.**
Le test apparié (2000 exemples, 0-shot, serveur vLLM) donne :

| Variante | Perte moyenne acc_norm | IC à 95 % | Verdict |
|---|---|---|---|
| AWQ | -2,05 pts | [-3,18 ; -0,93] | marge dépassée |
| GPTQ | -1,33 pt | [-2,41 ; -0,25] | non tranché |

Deux recommandations, selon la lecture de la marge :

- **Lecture stricte (marge de 1 point non négociable)** : vLLM + FP16,
  0,456 $/M tokens de sortie, concurrence 5 par GPU. C'est la seule
  configuration conforme par construction.
- **Si une perte de 1 à 2 points est acceptable** (décision à prendre
  explicitement, et non après coup) : vLLM + GPTQ W4A16,
  0,203 $/M, soit 2,25 fois moins cher, concurrence 6 par GPU.
  AWQ coûte 0,205 $/M (2,22 fois moins cher) pour une perte plus forte :
  GPTQ lui est préférable sur ces mesures.

## 3. Matrice moteur × quantisation (extrait de report/matrix.csv)

| Moteur | Variante | SLO | C max | TTFT p95 (ms) | ITL p95 (ms) | Débit (tok/s) | $/M sortie | $/M à 40 % | vs vLLM FP16 | acc_norm | Δ qualité (pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM | GPTQ | oui | 6 | 492,2 | 9,99 | 478,76 | **0,203** | 0,508 | ×2,25 | 0,5171 | −1,33, non tranché |
| vLLM | AWQ | oui | 6 | 490,9 | 10,05 | 473,78 | 0,205 | 0,513 | ×2,22 | 0,5099 | −2,05, marge dépassée |
| vLLM | FP16 | oui | 5 | 433,8 | 21,26 | 213,32 | 0,456 | 1,139 | ×1,00 | 0,5304 | référence |
| TGI | AWQ | oui | 4 | 422,0 | 15,92 | 226,86 | 0,429 | 1,071 | ×1,06 | 0,5099 | −2,05, marge dépassée |
| TGI | GPTQ | oui | 4 | 429,1 | 15,84 | 219,19 | 0,444 | 1,109 | ×1,03 | 0,5171 | −1,33, non tranché |
| TGI | FP16 | oui | 4 | 430,4 | 31,40 | 125,79 | 0,773 | 1,932 | ×0,59 | 0,5304 | référence |
| llama.cpp (CPU) | GGUF Q4_K_M | **non** | 0 | 2678,5 (C=1) | 64,03 | 13,59 | 6,132 (hors SLO) | 15,330 | non applicable | non mesuré | non mesuré |

Coût = prix horaire / (débit × 3600) × 10^6, à la concurrence maximale respectant le SLO.
Prix supposés : 0,35 $/h (GPU), 0,30 $/h (CPU). La qualité a été mesurée sur vLLM ;
les lignes TGI reprennent ces valeurs (mêmes poids).

### Mémoire des poids (vLLM, « Model loading took »)

| Variante | Mémoire (GiB) | Par rapport à FP16 |
|---|---|---|
| FP16 | 2,97 | référence |
| AWQ | 1,09 | -63 % |
| GPTQ | 1,09 | -63 % |

Mémoire TGI non mesurée séparément.

## 4. Configurations écartées
| Configuration | Raison |
|---|---|
| vLLM AWQ | Marge dépassée, pour un coût identique à GPTQ |
| TGI (3 variantes) | 2,1 fois plus cher que vLLM en 4 bits ; la ligne FP16 est instable (à relancer) |
| llama.cpp Q4_K_M (CPU) | SLO non respecté dès C = 1 (TTFT 2,7 s) |
