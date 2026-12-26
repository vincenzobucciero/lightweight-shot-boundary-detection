# Domande tecniche per la discussione

Questa guida è materiale di preparazione, non un verbale di esame.

| Domanda | Risposta sintetica |
|---|---|
| Contributo originale? | CNN spaziale condivisa, differenze esplicite delle rappresentazioni, TCN residua dilatata e due uscite binarie; implementazione e training da zero. |
| Perché CNN 2D e non 3D? | Separare estrazione spaziale e contesto temporale; ridurre il costo. Il beneficio delle singole componenti non è isolato da ablation. |
| Perché convoluzioni depthwise e pointwise? | Separano filtraggio spaziale e mescolamento dei canali; blocchi inverted residual con espansione 2. |
| Perché TCN? | Contesto ampio mediante dilatazioni e calcolo parallelo. Non è stata confrontata sperimentalmente con LSTM o Transformer. |
| Perché due sigmoid? | Due logit binari indipendenti con BCE, non una classificazione mutuamente esclusiva softmax. |
| Receptive field? | Due kernel 3 per blocco, dilatazioni 1/2/4/8/16: 1 + 4(31) = 125 feature positions; la differenza col frame precedente porta a 126 frame grezzi. |
| A cosa servono 63/131/62? | Contesto asimmetrico sinistro e destro, core non sovrapposto; mascherature intermedie eliminano contaminazione virtuale. |
| Streaming? | Il modello è offline e non causale: richiede contesto futuro. Una variante causale richiederebbe sviluppo e valutazione separati. |
| Risoluzione 64×36? | Limita i MAC spaziali e conserva l'informazione visiva generale; possibile perdita di cambiamenti sottili. |
| Sbilanciamento? | BCE supervisionata pesata; pesi positivi sqrt(negativi/positivi) sul training, media sui canali attivi. |
| Leakage? | Split deterministico per video e audit degli hash esatti; near-duplicate non esclusi. Il test non è stato usato per selezione o calibrazione. |
| Perché otto epoche? | Budget circa 24 h, 21,7 h effettive sulla V100; non è il risultato di una ricerca esaustiva del numero ottimale di epoche. |
| Perché epoca 8 e non 6? | Fra le due candidate e il grid di 600 configurazioni su validation, l'epoca 8 ha macro-F1 event migliore. |
| Matching? | Uno a uno, stessa categoria e sovrapposizione inclusiva degli intervalli; non impone una soglia IoU. |
| È migliore di TransNetV2? | Nel protocollo comune F1 micro tipizzato 73,73% vs 67,37%; hard 79,66% vs 68,79%, gradual 61,70% vs 63,40%. Nessuna superiorità universale. |
| Quanto è leggero? | 183474 parametri e circa 0,70 MiB FP32; B02 7616258 parametri. Il picco di VRAM non è necessariamente inferiore. |
| Throughput? | Mediana 2784,97 vs 1846,33 frame/s su V100, 12 video development, 3 ripetizioni, pipeline end-to-end. |
| Errori e limiti? | Gradual FP elevati, una sola inizializzazione, ablation rinviate, protocollo specifico, annotazioni imperfette e assenza di validazione cross-dataset. |
| Riproducibilità? | 195 test, 1620 confronti decoder-reference, metriche archiviate riprodotte e replay esatto. Non un nuovo addestramento completo né una reinstallazione indipendente. |
| Demo? | Video validation predefinito; 19 predizioni hard, 17 TP e 2 FP; 12 FN complessivi, inclusi 2 gradual. Riproduzione offline, non benchmark indipendente. |
