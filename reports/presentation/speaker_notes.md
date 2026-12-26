# Traccia orale — Lightweight SBD

Presentazione: 14 slide in inglese. Tempo indicativo totale: 14:10, demo esclusa. Le note sono una traccia, non una trascrizione di una prova cronometrata.

## Slide 1 — Lightweight Spatiotemporal Deep Learning for Video Shot Boundary Detection

TEMPO INDICATIVO: 0:35

Il progetto nasce dalla necessità di segmentare automaticamente i video in shot. Ho progettato, implementato e addestrato da zero un modello leggero che sfrutta sia l'informazione visiva locale sia il contesto temporale. L'obiettivo è confrontarlo con due riferimenti, non riprodurre semplicemente una rete esistente.

## Slide 2 — Recognizing a change of shot

TEMPO INDICATIVO: 1:00

Uno shot è una sequenza continua di fotogrammi. La segmentazione è il primo passo per navigazione, indicizzazione e analisi di video. Un hard cut avviene fra due frame; una dissolvenza si estende per più frame. Il problema è distinguere un vero cambio di shot dal movimento della scena, dell'oggetto o della camera. Le due righe sono schemi del fenomeno, non fotogrammi del dataset.

## Slide 3 — Three ways to detect shot boundaries

TEMPO INDICATIVO: 0:55

Ho mantenuto due approcci di riferimento: PySceneDetect, che usa differenze di contenuto in HSV, e TransNetV2, una rete preaddestrata per shot transitions. Il contributo originale è M01, progettato specificamente per il problema e allenato su ClipShots con pesi iniziali casuali. Non è un confronto fra tre implementazioni identiche: le baseline mantengono le proprie caratteristiche e risorse.

## Slide 4 — ClipShots: development and test are separate

TEMPO INDICATIVO: 1:00

La suddivisione avviene a livello di video, per evitare leakage tra finestre dello stesso filmato. Dei record ufficiali, dopo i controlli sulla disponibilità e le esclusioni documentate, abbiamo usato 3273 video per il training e 364 per validazione; i 1752 supplemental non entrano nell'addestramento principale. Il test ufficiale ha 500 video ed è stato aperto solo dopo la scelta del checkpoint, dei parametri di postprocessing e delle baseline. Lo schema è proporzionale circa ai conteggi dei video utilizzabili; le esclusioni sono documentate nelle fasi 03–05.

## Slide 5 — A compact spatiotemporal pipeline

TEMPO INDICATIVO: 1:15

Il modello riceve una finestra di 256 frame RGB a bassa risoluzione. La CNN è condivisa e applicata in modo indipendente a ogni frame. L'embedding passa a un modulo di fusione che aggiunge la differenza esplicita col frame precedente, poi a una rete convoluzionale temporale. La head produce due logit indipendenti, hard e gradual. La rete ha 183474 parametri e la maggior parte dei pesi è nel blocco temporale, mentre la maggior parte dei MAC è nella parte spaziale. B e T indicano batch e tempo.

## Slide 6 — Spatial encoding and explicit change features

TEMPO INDICATIVO: 1:05

La CNN spaziale contiene uno stem e cinque blocchi inverted residual, con espansione due, depthwise e proiezioni pointwise. L'idea è ridurre il costo rispetto a convoluzioni dense. GroupNorm è locale al frame e impedisce che il suo embedding dipenda dalla presenza di altri frame. Dopo global average pooling ottengo 128 valori. Concateno l'embedding con il valore assoluto della differenza rispetto al frame precedente e proietto a 64, usando LayerNorm. Le differenze devono rispettare anche le discontinuità degli indici.

## Slide 7 — Temporal context without boundary artifacts

TEMPO INDICATIVO: 1:15

I cinque blocchi temporali contengono due convoluzioni di kernel 3 ciascuno, con dilatazione 1 2 4 8 16. Il receptive field è 125 feature positions; la differenza esplicita usa il frame precedente e porta a 126 frame grezzi. Per fare inferenza su video lunghi, divido ogni finestra in 63 di contesto sinistro, 131 centrali e 62 a destra. Emetto solo il core, che non si sovrappone tra finestre. Maschero i frame virtuali anche dopo gli strati intermedi, altrimenti il padding può contaminare i logit. I test sintetici e sul video reale hanno confermato l'equivalenza con l'inferenza completa.

## Slide 8 — Training on sparse transition labels

TEMPO INDICATIVO: 1:05

I target si riferiscono al frame di arrivo: per una transizione tra b e e, i frame supervisionati come positivi sono da b+1 fino a e. Le due classi vengono modellate con BCE indipendenti, non softmax. I frame ignoti o virtuali e il contesto non entrano nella loss; le classi prive di supervisione non entrano nella media. I pesi delle due classi sono la radice del rapporto negativi/positivi calcolato sul solo training. L'obiettivo è mitigare lo sbilanciamento senza utilizzare il test.

## Slide 9 — Eight epochs, with checkpoint selected by event F1

TEMPO INDICATIVO: 1:05

Il full training ha richiesto circa 21,7 ore, otto epoche, 81360 aggiornamenti sulla V100. AdamW con learning rate 3e-4 e batch 16. La loss del training scende regolarmente; quella di validation ha il minimo all'epoca 6. Per questo non abbiamo scelto semplicemente l'ultimo checkpoint: abbiamo confrontato 6 e 8 mediante calibrazione a livello di evento. L'epoca 8 vince sul macro F1 di validazione, 72.27% contro 72.11%. Il risultato è di selezione, non il risultato imparziale sul test. Sono stati esplorati 600 candidati complessivi, solo su validation.

## Slide 10 — From frame-level scores to transition events

TEMPO INDICATIVO: 0:55

I logit diventano probabilità, ricostruite a livello di video prima di applicare le soglie. Per gli hard cut scegliamo il picco di un gruppo consecutivo e lo trasformiamo nell'intervallo tra due frame. Per i gradual uniamo gap fino a due, con durata minima due posizioni di arrivo; rimuoviamo i conflitti dando priorità agli hard cut. Le soglie 0.9 e 0.7 sono congelate. Tutti i metodi sono confrontati con matching uno a uno basato su sovrapposizione inclusiva dello stesso tipo; il protocollo agnostico ignora invece il tipo. Non è un confronto diretto con numeri pubblicati sotto protocolli diversi.

## Slide 11 — Best typed event F1 on the official test

TEMPO INDICATIVO: 1:15

Tutti i 500 video ufficiali sono stati processati. Questa è la metrica a livello di evento, non frame F1. Il nostro modello raggiunge F1 73.73% typed micro, contro 67.37% TransNetV2 e 55.21% PySceneDetect. Il miglioramento rispetto a TransNet è 6.35 punti. La differenza principale è negli hard cut, 79.66 contro 68.79. Per le gradual TransNet resta migliore di 1.70 punti, 63.40 contro 61.70. PySceneDetect ContentDetector produce soltanto cut. M01 ha precision 68.20% e recall 80.22%, TransNet 57.07% e 82.20%; quindi non abbiamo superiorità su ogni metrica. Il macro F1 di M01 è 70.68% e il type-agnostic 75.28%.

## Slide 12 — Smaller model, faster measured throughput

TEMPO INDICATIVO: 1:00

La rete ha circa 183 mila parametri contro 7.62 milioni di TransNetV2, dunque 41.5 volte meno. Nel benchmark controllato, tre ripetizioni su 12 video di validazione, la velocità end-to-end mediana è 2785 fps contro 1846 sulla stessa classe V100: 1.51 volte. PySceneDetect gira su CPU, quindi è indicato separatamente. La memoria dei pesi del nostro modello FP32 è circa 0.7 MiB; non sostengo che la memoria GPU di picco sia inferiore, perché dipende da batching, framework e allocatori. I numeri di throughput incorporano decodifica e conversione eventi, non solo il kernel di inferenza.

## Slide 13 — Where the proposed model helps—and where it fails

TEMPO INDICATIVO: 1:00

Dopo il benchmark abbiamo analizzato gli errori senza cambiare modelli né soglie. Nei gradual brevi, da 2 a 5 frame, il recall del nostro modello sale dal 31.44 al 65.72 percento. Negli hard cut riduciamo molto i falsi positivi, da 3592 a 1411, ma aumentano i falsi negativi. Nei gradual succede in parte l'opposto: recuperiamo eventi aggiuntivi al prezzo di più falsi positivi. Questa analisi aiuta a capire il compromesso e non dimostra causalmente quale componente architetturale abbia prodotto il miglioramento.

## Slide 14 — What this project demonstrates

TEMPO INDICATIVO: 0:45

Concludo con il risultato principale: un modello originale di 183 mila parametri ha ottenuto il miglior F1 typed tra i tre metodi valutati e un throughput end-to-end elevato nel benchmark controllato. I risultati non sono una pretesa di stato dell'arte generale. Non sono state eseguite ablation controllate, è stata utilizzata una sola inizializzazione e resta spazio per migliorare la precisione delle gradual. La riproducibilità è stata verificata con test automatici e replay esatto delle predizioni archiviate. La dimostrazione di inferenza verrà eseguita separatamente, se richiesta.
