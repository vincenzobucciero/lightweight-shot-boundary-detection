# Presentation and demonstration

The final presentation is in English, with 14 slides and a planned 14:10
oral delivery (maximum 15 slides and 15 minutes). The separate Italian
[speaker notes](speaker_notes.md) contain the timing and narration.
The presentation and notes were prepared with AI assistance, visually reviewed
and accepted for archival by the author. Timing is estimated;
a timed rehearsal and the actual examination are not attested.

## Materials

- [PowerPoint presentation](lightweight_sbd_presentation.pptx).
- [Speaker notes](speaker_notes.md).
- [Technical questions](technical_questions.md).
- [Frozen demo evidence](../../docs/evidence/phase17/demo/summary.json).
- [Phase 19 manifest](../../docs/evidence/phase19/manifest.json).

The demonstration is deliberately separate from the slide count and time.
The archive is stored externally at `$HOME/sbd_demo_v1.tar.gz`;
the validated original lives under `logs/evaluation/final_validation_v1/demo/`.
The media and NumPy array are not added to Git. Keep the archive as a private
local recovery copy and observe dataset-access and redistribution terms.

## Offline demonstration

Extract the archive into a new local directory:

```bash
mkdir -p sbd_demo
tar -xzf sbd_demo_v1.tar.gz -C sbd_demo
```

Open `demonstration.mp4` (silent H.264, 1128 frames, 25 fps, 45.12 s)
and `probability_timeline.png` before the presentation. No GPU or network is
required for playback. This is a recording of actual prior frozen-model
inference (job 37514), not a live arbitrary-video inference application.
The run took 3.435 s for this video and reproduced archived probabilities
and event coordinates exactly. It is an illustration, not an independent
accuracy or efficiency benchmark. Fixed 25 fps playback is illustrative.

### Italian demonstration narration (approximately two minutes)

Prima della riproduzione: "Questo video di validazione, selezionato prima
del benchmark ufficiale, contiene 1128 frame. L'inferenza è stata eseguita
con il checkpoint finale e le soglie congelate."

Durante il video: "In basso sono riportate le probabilità indipendenti di
hard cut (blu) e gradual transition (arancione). DETECTED segnala un
evento prodotto dal postprocessing. Possiamo mettere in pausa all'indice
64 o 126 (circa 2,56 o 5,04 secondi), perché il segnale di un cut è breve."

Mostrando il grafico: "Le soglie sono 0,90 e 0,70. Il grafico confronta gli
intervalli predetti con quelli annotati. Abbiamo 19 hard cut predetti,
17 corretti e 2 falsi positivi; 10 hard cut e 2 gradual annotati vengono
mancati. Due probabilità gradual superano la soglia in posizioni isolate
(287 e 949), ma nessuna soddisfa la durata minima dopo il merging e la
risoluzione dei conflitti. Questo mostra la differenza tra classificazione
di un frame e rilevamento di un evento. Non è una stima delle prestazioni
sul test completo."

## Before the examination

Open the exported PPTX and check presentation mode on the actual device.
Check offline playback and the timeline. Rehearse the spoken deck with
a timer; retain the 50-second planned margin and keep the demo separate.
Use the paired questions guide to prepare explanations. Do not select or
retune a model after seeing the official test results.
