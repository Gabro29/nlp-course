
# Obiettivi

L'obiettivo della challenge è classificare il commento di un utente di YouTube utilizzando il titolo e la descrizione del video corrispondente come informazioni contestuali. La sfida è organizzata in tre sottocompiti:

- Subtask (A) Rilevamento degli stereotipi: una classificazione binaria volta a verificare se il commento contenga uno stereotipo sulle persone LGBTQIA+.

- Subtask (B) Classificazione dei discorsi d’odio: una classificazione multiclasse volta a distinguere se il commento esprima odio esplicito,  odio implicito, oppure contenuti non offensivi o di sostegno nei confronti delle persone LGBTQIA+.

- Subtask (C) Identificazione del bersaglio e dell’identità: una classificazione multilabel e multiclasse che, esclusivamente per i commenti offensivi, identifica sia il tipo di bersaglio (individuo o gruppo) sia eventuali identità LGBTQIA+ specifiche a cui si fa riferimento nel commento.

Gli organizzatori hanno reso disponibili vari dataset sulla base della lingua, ai fini dell'esame è utile concentrarsi solamente sulla lingua Italiana.

# Data Preparation

Prima ancora di effettuare analisi sui dati si esegue uno split del dataset. In questo modo si simula la valutazione del modello sviluppato in un sottoinsieme che non verrà mai consultato. In particolare, lo split crea un dataset di train ed uno di validation. Inoltre, al fine di evitare data lekeage, lo split tiene conto del titolo del video piuttosto che dei singoli commenti. Se infatti fossero presenti commenti di uno stesso video sia nel train set che nel validation set, il modello potrebbe riconoscere il video invece delle proprietà del commento. Per tal motivo, si utilizza StratifiedGroupKFold raggruppando per i titoli dei video.

Si è notato inoltre che è presente lo stesso titolo ma con una punteggiatura diversa e quindi viene contato come diverso.

```
- Ho più amici gay che normali, le dichiarazioni omofobe della consigliera di Fdl

- "Ho più amici gay che normali", le dichiarazioni omofobe della consigliera di Fdl
```

Di conseguenza, prima di raggruppare per titolo, viene anche effettuata una procedura di cleaning della feature "yt_comment". Infine si specifica anche che non sono stati rilevati commenti duplicati, cioè che appartengono allo stesso video ed hanno il medesimo contenuto.

A partire da un dataset 2400 commenti si ottiene:
- Train set con 1919 commenti (143 video) e con percentuale di yes 27.0%. 

- Validation set con 481 commenti (43 video) e con percentuale di yes 26.8%


# Analisi Esplorativa

L'analisi esplorativa viene condotta unicamente sul train set.

@Poi voglio metter questa immagine in modo no invasivo e ridimensionata con la caption@
![La distribuzione del numero di commenti è leggermente asimmetrica. Si osservano in media 13 commenti per video.](image.png)

@Anche questa un immagine di accompagnamento da inserire accanto o comunque vincia nella elttura alla immagine precedente@
![Panoramica dei primi top 15 video](image-1.png)

![Si nota che nei commenti aventi stereotipo yes, il numero di parole è mediamente più alto. Lo stesso vale per il numero di caratteri, solamente che non si riporta il grafico per brevità.](image-2.png)

Una volta terminata 



## Considerazioni

Alla luce dell'analisi esplorativa condotta si osserva che:

- La distribuzione del numero di commenti è leggermente asimmetrica. Si osservano in media 13 commenti per video.

- Sbilanciamento delle classi (~73% `no` vs ~27% `yes`): sarà necessario applicare `class_weight="balanced"`.

- Lunghezza dei commenti: i commenti `yes` risultano più lunghi rispetto ai `no`, circa +40% in media sia in parole che in caratteri.

- Unigrammi e bigrammi: vi sono termini e coppie di termini tipici di una specifica classe.

- La label `hate_speech`, nonostante sia inerente al task B, rende evidente che per i commenti che trasportano odio esplicito si ha un maggiore tasso di presenza di stereotipi. Ciò fa nascere l'idea che utilizzare un modello pre-addestrato sulla classificazione di `hate_speech` possa dare un buon contributo.