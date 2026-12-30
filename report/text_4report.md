
# Introduzione 

Il progetto affronta la challenge StereoQueerEval. L'obiettivo è classificare il commento di un utente di YouTube. La challenge si suddivide in:

- Subtask A: verificare se il commento contenga uno stereotipo sulle persone LGBTQIA+.
- Subtask B: distinguere se il commento esprima odio esplicito, odio implicito, oppure contenuti non offensivi/di sostegno nei confronti delle persone LGBTQIA+.

- Subtask C: per i commenti offensivi, identificare sia il tipo di bersaglio (individuo o gruppo) sia eventuali identità LGBTQIA+ specifiche a cui si fa riferimento nel commento.

Gli organizzatori hanno reso disponibili dataset in lingue diverse, ai fini dell'esame è utile concentrarsi solamente sulla lingua italiana. La relazione affronta ogni subtask singolarmente. Gli unici punti in comune sono "Data Preparation", "Data Cleaning" e "Model Evaluation". Successivamente si procede per blocchi, uno per ogni subtask. All'interno di ogni blocco si ha una suddivisione in "Analisi Esplorativa", "Model Development" e "Validation and Discussion". Infine si ha un paragrafo conclusivo generale per tutti e tre i subtask.

# Data Preparation

Prima ancora di effettuare analisi sui dati si esegue uno split del dataset. In questo modo si simula la valutazione del modello sviluppato in un sottoinsieme che non verrà mai consultato. In particolare, lo split crea un dataset di train ed uno di validation. Inoltre, al fine di evitare data leakage, lo split tiene conto del titolo del video piuttosto che dei singoli commenti. Se infatti fossero presenti commenti di uno stesso video sia nel train set che nel validation set, il modello potrebbe riconoscere il video invece delle proprietà del commento. Per tal motivo, si utilizza StratifiedGroupKFold raggruppando per i titoli dei video. La procedura è la stessa per tutti e tre i subtask, ma in ciascuno la stratificazione viene applicata rispetto alla propria etichetta target, così da mantenere coerenti le proporzioni delle classi tra train e validation.
A partire da un dataset di 2400 commenti si ottiene una suddivisione circa 80/20 tra train e validation.


# Data Cleaning

- Pulizia di titolo e descrizione: vengono rimossi link, emoji e virgolette. Nei titoli si eliminano anche gli hashtag, mentre nelle descrizioni si rimuovono le frasi standard ricorrenti dei canali YouTube.

- Pulizia leggera dei commenti: rimuove placeholder tipo [URL] e conserva sintassi, maiuscole, punteggiatura enfatica, emoji e asterischi sia di censura come fr***o sia inclusivi come tutt*. Si espandono abbreviazioni e si riducono le ripetizioni di vocali, risate, punteggiatura ed emoji.

- Pulizia e lemmatizzazione: i commenti con pulizia leggera del punto precedente si riducono ad una lista di lemmi significativi: vengono rimossi numeri, punteggiatura e URL, mentre le emoji vengono convertite in token. Il testo viene lemmatizzato con spaCy. Inoltre, si conservano solo nomi, verbi, aggettivi, avverbi e nomi propri, mantenendo soltanto i lemmi di almeno tre caratteri alfabetici. Infine, si filtrano le stopword italiane, ad eccezione delle negazioni che sono fondamentali per non invertire il significato della frase.

Si hanno due strategie di pulizia per via dei modelli utilizzati. Quella più rigida serve a calcolare il TF-IDF. Mentre per i modelli basati su embedding l'idea è trarre vantaggio anche dal tono e dalla sintassi. 


# Model Evaluation

Tutto lo sviluppo e il confronto tra approcci avviene esclusivamente sul training set, mentre il validation set viene usato solo alla fine. Si utilizza una 5-fold cross-validation identica per tutti i modelli [1, 2]. In questo modo i confronti sono alla pari. Lo sbilanciamento tra le classi viene gestito impiegando il parametro `class_weight="balanced"`. La ricerca dei migliori iperparametri avviene in CV. Per la valutazione finale sul validation set mai consultato, si riaddestra il modello migliore su tutto il training set. Le metriche impiegate sono quelle ufficiali della challenge, ossia la Macro-F1 a cui si affianca la ROC-AUC.

## Confrontare due modelli

Un F1 medio più alto non basta per dire che un modello è migliore: il vantaggio potrebbe dipendere da un solo fold. Per tal motivo si procede a calcolare la differenza di performance fold per fold. Quindi, un modello è considerato migliore di un altro se ha F1 e ROC-AUC medi più alti e vince in almeno 4 fold su 5. Inoltre, nel caso di reti neurali custom, si ripete il confronto anche con 3 seed diversi.

# Subtask A

## Analisi Esplorativa

L'analisi esplorativa è condotta sul train set, avente il 27% di commenti stereotype "yes". Per il validation set si ha 26.8%. L'analisi mostra che:

- La distribuzione del numero di commenti è leggermente asimmetrica. Si osservano in media 13 commenti per video.
- Sbilanciamento delle classi (~73% `no` vs ~27% `yes`): sarà necessario applicare `class_weight="balanced"`.
- I commenti stereotype `yes` risultano più lunghi rispetto ai `no`, circa +40% in media sia in parole che in caratteri.
- Unigrammi e bigrammi: vi sono termini e coppie di termini tipici di una specifica classe.


![La label `hate_speech`, nonostante sia inerente al task B, rende evidente che per i commenti che trasportano odio esplicito si ha un maggiore tasso di presenza di stereotipi. Ciò fa nascere l'idea che utilizzare un modello pre-addestrato sulla classificazione di `hate_speech` possa dare un buon contributo.](../images/eda_stereotipo_per_hate_speech.png)

In letteratura stereotipo e hate speech sono considerati fattori indipendenti ma che spesso co-occorrono [1, 3]. In particolare, nell'analisi degli errori di HaSpeeDe 2 [3] (su un altro dominio: migranti, musulmani e Rom) emerge che i modelli tendono a trattare lo stereotipo come una caratteristica dell'hate speech, generando più falsi negativi sullo stereotipo nei testi non offensivi e più falsi positivi in quelli con hate speech.


## Model Development

Estrae 8 feature direttamente dal commento grezzo come lunghezza in caratteri e parole, frazione di maiuscole e parole in CAPSLOCK, conteggio di '!', '?', virgolette ed emoji.


- Multilingue: `intfloat/multilingual-e5-large`, `BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B`, valutando diverse strategie di input: `comment`, `joint` e `concat`.

- Italiani generici e di dominio social / hate-speech: `SBERT_IT`, `BERTino`, `ModernBERT_IT`, `HateITA` e `SetFit_HS_IT`, per verificare sia l'effetto della lingua nativa sia se modelli specializzati sull'odio siano utili anche per rilevare gli stereotipi, visto che dall'analisi esplorativa è emerso un tasso più alto di stereotipi nei commenti con odio esplicito.


Una nota di colore per le strategie di input, sono tre: 
1. comment (embedding del solo commento)
2. joint (un unico embedding sulla stringa "Titolo video: ... | Commento: ...")
3. concat (embedding separati di commento e titolo, affiancati in un unico vettore)


>Il confronto tra encoder multilingue e italiani riprende quanto indagato in QUEEREOTYPES (Cignarella et al., 2024, Sez. 5.2: AlBERTo vs mBERT) e da TheNorth (Lavergne et al., 2020, Sez. 5.1: UmBERTo/PoliBERT/AlBERTo vs mBERT/XLM-R), dove sui tweet italiani i modelli monolingue avevano mostrato un vantaggio. Quindi si verifica anche qui se tale comportamento si mantiene anche con encoder moderni su commenti YouTube.


Modelli di dominio *hate speech*: `SetFit_HS_IT` e `HateITA` non superano `BERTino`, che è un encoder generico. Dall'analisi esplorativa sembrava che questi modelli specializzati avrebbero ottenuto score maggiori. Una possibile spiegazione è che le loro rappresentazioni appartengano a un dominio diverso rispetto ai commenti YouTube, oltre al fatto che sono stati addestrati su un task differente, privilegiando quindi un altro tipo di informazione.


## Esperimento di interpretabilità: approccio neurale a due codebook

### Considerazioni preliminari
Con gli embedding frozen e LogisticRegression si è già raggiunto un risultato solido e stabile rispetto al TF-IDF. Restano però due limiti emersi tanto dall'analisi esplorativa quanto dalla letteratura di riferimento:

1. Intreccio tra stereotipo e hate speech: <br>
nel corpus italiano precursore di questa challenge, QUEEREOTYPES (Cignarella et al., 2024, Abstract), gli stereotipi verso la comunità LGBTQIA+ sono studiati insieme a fattori indipendenti come hate speech, aggressività e ironia. Nell'analisi degli errori di HaSpeeDe 2 (Sanguinetti et al., 2020, Sez. 6) emerge chiaramente il problema operativo: i modelli tendono a schiacciare gli stereotipi sull'odio esplicito, generando molti Falsi Negativi nei testi non offensivi e più Falsi Positivi nei testi con hate speech. Inoltre, il team vincitore TheNorth (Lavergne et al., 2020, Sez. 2.5 e 5.3) ha mostrato che un multitasking classico con spazio latente unico condiviso (UmBERTo con due teste su [CLS]) migliora l'hate speech solo sui tweet ma peggiora il rilevamento degli stereotipi.

2. Interpretabilità del miglior modello attuale: <br>
una LogisticRegression su E5Large concat opera su 2048 dimensioni continue prodotte da una rete neurale, non interpretabili (Hong, Wang e Baek, 2023, ProtoryNet, Sez. 1). Le spiegazioni solo post-hoc approssimano la decisione senza coincidere con il meccanismo decisionale reale (Hong et al., 2023, riprendendo Rudin, 2019). ProtoryNet mostra invece che un piccolo numero di prototipi discreti (intorno o sotto i 20) consente di avvicinare le prestazioni dei modelli black-box rendendo leggibile la decisione.


>L'obiettivo di questa sezione non è solo cercare un punteggio più alto, ma capire quanto costa rendere leggibile la decisione. `EMB_E5Large_concat__LogReg` resta il riferimento: se il modello a codebook non mostra un vantaggio chiaro, si mantiene quello più semplice.


### Intuizione
Alla luce di ciò si vuole unire la capacità semantica degli embedding appena individuati con una decisione interpretabile, ispirato ai modelli a prototipi discreti (*ProtoryNet*) e alla quantizzazione a codebook con K-Means a posteriori (come in *HuBERT* (Hsu et al., 2021)).

L'idea è proiettare gli embedding frozen in due spazi distinti a dimensione ridotta: uno dedicato allo stereotipo ed uno dedicato al tono. Queste due rappresentazioni lavorano in sinergia con compiti diversi ma verso un obiettivo comune.

1. La rappresentazione del tono servirà per classificare a che categoria di hate_speech appartiene l'input. Nonostante tale label sia relativa al subtask B, si può intendere l'utilizzo di tale informazione al pari di un insight che avrebbe avuto un modello pre-addestrato su questo genere di tematiche. Difatto si sta predisponendo un ramo della rete che sia in grado di avere tale insight, piuttosto che impiegare un modello a parte.

2. La rappresentazione dello stereotipo servirà per classificare a che categoria di stereotype appartiene l'input. Inoltre, tale score viene arricchito dal contributo proveniente da un layer di supporto che utilizza la rappresentazione del tono. In questo modo si amalgamano due sfumature distinte.

3. Le rappresentazioni ridotte vengono concatenate ed utilizzate come input per un decoder, in modo che l'informazione originale possa essere ricostruita limitando la perdita. Ciò significa che lo spazio a dimensione ridotta sarà forzato a comprimere l'informazione ma senza distruggerla.

>È chiaro che, in fase di inferenza, la label hate_speech non è mai richiesta come input. È solo richiesta in fase di train per imparare la sfumatura sul tono.



### Dettagli implementativi
L'addestramento è diviso in tre fasi, ognuna con un compito preciso:

- Prima fase (ricostruzione): <br>
gli embedding frozen passano in un blocco condiviso (2048 -> 128) e poi in due proiezioni da 64 dimensioni, una per il tono ed una per lo stereotipo. Un decoder riceve i due vettori concatenati (128-d) e ricostruisce l'embedding di partenza. In questa fase si usa solo la loss di ricostruzione, quindi nessuna label.

- Seconda fase (specializzazione): <br>
si aggiungono le due label, e ogni ramo impara il proprio compito:
    1. Un layer lineare sul ramo tono classifica `hate_speech` (3 classi)
    2. Un layer lineare sul ramo stereotipo restituisce uno score per `stereotype`. Tale score viene sommato con quello di un altro layer lineare, che utilizza il vettore 64-d del tono
    3. Il decoder continua a ricostruire l'embedding, in modo che la compressione non distrugga l'informazione

![fase1-2.png](attachment:fase1-2.png)

>Lo stop-gradient impedisce alla loss di `stereotype` di modificare il ramo tono. Il blocco condiviso, invece, viene aggiornato da entrambe le label: il segnale di `hate_speech` arriva quindi anche al ramo stereotipo. Più avanti si verifica cosa succede congelando questo blocco dopo la prima fase.

>Setup di addestramento: `30` epoche (`batch_size=128`), divise in `5` epoche di sola ricostruzione seguite da `25` epoche con loss completa (`0.40`*stereotype + `0.40`*hate speech + `0.20`*ricostruzione, con pesi inversamente proporzionali alla frequenza delle classi). Si usa ottimizzatore `AdamW` (`lr=1.5e-3`, `weight_decay=2e-2`), scheduler `CosineAnnealingLR` (`eta_min=1e-5`), gradient clipping (`1.0`) e dropout (`0.20` in ingresso, `0.30` nel blocco condiviso).


- Terza fase (quantizzazione + logistic regression): <br>
una volta addestrata la rete, ciascuno dei due spazi ridotti a 64-d viene quantizzato in `K` centroidi tramite `K-Means`. Di conseguenza un commento in input viene mappato in un vettore in tale spazio e verrà scelto il centroide più vicino. Si ottengono quindi due centroidi, uno per il tono ed uno per lo stereotipo. In particolare, supponendo di avere K=4 codeword in ciascuno dei due codebook e che l'input in ingresso sia più vicino al secondo centroide dello stereotipo si avrà un vettore one-hot tipo `0100`. Lo stesso vale per lo spazio del tono, supponendo che l'input sia più vicino al quarto centroide si avrà un vettore `0001` . La classificazione finale avviene con una `LogisticRegression` sulla concatenazione dei due vettori. In questo modo ogni predizione diventa una somma esplicita -> `base + peso(tono) + peso(stereotipo)`. Cioè si rende la classificazione esplicita rispetto a quali codewords si attivano, poiché si è individuata una particolare sfumatura che rende quelle codewords rappresentative. Poi la Logistic Regression ne misura il peso, dando il giusto contributo alla componente del tono e dello stereotipo.

![fase2.png](attachment:fase2.png)

>`K` viene scelto osservando come cambiano le prestazioni in CV al variare del numero di codici. La `LogisticRegression` finale usa il valore predefinito `C = 1`.

---

L'analisi segue un percorso ordinato: 

1. Si addestra la rete sulla rappresentazione migliore, `E5Large / concat`, e si verifica la stabilità su 3 seed differenti

2. Si applica la quantizzazione, si sceglie `K` e si misura l'impatto sulle performance

3. Si verifica se il codebook del tono è utile e se conviene congelare il blocco condiviso

4. Si ispezionano i prototipi ottenuti

5. Si confrontano gli errori con quelli dei modelli precedenti, in particolare `E5Large`

6. Si sceglie il modello finale in base ai risultati in CV

7. Infine si considera il `val_df` per valutare tutti i modelli salvati e per controllare se i prototipi mantengono lo stesso significato

![alt text](image.png)


#### Considerazioni sulla quantizzazione

| Media sui 3 seed | Macro-F1 | ROC-AUC |
|---|---|---|
| `NN_E5Large` (rete continua) | 0.6791 ± 0.0014 | 0.7816 ± 0.0017 |
| `DualKMeans` | 0.6841 ± 0.0047 | 0.7743 ± 0.0031 |

- Prima vs dopo quantizzazione: la **Macro-F1** non scende con nessun seed, ma il guadagno è chiaro solo con il `177` (`+0.0109`, 5 fold su 5). La **ROC-AUC** invece cala di poco su tutti e tre i seed (tra `−0.0012` e `−0.0103`). È plausibile: con 6 codici per ramo lo score può assumere al massimo 36 valori diversi.

- Confronto con `EMB_E5Large_concat__LogReg`: in **Macro-F1** `DualKMeans` è sotto in media su tutti e tre i seed (tra `−0.0003` e `−0.0111`), ma la differenza non è mai chiara. In **ROC-AUC** lo scarto è tra `−0.0045` e `−0.0119`, ed `E5Large` vince in 4 fold su 5 con 2 seed su 3.

>Il punteggio resta quindi vicino, con `E5Large` leggermente avanti nell'ordinamento dei commenti. In cambio si ottiene uno stadio finale ispezionabile -> `base + peso(tono) + peso(stereotipo)`. L'encoder e la rete che produce i due spazi restano invece non interpretabili.


![PCA](image-1.png)