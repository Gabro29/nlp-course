
# Introduzione 

Il progetto affronta la challenge StereoQueerEval. L'obiettivo è classificare il commento di un utente di YouTube. La challenge si suddivide in:

- Subtask A: verificare se il commento contenga uno stereotipo sulle persone LGBTQIA+.
- Subtask B: distinguere se il commento esprima odio esplicito, odio implicito, oppure contenuti non offensivi/di sostegno nei confronti delle persone LGBTQIA+.

- Subtask C: per i commenti offensivi, identificare sia il tipo di bersaglio (individuo o gruppo) sia eventuali identità LGBTQIA+ specifiche a cui si fa riferimento nel commento.

Gli organizzatori hanno reso disponibili dataset in lingue diverse, ai fini dell'esame è utile concentrarsi solamente sulla lingua italiana. La relazione affronta ogni subtask singolarmente. Gli unici punti in comune sono "Data Preparation", "Data Cleaning" e "Model Evaluation". Successivamente si procede per blocchi, uno per ogni subtask. All'interno di ogni blocco si ha una suddivisione in "Analisi Esplorativa", "Model Development" e "Validation". Infine si ha un paragrafo conclusivo generale per tutti e tre i subtask.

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


| `hate_speech` | Commenti | stereotype=`yes` |
|---|---|---|
| `no` | 957 | 57 (6.0%) |
| `yes_implicit` | 445 | 177 (39.8%) |
| `yes_explicit` | 517 | 285 (55.1%) |

@Descrizione tabella: La label `hate_speech`, nonostante sia inerente al task B, rende evidente che per i commenti che trasportano odio esplicito si ha un maggiore tasso di presenza di stereotipi. Ciò fa nascere l'idea che utilizzare un modello pre-addestrato sulla classificazione di `hate_speech` possa dare un buon contributo.@

In letteratura stereotipo e hate speech sono considerati fattori indipendenti ma che spesso co-occorrono [1, 3]. In particolare, nell'analisi degli errori di HaSpeeDe 2 [3] (su un altro dominio: migranti, musulmani e Rom) emerge che i modelli tendono a trattare lo stereotipo come una caratteristica dell'hate speech, generando più falsi negativi sullo stereotipo nei testi non offensivi e più falsi positivi in quelli con hate speech.


## Model Development

Oltre ai modelli riportati, sono stati sperimentati altri approcci come fine-tuning con LoRA e VQ end-to-end, che non verranno discussi in quanto non hanno portato miglioramenti. Si impiegano modelli che sfruttano il TF-IDF come baseline e poi encoder con l'obiettivo di catturare un significato semantico più ricco ed integrare in modo più efficace il contesto del titolo del video. Il miglior encoder multilingua è `multilingual-e5-large`, quello italiano è `BERTino`. La strategia che risulta più efficace è concatenare l'embedding del commento con quello del titolo. Il confronto tra encoder multilingue e italiani riprende quanto indagato in QUEEREOTYPES e da TheNorth @mettere solo i nuemri di riferimento della bibliografia@, dove sui tweet italiani i modelli monolingue avevano mostrato un vantaggio.
Inoltre, gli encoder italiani di dominio hate speech non superano `BERTino`, che è un encoder generico. Probabilmente le loro rappresentazioni appartengono a un dominio diverso rispetto ai commenti YouTube.

Un ulteriore approccio nasce da considerazioni emerse sia dall'EDA che dalla letteratura:
1. Link stereotipo-hate: nel corpus italiano QUEEREOTYPES @mettere numero cit@, gli stereotipi verso la comunità LGBTQIA+ sono studiati insieme a fattori indipendenti come hate speech, aggressività e ironia. Nell'analisi degli errori di HaSpeeDe 2 @mettere cit@ emerge che i modelli tendono ad associare gli stereotipi all'odio esplicito. Inoltre, in [2] un approccio multitask con un unico spazio condiviso non porta vantaggi sugli stereotipi: da qui nasce l'idea di sfruttare entrambi i segnali tenendoli però separati in due spazi distinti.

2. Interpretabilità: una LogisticRegression su embedding a 2048 dimensioni non è interpretabile. Le spiegazioni solo post-hoc approssimano la decisione senza coincidere con il meccanismo decisionale reale (Hong et al., 2023, riprendendo Rudin, 2019) @metti cit@. ProtoryNet @metti cit@ mostra invece che un piccolo numero di prototipi discreti consente di avvicinare le prestazioni dei modelli black-box rendendo leggibile la decisione.

Alla luce di ciò si vuole unire la capacità semantica degli embedding appena individuati con una decisione interpretabile, ispirandosi ai modelli a prototipi discreti (*ProtoryNet*) e alla quantizzazione a codebook con K-Means a posteriori (come in *HuBERT* (Hsu et al., 2021)). Di seguito uno schema dell'architettura proposta.

@schema fase 1@
@Descrizione figura fase 1: L'idea è proiettare gli embedding in due rappresentazioni distinte una per tono ed una per stereotipo. La prima servirà per classificare a che categoria di hate_speech appartiene l'input. La seconda servirà per stereotype, dove lo score di classificazione viene arricchito dal contributo proveniente da un layer di supporto che utilizza la rappresentazione del tono. In questo modo si amalgamano due sfumature distinte. Inoltre, grazie al decoder, lo spazio a dimensione ridotta sarà forzato a comprimere l'informazione ma senza distruggerla.@


@schema fase 2@
@Descrizione figura fase 2: Dopo l'addestramento, ciascuno dei due spazi a 64 dimensioni viene discretizzato tramite `K-Means`. Si avranno due codebook: tono e stereotipo. Di conseguenza, ogni commento è rappresentato con due codeword, scegliendo la più vicina in ciascuno dei due spazi. Queste codeword si trasformano in one-hot, cioè si rende la classificazione esplicita rispetto a quali codewords si attivano. Poi una Logistic Regression apprende i pesi da associare al contributo del tono e dello stereotipo.@

| Modello | Macro-F1 (avg ± std) | AUC (avg) | FP `no` (%) | FN `no` (%) | FP `yes_implicit` (%) | FN `yes_implicit` (%) | FP `yes_explicit` (%) | FN `yes_explicit` (%) |
|---|---|---|---|---|---|---|---|---|
| `TF-IDF` (LogReg) | 0.663 ± 0.040 | 0.7421 | 14.4 | 66.7 | 20.9 | 50.8 | 22.8 | 47.7 |
| `BERTino` (`concat` + LogReg) | 0.678 ± 0.041 | 0.7703 | 18.4 | 54.4 | 33.2 | 40.1 | 49.1 | 23.5 |
| **`E5Large` (`concat` + LogReg)** | **0.691 ± 0.029** | **0.7829** | 14.4 | 57.9 | 35.4 | 35.6 | 48.7 | 26.3 |
| `StereoToneNet` (no quant.)* | 0.679 ± 0.022 | 0.7816 | 14.9 | 57.3 | 32.6 | 39.5 | 46.7 | 31.5 |
| `Q-StereoToneNet` (`K=6`)* | 0.684 ± 0.025 | 0.7743 | 14.2 | 57.9 | 29.2 | 41.6 | 41.7 | 33.3 |

@Descrizione tabella: Il miglior modello ottenuto è una Logistic Regression che prende in input gli embedding di commento e titolo concatenati a partire da `multilingual-e5-large`. A parità di prestazioni si preferisce il modello più semplice. Si osserva quanto emerso in [3]: gli stereotipi privi di odio restano i più difficili da individuare. Inoltre, `Q-StereoToneNet` riduce parzialmente i falsi positivi. *media sui 3 seed.@

## Validation

| Modello | Macro-F1 | F1 (`yes`) | ROC-AUC |
|---|---|---|---|
| `TF-IDF` (LogReg) | 0.5934 | 0.4176 | 0.6713 |
| `BERTino` (`concat` + LogReg) | 0.6189 | 0.4192 | 0.7115 |
| `E5Large` (`concat` + LogReg) | 0.6858 | 0.5552 | 0.7709 |
| `StereoToneNet` (no quant.)* | 0.6948 | 0.5800 | 0.7921 |
| `Q-StereoToneNet` (`K=6`)* | 0.6900 | 0.5621 | 0.7764 |

@Descrizione tabella: Valutazione sul validation set dei modelli riaddestrati sull'intero training set. Il guadagno più importante è da TF-IDF ad embedding. Il titolo del video tende ad aiutare, ma solo se viene codificato separatamente dal commento. Il modello a due codebook (`Q-StereoToneNet`) mostra che la decisione può diventare una somma leggibile, non offre però un vantaggio di prestazioni. *media sui 3 seed.@


-- compila fino a qui

# Subtask B

## Analisi Esplorativa

## Model Development

## Validation

# Subtask C

## Analisi Esplorativa

## Model Development

## Validation

# Conclusioni

# Disclaimer Agenti AI