# Problem Framing — Rilevamento Anomalie nel Traffico di Bologna

**Versione:** 1.0 (Fase 1 — Documento vincolante)  
**Orizzonte dati:** `2024-01-01` → `2025-09-30` (21 mesi, timezone `Europe/Rome`)  
**Ambito geografico:** Sottoinsieme stratificato di 15-25 stazioni spira del Comune di Bologna  

---

## 1. Obiettivo operativo e traduzione della richiesta

Una richiesta aperta su dati di mobilità urbana ("sapere quando succede qualcosa di insolito nel traffico cittadino") è intenzionalmente ampia. Prima di addestrare qualsiasi modello occorre trasformarla in un contratto operativo verificabile: quali eventi meritano una segnalazione, quali vanno ignorati o instradati diversamente, chi legge l'output e come si misura se il sistema funziona in assenza di etichette ufficiali.

L'obiettivo del sistema è **rilevare e classificare deviazioni anomale dei flussi veicolari orari** rispetto al comportamento atteso della singola spira dato il contesto temporale, calendariale e meteorologico, **separando esplicitamente i malfunzionamenti dei sensori dalle anomalie reali della circolazione**.

---

## 2. Utenti finali e architettura di output ibrida (a due livelli)

Un sistema pensato per un solo profilo rischia di essere troppo rumoroso per una sala operativa oppure troppo cieco per un ufficio studi mobilità. Si adotta quindi un **sistema ibrido a due livelli (Tier 1 e Tier 2)** che condivide lo stesso motore di scoring ma applica soglie, aggregazioni e budget di alert differenti:

| Livello | Utente finale | Cadenza | Cosa segnala | Obiettivo operativo |
|---|---|---|---|---|
| **Tier 1 (Alert prioritari ad alta confidenza)** | Centrale operativa mobilità / Polizia Locale | Oraria (near-real-time / batch orario) | Anomalie forti e persistenti o crolli/picchi netti confermati da misura integra (`accuratezza >= 80%`) | Attivare verifiche rapide su blocchi, incidenti gravi, chiusure impreviste o congestioni critiche **senza generare alert fatigue** |
| **Tier 2 (Digest analitico)** | Analisti mobilità e pianificazione urbana del Comune | Giornaliera / settimanale | Anomalie contestuali moderate, anomalie collettive (multi-ora / multi-spira) e report separato sulla salute dei sensori | Comprendere l'impatto di cantieri, eventi, meteo avverso, festività locali e priorità di manutenzione della rete di spire |

Questa scelta guida direttamente le fasi successive:
- **Tier 1** richiede una soglia restrittiva, un budget massimo di falsi allarmi molto basso (orientativamente non oltre 1-2 segnalazioni/giorno sull'intera rete monitorata di 15-25 spire) e preferenza per **alta precision** (`F-beta` con `beta = 0.5`).
- **Tier 2** tollera una sensibilità maggiore per non perdere eventi graduali o multi-ora (es. deviazioni da cantiere o deflussi post-partita), privilegiando **recall e leggibilità causale** (`F-beta` con `beta = 1.0 - 1.5` e ranking per severità).

---

## 3. Definizione operativa di anomalia di traffico

Nel contesto delle spire induttive orarie, un valore `y(s, t)` (veicoli transitati sulla spira `s` nell'ora `t`) è considerato **anomalia di traffico** quando si discosta in modo statisticamente e operativamente significativo dalla distribuzione attesa per la stessa spira `s` condizionata a:
1. ora del giorno e giorno della settimana;
2. regime calendariale (feriale, weekend, festività nazionale italiana, festività locale bolognese come San Petronio, finestra feriale di agosto e festività natalizie);
3. condizioni meteorologiche orarie (precipitazioni, temperatura, vento, codice WMO) allineate al fuso `Europe/Rome`;
4. livello recente della spira (trend locale / stagionalità mensile).

### Tassonomia delle anomalie nel perimetro
Il sistema copre esplicitamente tre categorie:
1. **Anomalie puntuali severe (target primario Tier 1 e Tier 2):** singola ora con crollo improvviso (es. blocco stradale con misura valida) o picco estremo non spiegabile da calendario né meteo.
2. **Anomalie contestuali (target Tier 1 se intense, Tier 2 sempre):** flussi che in assoluto rientrano nel range storico della spira, ma risultano incoerenti rispetto al contesto (es. traffico da ora di punta lavorativa di domenica mattina, oppure calo marcato in un mercoledì feriale con meteo sereno).
3. **Anomalie collettive (target prioritario Tier 2, escalation a Tier 1 se multi-spira):** sequenze di 3 o più ore consecutive con residui persistenti dello stesso segno (es. cantieri non annunciati, cortei, fiere a BolognaFiere, afflusso/deflusso allo stadio Dall'Ara), dove nessuna singola ora supera da sola una soglia estrema ma l'accumulo segnala un cambio di regime chiaro.

---

## 4. Perimetro negativo: cosa il sistema NON deve segnalare come anomalia di traffico

Definire cosa escludere è importante quanto definire cosa catturare:

1. **Malfunzionamenti e degrado dei sensori (canale separato `sensor_health`):**
   - Il dataset complementare di accuratezza oraria (`0%` - `100%`) viene usato come filtro strutturale, mai ignorato.
   - Policy operativa iniziale (da verificare in Fase 2 sulla distribuzione reale):
     - `accuratezza >= 80%`: misura **valida** (ammessa al rilevamento anomalie di traffico).
     - `50% <= accuratezza < 80%`: misura **degradata** (esclusa dagli alert Tier 1; eventualmente marcata con bandiera di incertezza nel digest Tier 2 dopo analisi empirica).
     - `accuratezza < 50%` (incluso `0%`) o riga mancante: **anomalia strumento / dato non affidabile**. Non genera mai un alert di traffico; alimenta invece un log separato di manutenzione sensori.
   - Esempio chiave: `0 veicoli` alle 17:00 di mercoledì con `accuratezza = 0%` è un guasto spira (`sensor_health`); `0 veicoli` alle 17:00 di mercoledì con `accuratezza = 100%` è un candidato forte di blocco reale del traffico (`Tier 1`).
2. **Stagionalità attese e regimi calendariali noti:**
   - Calo fisiologico di agosto (inclusa la settimana di Ferragosto), ponti, Natale/Capodanno e festività nazionali o locali (San Petronio, 4 ottobre) non vanno segnalati come anomalie di traffico per il solo fatto di discostarsi da un giorno feriale medio. Il modello deve incorporare esplicitamente il calendario.
3. **Variazioni normali indotte da pioggia ordinaria:**
   - L'effetto medio della pioggia sul traffico (che varia tra centro, radiali e tangenziale) fa parte del contesto atteso tramite le variabili Open-Meteo; resta anomalo solo un comportamento eccessivo rispetto a quanto osservato a parità di meteo (es. allagamento o blocco estremo).
4. **Artefatti del cambio d'ora legale (DST):**
   - La finestra `2024-01-01` → `2025-09-30` attraversa tre cambi d'ora in `Europe/Rome` (`2024-03-31`, `2024-10-27`, `2025-03-30`). L'ora mancante primaverile e l'ora doppia autunnale devono essere gestite esplicitamente in preprocessing senza generare falsi drop o picchi fittizi.

---

## 5. Asimmetria dei costi (Falsi Positivi vs Falsi Negativi)

La gravità relativa degli errori dipende dal livello di output:

- **Su Tier 1 (alert prioritari):** il **falso positivo costa più del falso negativo moderato**. Inviare 10 falsi allarmi al giorno alla centrale porta rapidamente gli operatori a ignorare il sistema (alert fatigue). Per contro, mancare un'anomalia lieve su Tier 1 è accettabile perché viene recuperata dal Tier 2. Quindi Tier 1 è calibrato su una soglia alta, con vincolo sul volume medio giornaliero di alert e metrica primaria `F0.5` + `Precision@Budget`.
- **Su Tier 2 (digest analitico):** il **falso negativo su eventi rilevanti costa più di qualche falso positivo** gestibile in revisione settimanale. Un analista può scartare in pochi secondi 5-10 falsi positivi ordinati per score, ma perde valore se il sistema non evidenzia l'impatto di un cantiere o di una fiera. Qui la metrica di riferimento privilegia la capacità di ranking (`PR-AUC` su ground truth proxy e `Recall@TopK`) e la copertura sugli eventi reali documentati.

---

## 6. Strategia dati, selezione spire e disciplina anti-leakage

### Finestra temporale e split cronologici fissi
Si lavora su **21 mesi (`2024-01-01` → `2025-09-30`)**, escludendo gli anni 2020-2021 (shock strutturale pandemico). Gli split temporali sono strettamente ordinati, senza overlap e definiti prima della modellazione:
- **Training (`2024-01-01` → `2025-03-31`, 15 mesi):** copre un intero ciclo annuale completo (inclusi estate/Ferragosto 2024, San Petronio 2024, Natale 2024) più il primo trimestre 2025. Tutti i parametri di decomposizione, scaler, modelli e distribuzione di riferimento degli score vengono stimati qui.
- **Validation (`2025-04-01` → `2025-06-30`, 3 mesi):** usata per confrontare le tre baseline, calibrare le soglie operative (Tier 1 e Tier 2) e selezionare la logica di combinazione del sistema finale.
- **Test sigillato (`2025-07-01` → `2025-09-30`, 3 mesi):** copre estate/Ferragosto 2025 e rientro settembrino; non entra mai nella scelta di feature, iperparametri o soglie.

### Criteri di selezione delle 15-25 spire
La selezione avverrà in Fase 2 sulla base dei dati di **solo Training** (per evitare selection bias sul test), utilizzando l'identificativo stabile `ID_univoco_stazione_spira` e stratificando su 5 tipologie stradali:
1. Centro / accessi ZTL;
2. Viali di circonvallazione;
3. Radiali di ingresso/uscita;
4. Tangenziale / assi ad alto scorrimento;
5. Aree sensibili a eventi (es. direttrici zona Stadio Dall'Ara e BolognaFiere).

A parità di categoria, si privilegiano spire con copertura temporale elevata nel periodo di training, includendo intenzionalmente almeno 1-2 spire con episodi di accuratezza degradata per testare sul campo la separazione tra guasto sensore e anomalia di traffico.

### Invarianti anti-leakage e fuso orario
- Nessuna statistica (mediana, MAD, scaler, residui attesi, soglie quantiliche) può essere calcolata includendo validation o test.
- Tutte le feature lag (`1h`, `24h`, `168h`) e le finestre mobili sono strettamente causali per singola spira (nessun attraversamento tra spire diverse).
- I dati meteo Open-Meteo vengono scaricati in `timezone=GMT` su finestra estesa `±1 giorno` e convertiti localmente in `Europe/Rome` con transizioni DST reali (vedi §9).
- La scala del rumore varia fortemente tra la notte (es. 03:00) e le ore di punta (es. 08:00 / 18:00): la normalizzazione dei residui dovrà quindi essere **eteroschedastica** (calibrata per spira e fascia oraria / regime, mai una deviazione standard globale unica).

---

## 7. Architettura modellistica pianificata (Fasi 2 e 3)

Per confrontare paradigmi realmente diversi, si costruiranno tre baseline con ruoli complementari:
1. **Baseline 1 (Statistica robusta):** decomposizione stagionale multipla (giornaliera + settimanale) con scoring dei residui via **mediana e MAD** per spira e fascia oraria. Semplice, trasparente, sensibile a picchi/crolli puntuali, ma cieca al meteo e alle interazioni non lineari.
2. **Baseline 2 (Density/Isolation-based):** `IsolationForest` (con confronto su `LocalOutlierFactor`) su feature causali temporali, lag e meteo. Cattura combinazioni inusuali di contesto, ma può risultare meno interpretabile e sensibile alla contaminazione del training.
3. **Baseline 3 (Forecasting-based):** regressore `LightGBM` / `HistGradientBoostingRegressor` che stima il flusso atteso condizionato a calendario, lag causali e meteo, usando lo scarto osservato-predetto normalizzato per la scala d'errore locale (calibrata su residui out-of-sample / validation) come score di anomalia.

In Fase 3 si valuterà se combinare i tre segnali (ensemble pesato, cascata o voto di concordanza per Tier 1 + persistenza multi-ora per anomalie collettive in Tier 2), promuovendo solo la configurazione che migliora in modo dimostrabile le baseline singole sulla finestra di validation.

---

## 8. Protocollo di valutazione senza ground truth

In assenza di etichette vere esaustive, nessuna singola metrica è sufficiente. Il sistema sarà valutato incrociando **tre pilastri indipendenti** sul test sigillato (`2025-07-01` → `2025-09-30`):

1. **Iniezione controllata di anomalie sintetiche non banali:**
   - Tassonomia realistica iniettata su finestre del test: picchi moderati (+2.5 / +3.5 MAD locali), crolli parziali (-50% / -70% con accuratezza valida), plateau anomali di 4-6 ore (anomalia collettiva) e shift contestuali (profilo feriale scambiato con festivo).
   - Evitate anomalie grossolane che falsano il recall al 100%; metriche calcolate: `PR-AUC`, `F0.5` (Tier 1), `F1` (Tier 2) e ritardo di rilevamento sulle anomalie collettive.
2. **Validazione su eventi cittadini reali documentati (15-20 eventi):**
   - Catalogo esterno indipendente (partite Bologna FC al Dall'Ara, manifestazioni/fiere a BolognaFiere, incidenti gravi o chiusure documentate dalla stampa locale e comunicati comunali) verificato su finestra spazio-temporale coerente (spire e ore interessate), mantenendo separata questa sorgente dalle anomalie sintetiche.
3. **Analisi di stabilità e operatività:**
   - Sensitivity analysis al variare di soglie, contamination rate e finestre temporali (overlap del nucleo di alert tramite indice di Jaccard), distribuzione degli alert per spira e per ora del giorno (per evitare che una sola spira rumorosa monopolizzi gli allarmi) e verifica del rispetto del budget giornaliero Tier 1.

---

## 9. Criteri di revisione del documento e modifiche tracciate

Ogni eventuale modifica alle scelte definite in questo documento (es. soglia di accuratezza `80%`, numero esatto di spire o definizione della finestra collettiva) che emergerà dall'EDA della Fase 2 o da verifiche successive viene tracciata in modo esplicito con motivazione empirica.

### Registro modifiche post-Fase 1
- **EDA Fase 2a — Sentinella `-1%` e `dst_missing`:** mappata esplicitamente la sentinella `-1%` a `unmeasured` e le ore inesistenti `02:00` dei cambi d'ora primaverili a `dst_missing`.
- **EDA Fase 2a — Rilevatore causale `is_silent_flatline_zero` (`>= 24h` consecutive a 0):** aggiunto dopo la scoperta di un guasto silente di 70 giorni su `#95 Viale Gandhi` con accuratezza nominale alta.
- **Revisione pre-pubblicazione — Correzione fuso orario Open-Meteo (`GMT → Europe/Rome` DST):** la query iniziale con `timezone=Europe/Rome` restituiva un offset fisso `GMT+1` privo di transizioni DST; `src/data_loading.py` è stato aggiornato per scaricare in `timezone=GMT` su finestra `±1 giorno` e convertire localmente via `tz_convert("Europe/Rome")` (con aggregazione deterministica dell'ora doppia autunnale `2024-10-27 02:00` e allineamento causale `[t-1, t]` della precipitazione), rieseguendo una sola volta la pipeline senza modificare iperparametri, pesi o budget.
