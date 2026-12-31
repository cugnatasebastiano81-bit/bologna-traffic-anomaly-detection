# Predire l'Imprevedibile: Sistema di Rilevamento Anomalie nel Traffico Urbano di Bologna

**Report Tecnico — Caso di Studio Operativo su Dati Aperti del Comune di Bologna**  
**Finestra dati analizzata:** `2024-01-01` → `2025-09-30` (21 mesi, ora civile `Europe/Rome` con DST reale)  
**Riproducibilità:** Python `3.12`, seed fisso `RANDOM_SEED = 42`, pipeline 100% offline dopo download iniziale con verifica SHA-256, 43 test unitari/anti-leakage verdi (`pytest -W error`)  

---

## Executive Summary

Questo caso di studio traduce un'esigenza operativa tipica della gestione della mobilità urbana — *"segnalare quando succede qualcosa di insolito nel traffico cittadino"* — in un **sistema riproducibile end-to-end** costruito sui flussi orari aperti delle spire induttive del **Comune di Bologna** integrati con il dataset gemello di **accuratezza oraria dei sensori**, le serie meteorologiche storiche **Open-Meteo** (scaricate in `GMT` e convertite localmente in ora civile `Europe/Rome` con transizioni DST reali) e il calendario delle festività nazionali e bolognesi (incluso **San Petronio**, 4 ottobre).

Le decisioni architetturali e i risultati principali verificati sulla finestra di **Test (`2025-07-01` → `2025-09-30`, configurazione e soglie congelate su Validation senza re-tuning)** sono i seguenti:

1. **Separazione tra guasti sensore e anomalie di traffico — con trasparenza sulle ore `degraded`:** la policy di accuratezza (`>= 80%` valida, `50–79%` degradata, `< 50%` e sentinella `-1%` guasto/non rilevato) affiancata a un rilevatore causale di *silent flatline zero* (`>= 24h` consecutive a `0` veicoli con accuratezza alta, emerso dall'EDA su un guasto silente di 70 giorni su `#95 Viale Gandhi`) produce nel Test **`0` alert Tier 1 su tutte le `6.329` ore non valide** (`4.121` `fault`/`unmeasured` + `2.208` `degraded`, incluso un blackout continuo di 41 giorni su `#91 Viale Togliatti`) e **`0` score/alert Tier 2 sulle `4.121` ore `fault`/`unmeasured`** (`sensor_health_leaked = 0`). Per policy, il Tier 2 ammette invece le `2.208` ore `degraded` con flag esplicito `has_degraded_hours`: queste generano **`285` delle `547` ore-alert Tier 2** (`74/226` eventi), di cui **`273` dalla sola spira `#18 Via di Corticella`**. Sul lato opposto, il sistema isola anomalie a sensore integro come `#255 Via S. Mamolo` (`16 settembre 2025`: crollo a `35` veic/h alle `17:00` seguito da **`6` ore consecutive a `0` veicoli** `18:00–23:00` con accuratezza `100%`, probabile chiusura stradale inferita in assenza di ordinanza esterna verificata).
2. **Architettura ibrida a due livelli (Tier 1 + Tier 2):** un unico motore combinato — **LightGBM (forecasting causale 1-step-ahead, `WAPE 7,40%`, `R² = 0,979`) + RobustSeasonalMAD (ancora stagionale robusta)** con fusione anti-eco, *effect-size damping* operativo (`delta_half = 100 veic/h`), modulo collettivo causale di Stouffer (`W = 4h`) ed escalation multi-spira (`>= 3` spire concordi) — serve sia un canale ad alta precision (**Tier 1**, `0,59` alert/giorno sul Test) sia un digest analitico multi-ora (**Tier 2**).
3. **Valutazione trasparente su tre pilastri indipendenti e metrica composita custom (`OCS`):**
   - **Pilastro 1 (anomalie sintetiche non banali a 4 categorie, riportate sia a Top-K sia a soglie congelate e sulla sola fascia diurna `06–22`):** il Sistema Integrato supera tutte e 5 le baseline (`PR-AUC = 0,3148` vs `0,1937` LightGBM **+62,5%**, `0,4200` vs `0,3242` **+29,5%** sulle sole ore diurne `06–22`; `F0.5 Tier 1 = 0,4443` Top-K / `0,3788` soglie congelate vs `0,3105` / `0,2642` LightGBM; `F1 Tier 2 = 0,2648` Top-K / `0,4115` congelate).
   - **Pilastro 2 (17 eventi cittadini reali lug–set 2025 + controllo negativo Ferragosto + baseline casuale):** in **Tier 1** il Sistema Integrato individua **`5/17` eventi** (shift conservativo a giorni interi: `1,42` attesi, **`p = 0,022`**, pari a LightGBM `4/17`; shift orario: `1,33` attesi, `p = 0,005` — supera il caso, ma `5` vs `4` non dimostra superiorità statistica su LightGBM) con **`0` alert a Ferragosto**: concerti Marco Mengoni al Dall'Ara (5–6 luglio, 6 spire), cantiere Tram Via San Donato (26 agosto), Serie A Bologna–Como (30 agosto, 7 spire) e sciopero generale *"Blocchiamo tutto"* + apertura Cersaie (22 settembre: **`5` ore-alert su `3` spire in Tier 1**; **`30` ore-alert su `12` spire in Tier 2**). In **Tier 2** rileva invece `8/17` eventi (`8/17` con filtro direzionale `expected_direction`; `5,39` attesi per caso, `p = 0,132`) contro `12/17` di LightGBM (`10/17` direzionali, `p = 0,004`).
   - **Pilastro 3 (stabilità omogenea e operatività):** miglior stabilità **`Jaccard ±10%` omogenea (`0,812`** vs `0,786` HistGBM e `0,771` LightGBM), concentrazione spaziale ridotta (`Gini = 0,474` vs `0,605` LightGBM) e quota notturna `00–05` nettamente inferiore sia a Top-K (`25,0%` vs `45,7%`) sia a soglie congelate (`37,0%` vs `64,7%`).
   - **Classifica OCS e cause reali del divario (`LightGBM 0,5082` ≈ `HistGBM 0,5036` vs `Integrato 0,4617`):** `LightGBM` e `HistGBM` risultano **sostanzialmente alla pari** (`Δ = 0,0046`, differenze `~0,01` sono dentro la sensibilità a singole ore di bordo e non sono interpretabili), mentre il Sistema Integrato resta terzo per due cause verificate senza re-tuning: (a) **un controllo negativo fallito in Tier 2 a Ferragosto** (`40` ore-alert: `38` `valid` + `2` `degraded`, pari a **`6,78×`** la media trimestrale, che attiva la penalità `0,5×` in OCS; senza tale penalità sarebbe `0,5205`); (b) una minore recall Tier 2 sugli eventi moderati (`8/17` vs `12/17`, `10/17` vs `16/17` anche a budget pareggiato), guidata soprattutto dal **modulo collettivo** e dalla **fusione anti-eco/ancora stagionale** (spegnere il solo damping non recupera eventi a budget pareggiato), oltre al calo di volume medio rispetto a Validation (`Lug -9,3%`, `Ago -35,6%`, `Lug–Ago -21,8%`, `Set -1,7%`, `Test -15,0%`). La sezione 7 analizza in dettaglio questi limiti, la correzione del bug di fuso orario Open-Meteo (tabella *prima vs dopo*) e le azioni per un eventuale Round 2 su un nuovo periodo di Test.

---

## 1. Introduzione e Contesto

Il Comune di Bologna pubblica sul proprio portale Open Data i conteggi orari dei veicoli transitati sulle spire induttive posizionate lungo le principali arterie del centro storico, dei viali di circonvallazione, delle radiali e degli assi di scorrimento, affiancati da un dataset gemello che certifica l'accuratezza percentuale di ogni misura oraria.

Una richiesta aperta — *"capire quando succede qualcosa di insolito nel traffico"* — nasconde tre difficoltà caratteristiche dei sistemi di anomaly detection applicati a serie temporali reali:

1. **Assenza di etichette ufficiali ("ground truth"):** non esiste una colonna `is_anomaly` verificata. Occorre prima fissare contrattualmente *che cosa* costituisce un'anomalia utile al decisore e poi costruire un protocollo di validazione multi-sorgente che dimostri in modo quantitativo dove il sistema funziona e dove fallisce.
2. **Ambiguità tra fenomeno e strumento:** un valore nullo o molto basso può indicare sia una chiusura stradale improvvisa sia un sensore guasto o scollegato. Trattare le due situazioni nello stesso modo rende il sistema inutilizzabile in sala operativa.
3. **Variabilità fisiologica strutturata:** il traffico urbano varia fortemente tra le `03:00` e le `18:00`, tra un martedì feriale e una domenica, tra marzo e la settimana di Ferragosto, nel giorno del patrono San Petronio (4 ottobre) e in presenza di pioggia. Segnalare come anomalo ciò che è prevedibile dal calendario o dal meteo genera *alert fatigue* immediata.

Il progetto segue una sequenza metodologica strutturata: definizione vincolante del problema (Fase 1), preparazione anti-leakage dei dati ed esplorazione orientata alle decisioni (Fase 2a), confronto trasparente di tre paradigmi modellistici eterogenei su finestra di Validation (Fase 2b), composizione e congelamento del sistema integrato (Fase 3a) e valutazione controllata sul Test (Fase 3b). A seguito di una revisione pre-pubblicazione, è stato corretto un bug di fuso orario DST sui dati Open-Meteo ed eseguita **una sola riesecuzione dichiarata** senza alcuna ritaratura di iperparametri, pesi o budget (sezione 6.4).

---

## 2. Problem Framing

Il documento vincolante redatto prima della modellazione (`docs/problem_framing.md`) fissa cinque decisioni fondanti che governano l'intero progetto.

### 2.1 Utenti finali e architettura ibrida a due livelli

Un unico sistema di soglie non può servire contemporaneamente una centrale operativa (che respinge qualsiasi rumore) e un ufficio studi mobilità (che preferisce non perdere eventi graduali). Si adotta quindi un'**architettura ibrida a due livelli** alimentata dallo stesso motore di scoring, affiancata da un terzo canale isolato per la manutenzione della rete di sensori:

| Canale | Destinatario | Cadenza | Requisito operativo | Metrica guida |
|---|---|---|---|---|
| **Tier 1 (Alert prioritari)** | Centrale operativa mobilità / Polizia Locale | Oraria | Solo misure integre (`accuratezza >= 80%`), anomalie forti o multi-spira, budget basso (`<= 1–2` alert/giorno sulla rete monitorata) | `F0.5` (privilegia Precision, anti alert-fatigue) |
| **Tier 2 (Digest analitico)** | Analisti mobilità e pianificazione urbana | Giornaliera / settimanale | Anomalie puntuali moderate, contestuali e **collettive** (multi-ora / multi-spira), accorpate in eventi leggibili; ammesse misure `degraded` (`50–79%`) con bandiera esplicita `has_degraded_hours` | `PR-AUC` + Event Recall su tutte le categorie |
| **`sensor_health` (Isolato)** | Manutenzione impianti / gestione rete spire | Giornaliera | Guasti (`< 50%`), non rilevati (`-1%`), misure degradate e *silent flatline zero* (`>= 24h` a zero) | `0` contaminazioni su `fault`/`unmeasured` (hard gate) |

### 2.2 Definizione operativa di anomalia e tassonomia

Una misura oraria $y(s, t)$ sulla spira $s$ all'ora $t$ è definita **anomalia di traffico** quando devia in modo statisticamente e operativamente significativo dalla distribuzione attesa per la stessa spira condizionata a: (i) ora del giorno e giorno della settimana, (ii) regime calendariale (feriale, weekend, festivo nazionale, San Petronio, ponte, agosto/Ferragosto, periodo natalizio), (iii) condizioni meteo orarie (`Europe/Rome` con DST) e (iv) dinamica recente della spira. Il perimetro copre tre categorie:

- **Puntuali severe:** singola ora con crollo improvviso (es. blocco stradale con sensore integro) o picco estremo.
- **Contestuali:** volumi numericamente ordinari ma incoerenti col contesto (es. profilo domenicale in un feriale, o flusso da ora di punta in una festività).
- **Collettive:** sequenze di `>= 3` ore consecutive con scarti persistenti dello stesso segno (es. cantieri non annunciati, cortei, fiere, afflusso/deflusso eventi), dove il segnale cumulato supera la soglia anche se le singole ore restano moderate.

### 2.3 Perimetro negativo e raffinamenti emersi dall'EDA

Il sistema **non deve** segnalare come anomalie di traffico: (1) guasti dei sensori (`fault`/`unmeasured`/`silent_flatline_zero`), (2) stagionalità e regimi calendariali noti (Ferragosto, Natale, festivi nazionali e San Petronio), (3) l'effetto medio della pioggia ordinaria, (4) artefatti del cambio d'ora legale (DST `Europe/Rome`: `2024-03-31`, `2024-10-27`, `2025-03-30`).

**Raffinamenti espliciti introdotti dopo l'EDA (tracciati prima della modellazione):**
- **Sentinella `-1%` e DST primaverile:** nei dati reali il valore `-1%` indica "dato non rilevato" (`824` celle nel Training, `0,38%` includendo DST). Il **`100%` delle ore inesistenti `02:00–03:00` dei cambi d'ora primaverili** (`40` celle su 20 spire × 2 date) presenta la sentinella `-1%` con `0` veicoli (viceversa, la gran parte dei `-1%` riguarda brevi mancanze di misura fuori DST). Mappare `-1%` a `unmeasured` e l'ora primaverile a `dst_missing` elimina automaticamente i falsi crolli strutturali.
- **Rilevatore causale di silent flatline zero (`>= 24h` consecutive a 0):** l'EDA sul Training ha scoperto un guasto silente di **70 giorni consecutivi** (`2024-08-10` → `2024-10-18`) sulla spira `#95 Viale Gandhi`, con `0` veicoli/giorno ma accuratezza nominale `91–100%`. È stato quindi aggiunto un flag strettamente causale (`is_silent_flatline_zero`) che instrada `1.689` ore al canale `sensor_health` senza guardare nel futuro. **Compromesso operativo esplicito:** per preservare la stretta causalità, le prime `23` ore consecutive a `0` restano valide (consentendo di catturare blocchi brevi come il caso Via S. Mamolo), mentre una chiusura stradale reale prolungata oltre le `24` ore verrebbe classificata come guasto silente.

### 2.4 Split cronologici fissi e disciplina anti-leakage

Si utilizza la finestra di **21 mesi (`2024-01-01` → `2025-09-30`)**, escludendo il biennio anomalo 2020–2021 (shock pandemico):
- **Training (`2024-01-01` → `2025-03-31`, 15 mesi, 218.880 righe):** copre un intero ciclo annuale completo (estate/Ferragosto 2024, San Petronio 2024, Natale 2024) più Q1 2025. Selezione spire, parametri, scaler, modelli e calibrazione OOS dei residui sono stimati **esclusivamente qui**.
- **Validation (`2025-04-01` → `2025-06-30`, 3 mesi, 43.680 righe):** confronto baseline, ablation del sistema integrato e calibrazione/congelamento delle soglie operative.
- **Test (`2025-07-01` → `2025-09-30`, 3 mesi, 44.160 righe):** include estate/Ferragosto 2025, concerti estivi, ripresa settembrina, Cersaie e lo sciopero del 22 settembre. *(Nota di trasparenza sulla tracciabilità Git: nel repository pubblico catalogo eventi, configurazione congelata e risultati Test sono presenti nella medesima fase della cronologia senza timestamp crittografico separato, per cui il "sigillo" cronologico è una disciplina operativa non dimostrabile crittograficamente tramite la sola storia Git; inoltre pesi della fusione e `delta_half` sono scelte progettuali motivate ma non derivate da una grid-search loggata.)*

---

## 3. Dati, Selezione delle Spire e Preprocessing

### 3.1 Fonti dati, correzione DST Open-Meteo e riproducibilità offline

Il modulo `src/data_loading.py` acquisisce i dati tramite API pubbliche salvandoli in cache Parquet locale con scrittura atomica (`os.replace`), retry esponenziale anche su JSON troncati/malformati e **verifica attiva dello SHA-256** ad ogni lettura da cache (`data/raw_checksums.json` + `data/raw/download_manifest.json`):
- **Flussi spire 2024–2025 (Comune di Bologna, API OpenDataSoft v2.1, CC-BY 4.0):** `309.561` righe wide nel 2024 e `228.524` righe fino al 30 settembre 2025 (`45` colonne, incluse `00_00_01_00`..`23_00_24_00`).
- **Accuratezza spire 2024–2025 (CC-BY 4.0):** `334.270` righe nel 2024 e `250.918` righe nel 2025 (`27` colonne, valori stringa con `%` es. `'100%'`, `'83%'`, `'0%'`, `'-1%'`).
- **Meteo storico orario (Open-Meteo Archive API, `lat=44.49, lon=11.34`, CC-BY 4.0):** la revisione pre-pubblicazione ha rilevato che la query `timezone=Europe/Rome` restituisce un offset fisso (CET `GMT+1`, senza transizioni DST), introducendo uno sfalsamento di 1 ora per tutta l'ora legale (~96% di Validation e Test e ~45% del Training). Il modulo è stato corretto per scaricare in **`timezone=GMT`** su finestra estesa `±1 giorno` e convertire localmente via `tz_convert("Europe/Rome")`, producendo **`15.334` ore civili esatte** (`639 giorni × 24h - 2` ore inesistenti primaverili; sull'ora ripetuta `2024-10-27 02:00` le variabili istantanee sono mediate, le precipitazioni sommate e `weather_code` aggregato per massimo). Poiché in Open-Meteo `precipitation`/`rain`/`snowfall` al timestamp `t` sono cumulate sull'ora precedente `[t-1, t]`, il join diretto con il flusso su `[t, t+1)` mantiene le variabili di pioggia **strettamente causali** per il forecasting 1-step-ahead.
- **Calendario:** pacchetto `holidays.country_holidays('IT')` integrato con la festività patronale bolognese di **San Petronio (4 ottobre)**, prefestivi, ponti feriali, agosto feriale, settimana di Ferragosto (`10–20 agosto`) e periodo natalizio (`23 dic – 6 gen`).

### 3.2 Integrità dello schema, deduplicazione e selezione stratificata delle 20 spire

La diagnosi sui dati grezzi (`src/preprocessing.py`) ha risolto tre insidie reali dello schema:
1. **Chiave di join flussi–accuratezza:** la coppia `(data, codice_spira)` / `(data_2, codice_spira_2)` garantisce il `100,0%` di match (superiore al campo `chiave`, talvolta nullo).
2. **Duplicati in accuratezza:** rimosse in modo deterministico `41` coppie duplicate su `(data_2, codice_spira_2)` privilegiando la riga con `chiave` valorizzata.
3. **Mappatura 1-a-1 stabile (`id_uni <-> codice_spira`):** poiché nel dataset esistono spire con `codice_spira` condiviso tra più `id_uni`, la selezione richiede esplicitamente corrispondenza biunivoca 1-a-1.

La **selezione stratificata di 20 spire** è stata eseguita **esclusivamente sul Training (`<= 2025-03-31`)** con copertura minima `>= 450/456` giorni e diversità stradale, ottenendo **4 spire per ciascuno dei 5 strati urbani** (`17 core` con validità `>= 92%` + `3 sensor_health_stress` con validità `65–88%` per mettere alla prova sul campo il canale manutenzione):

| Strato urbano | Spire selezionate (`id_uni` e arteria) | Ruolo speciale |
|---|---|---|
| **Centro / ZTL (4)** | `#276 Via Irnerio`, `#658 Via S. Stefano`, `#535 Via Nosadella`, `#255 Via S. Mamolo` | Tutte `core` |
| **Viali di circonvallazione (4)** | `#353 Viale Vicini`, `#366 P.za Porta S. Mamolo`, `#368 Viale Panzacchi`, `#339 Viale Berti Pichat` | `#339` stress (`83,7%` valide) |
| **Radiali ingresso/uscita (4)** | `#13 Via Murri`, `#314 Via Zanardi`, `#18 Via di Corticella`, `#469 Via S. Donato` | `#469` stress (`82,8%` valide) |
| **Tangenziale / Scorrimento (4)** | `#831 Via C. Colombo`, `#885 Via Marco Polo`, `#308 Tangenziale S. Lazzaro`, `#91 Viale Togliatti` | `#91` stress (`84,5%` valide) |
| **Aree sensibili eventi (4)** | `#95 Viale Gandhi`, `#359 Via Tolmino` (**Stadio Dall'Ara**); `#332 Via Stalingrado`, `#479 Via del Lavoro` (**BolognaFiere**) | Bilanciamento 2+2 |

### 3.3 Pannello finale e garanzie anti-leakage

Il pannello risultante (`data/processed/traffic_panel_20_stations.parquet`) conta **306.720 righe × 60 colonne**, **`0` duplicati** su `(id_uni, timestamp)` e **`0` ore meteo mancanti su righe non-DST** (le uniche `40` righe con meteo `NaN` coincidono esattamente con le `40` righe `dst_missing` primaverili). Tutte le feature lag (`1h`, `2h`, `24h`, `168h`), le finestre mobili (`24h`, mediana 4 settimane alla stessa ora) e le differenze sono calcolate **strettamente per singola spira su `flow_clean`** (dove guasti e flatline sono mascherati a `NaN` per evitare falsi zeri nei lag) e verificate da test automatici di invarianza a perturbazioni del futuro (`tests/test_preprocessing.py`).

---

## 4. Esplorazione Orientata alle Decisioni (Solo Training)

Tutta l'EDA (`notebooks/01_eda.ipynb`) è stata condotta esclusivamente sul Training (`2024-01-01` → `2025-03-31`) per rispondere a cinque domande operative:

1. **Copertura spaziale equilibrata:** le 20 spire coprono uniformemente centro storico, circonvallazione, direttrici nord/sud/est/ovest e i due poli attrattori (Dall'Ara e BolognaFiere), con flussi medi giornalieri compresi fra `4.588` (`#308 Tangenziale`) e `25.237` veicoli/giorno (`#353 Viale Vicini`).
2. **Salute dei sensori vs zeri diurni:** il **99,2% degli zeri diurni (`07:00–21:00`)** nel Training (`2.261` ore) è spiegato da guasti (`< 50%`), dati non rilevati (`-1%`), ore degradate o dal *silent flatline zero* di 70 giorni su `#95 Viale Gandhi`; restano solo `17` ore isolate valide a zero (`0,75%`) in 15 mesi. Ignorare l'accuratezza trasformerebbe la quasi totalità degli alert di crollo in falsi positivi di manutenzione.
3. **Eteroschedasticità marcata:** la scala robusta del rumore (MAD) alle ore di punta (`18:00` e `08:00`) è rispettivamente **9,3×** e **8,7×** superiore rispetto alle `03:00` di notte (`89,3` e `83,8` vs `9,6` veic/h). Qualsiasi soglia globale unica sulla deviazione standard sarebbe simultaneamente cieca di notte e satura di falsi allarmi di giorno: la normalizzazione **eteroschedastica per `(id_uni, is_weekend, hour)`** è quindi obbligatoria.
4. **Regimi calendariali bolognesi (valori mediani da `01_eda.ipynb`):** rispetto a un giorno feriale ordinario (`100,0%`), i volumi giornalieri mediani calano nettamente a **San Petronio (`81,1%`, `-18,9%`)**, nei **Weekend (`78,6%`)**, nel **Periodo natalizio (`75,5%`)**, in **Agosto feriale (`72,8%`)**, nei **Festivi nazionali (`59,2%`)** e nella **Settimana di Ferragosto (`47,1%`, `-52,9%`)**. Modellare esplicitamente `day_regime` evita tempeste di falsi allarmi nei giorni festivi.
5. **Effetto meteo differenziato per strato e anomalie collettive:** con il meteo DST-allineato, la pioggia forte (`>= 2 mm/h`) riduce i flussi in `centro_ztl` (`-4,7%`), mentre su `viali` (`+1,25%`), `eventi` (`+1,27%`) e `tangenziale` (`+0,55%`) la pioggia leggera produce un lieve incremento (spostamento modale da bici/piedi ad auto). Nel Training l'**alluvione di Bologna (19–21 ottobre 2024)** genera una chiara firma collettiva multi-ora e multi-spira, convalidando il disegno del modulo collettivo.

![Salute dei sensori e scoperta del silent flatline zero su Training](../results/eda/02_sensor_health_and_flatline.png)

![Profili orari ed eteroschedasticità 9.3x su Training](../results/eda/03_hourly_profiles_and_heteroscedasticity.png)

---

## 5. Modelli: Tre Baseline Eterogenee e Sistema Integrato

Tutti i modelli implementano un contratto uniforme (`src/models.py`, `src/ensemble.py`) con guardia runtime anti-leakage (`fit()` solleva `ValueError` se riceve righe `val` o `test`), addestramento solo su ore valide `Tier 1` e mascheramento obbligatorio a `NaN` su tutte le righe `fault`/`unmeasured`/`dst_missing`.

### 5.1 Confronto delle tre baseline (e varianti di controllo) su Validation

| Baseline | Natura e design | Cosa cattura naturalmente | Cosa NON cattura | Ipotesi sui dati e verifica empirica |
|---|---|---|---|---|
| **B1: `RobustSeasonalMADDetector`** | Decomposizione stagionale multipla robusta: profilo gerarchico `(id_uni, day_regime, day_of_week, hour)` + fattore stagionale mensile su giorni ordinari + MAD eteroschedastico `(id_uni, is_weekend, hour)`. *(Preferita a `STL` monostagionale perché modella nativamente festività mobili e regimi bolognesi irregolari.)* | Picchi/crolli puntuali, scambi contestuali feriale/festivo e **ore interne dei plateau collettivi** (non adatta il riferimento ai lag recenti). | Effetti meteo (pioggia/neve), interazioni non lineari e trend rapidi intra-settimanali (`WAPE 13,15%`, `R² = 0,930`). | Assume stazionarietà stagionale del profilo e simmetria del MAD. L'eteroschedasticità è gestita, ma nelle ore `02–05` il MAD piccolo inflaziona gli z-score (`69,2%` dei Top-K in fascia notturna). |
| **B2: `IsolationForestDetector`** *(+ confronto `LocalOutlierFactor`)* | Modelli isolation/density per singola spira su 26 feature causali (flusso, lag, scarti relativi, calendario ciclico, meteo) con imputazione mediana e `RobustScaler` solo su Training. | Combinazioni multivariate rare nello spazio congiunto `(traffico, calendario, meteo)` senza ipotesi parametriche. | Anomalie condizionali di flusso quando le covariate sono ordinarie (`PR-AUC = 0,024` IF, `0,020` LOF). | **Ipotesi violata nei dati reali ("trappola delle covariate rare"):** isola i punti rari in $X$ — cioè **festivi (`29,1×` tasso alert!) e piogge forti (`16 giu 09:00 CEST, 6,6 mm/h`)** — anche quando il traffico è ordinario (mediana `abs(z_LGBM) = 0,46`, intervallo `0,03–2,01` sulle prime 10 spire segnalate da IF). |
| **B3: `ForecastResidualDetector` (`LightGBM`)** *(+ confronto `HistGradientBoosting`)* | Regressore causale 1-step-ahead (`loss=L1`) su 38 feature (spira, strato, calendario, lag causali, meteo). La scala MAD eteroschedastica è calibrata **esclusivamente su residui out-of-sample** da CV cronologica espansiva (3 fold) interna al Training. | Miglior stima del flusso atteso (`MAE 49,8`, `WAPE 7,50%`, `R² = 0,975`), meteo-consapevole, eccellente su crolli parziali (`97,1%` event recall Tier 2) e `0,0h` di ritardo sull'inizio dei plateau. Batte `HistGBM` (`WAPE 7,60%`) sulle metriche principali. | Due limiti strutturali emersi su Validation: (1) **effetto eco autoregressivo a `t+1`** dopo un picco acuto (`flow_lag_1h` trascina la previsione generando un falso crollo speculare, es. `#658 Via S. Stefano 26/06 04:00: z = -39,7` su traffico normale); (2) parziale adattamento del lag sulle ore 2–5 di un plateau prolungato. | Assume che i lag recenti riflettano uno stato normale. Quando l'ora `t` è anomala, l'ipotesi si rompe all'ora `t+1` (eco) e nei plateau prolungati. |

![Effetto eco autoregressivo di LightGBM e complementarità con Seasonal MAD su Validation](../results/baselines/04_autoregressive_echo_and_complementarity.png)

![La trappola delle covariate rare in IsolationForest su Validation](../results/baselines/05_isolation_forest_covariate_trap.png)

### 5.2 Architettura del Sistema Integrato (`src/ensemble.py`) e Ablation su Validation

Sulla base delle evidenze di Validation (`notebooks/03_sistema_finale.ipynb`), `IsolationForest`/`LOF` sono esclusi per parsimonia dal motore finale, mentre **`LightGBM` (B3)** e **`RobustSeasonalMAD` (B1)** vengono integrati in quattro stadi strettamente causali:

1. **Fusione puntuale anti-eco (`anchored_blend`):** richiede concordanza di segno tra `z_lgb` e `z_seas`. Quando concordano, limita l'escursione di `|z_lgb|` rispetto all'ancora stagionale (`min(|z_lgb|, 2·|z_seas| + 1,5)`) fondendola con peso `0,65/0,35`; quando discordano (eco a `t+1`), applica uno smorzamento severo (`0,10 · |z_seas|`), abbattendo l'eco di `#658` da `-39,7` a **`0,002`**.
2. **Effect-size damping operativo (`delta_half = 100 veic/h`):** moltiplica lo score concordante per $\frac{\Delta_{\text{abs}}}{\Delta_{\text{abs}} + 100}$, dove $\Delta_{\text{abs}} = \min(|y - y_{\text{atteso,LGB}}|, |y - y_{\text{atteso,Seas}}|)$. Attenua le micro-variazioni notturne (`+25 veic/h` → `0,20×`) preservando blocchi diurni e deflussi eventi (`+800 veic/h` → `0,89×`).
3. **Modulo anomalie collettive causali (`W = 4h`):** calcola la statistica di Stouffer causale sulla combinazione `0,65 · clip(z_seas, ±8) + 0,35 · clip(z_lgb, ±8)` richiedendo persistenza di segno su `>= 75%` della finestra (minimo 3 ore), integrata in Tier 2 con peso teorico $1/\sqrt{4} = 0,50$ e flag dedicato `is_collective_alert`.
4. **Escalation multi-spira e canale `sensor_health`:** se nello stesso timestamp `>= 3` spire valide segnalano simultaneamente lo stesso segno (`point_score >= 2,5`), si attiva `is_multi_station_event` con soglia di escalation Tier 1 (`0,70 · tau_tier1`). I guasti sensore sono isolati in ticket manutentivi contigui (`extract_sensor_health_incidents`).

**Progressione di ablazione verificata su sola Validation (`2025-04-01` → `2025-06-30`):**

| Configurazione (Validation) | PR-AUC | F0.5 Tier 1 | F1 Tier 2 | Ev. Rec. Coll. T2 | Quota Notte T1 | Max Spira T1 | Sensor Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1: Seasonal MAD | 0,1051 | 0,1566 | 0,1805 | 0,4375 | 69,2% | 29,7% | 0 |
| B3: LightGBM | 0,1205 | 0,1890 | 0,2130 | 0,8125 | 60,4% | 22,0% | 0 |
| Step 1: Anti-eco (`dh=0, c=0`) | 0,1489 | 0,2052 | 0,2419 | 0,7500 | 58,2% | 24,7% | 0 |
| Step 2: + Effect-size (`dh=100, c=0`) | 0,1897 | **0,2592** | **0,2653** | **1,0000** | **42,3%** | 15,4% | 0 |
| **Step 3 (Congelato): Blend + Coll (`dh=100, c=0,50`)** | **0,1937** | **0,2592** | 0,2581 | 0,7500 | **42,3%** | 15,4% | **0** |

**Trade-off trasparente emerso in ablazione (Validation):** l'introduzione del modulo collettivo (Step 3) migliora `PR-AUC` (`0,1897 → 0,1937`), lascia invariato Tier 1 (`F0.5 = 0,2592`) e permette la marcatura esplicita dei blocchi multi-ora nel digest analitico, **ma peggiora su Validation sia `F1 Tier 2` (`0,2653 → 0,2581`) sia la event recall sui `collective_plateau` sintetici (`1,000 → 0,750`)** perché il termine collettivo assorbe parte del budget fisso Tier 2 su sequenze reali prolungate.

Soglie calibrate e congelate su Validation (budget target `1,8` alert/giorno Tier 1, `9,0` ore/giorno Tier 2): `tau_tier1 = 4,6632`, `tau_tier1_escalation = 3,2642`, `tau_tier2 = 2,4082`, `tau_collective = 5,2754`.

![Ablazione progressiva del Sistema Integrato su Validation](../results/system_final/01_validation_ablation_progression.png)

---

## 6. Protocollo di Valutazione Senza Ground Truth e Risultati sul Test

Per rispondere alla domanda *"come sappiamo se il sistema funziona in assenza di etichette?"*, il modulo `src/evaluation.py` e `notebooks/04_valutazione.ipynb` eseguono un protocollo a **tre pilastri indipendenti** sul Test (`2025-07-01` → `2025-09-30`, 92 giorni, 44.160 ore-spira).

**Chiarimento metodologico sulle soglie nei tre pilastri:**
- **Pilastro 2 (17 eventi reali) e Pilastro 3 (`Alert/g T1`, `Gini`, `Jaccard ±10%`):** applicano in modo rigorosamente simmetrico a tutti e 6 i modelli le **soglie congelate su Validation (`tau_*`)**, senza leggere i quantili del Test.
- **Pilastro 1 (anomalie sintetiche) e Quota Notturna `00–05`:** per separare qualità di ranking e calibrazione di soglia, riportiamo **entrambe le letture** con etichette esplicite: (i) **Top-K sul Test a budget pareggiato** (`2` alert/giorno Tier 1, `10`/giorno Tier 2, usato nel termine `F0.5` dell'OCS) e (ii) **soglie congelate su Validation (`tau_*`)**. Inoltre, poiché tutte le anomalie sintetiche in `src/models.py` sono iniettate nelle ore **`06:00–22:00`** (nessuna iniezione tra `00:00` e `05:00`, dove ogni alert è un errore per costruzione e l'*effect-size damping* trae vantaggio strutturale), riportiamo anche la **valutazione sulla sola finestra diurna `06:00–22:00`**.

### 6.1 Metrica composita custom (`OCS` — Operational Composite Score)

Per sintetizzare in un unico indice le priorità del Problem Framing, definiamo $\text{OCS} \in [0, 1]$:
$$\text{OCS} = \Big(0.35 \cdot F_{0.5}^{(\text{Tier 1})} + 0.25 \cdot \text{Tier2Rank} + 0.25 \cdot \text{RealEventRecall}_{\text{pen}} + 0.15 \cdot \text{OpStability}\Big) \times \text{HealthGate}$$
dove:
- **$F_{0.5}^{(\text{Tier 1})}$ (35%):** F-beta con $\beta=0,5$ a budget Top-K Tier 1 sulle anomalie sintetiche.
- **$\text{Tier2Rank} = 0,5\cdot\text{PR-AUC} + 0,5\cdot\text{MeanEventRecall}_{\text{Tier 2}}$ (25%):** ranking e copertura sulle 4 categorie sintetiche.
- **$\text{RealEventRecall}_{\text{pen}}$ (25%):** recall Tier 2 (soglie congelate) sul catalogo esterno di 17 eventi reali, moltiplicata per $\max(0.5, 3.0 / r_{\text{Ferr}})$ se il tasso di alert Tier 2 a Ferragosto supera `3×` la media trimestrale.
- **$\text{OpStability} = 0,5\cdot\text{Jaccard}_{\pm 10\%} + 0,5\cdot(1 - \text{Gini}_{\text{spire}})$ (15%):** robustezza del nucleo Tier 1 con **definizione identica `tau ±10%` per tutti i 6 modelli** ed equità di copertura spaziale.
- **$\text{HealthGate} \in \{0, 1\}$:** vincolo *hard* (`0` se emerge anche un solo score non-`NaN` su ore `fault`/`unmeasured`).

### 6.2 Tabella comparativa completa sul Test (`2025-07-01` → `2025-09-30`, meteo DST corretto)

| Modello | OCS *(no pen.)* | WAPE Test | PR-AUC *(06–22)* | F0.5 T1 Top-K *(congel.)* | F1 T2 Top-K *(congel.)* | Ev. Reali T1 / T2 *(dir.)* | Ferr. T1 / T2× | Alert/g T1 | Notte T1 Top-K *(congel.)* | Gini | Jacc. ±10% | Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: Seasonal MAD | 0,3753 *(0,4562)* | 15,44% | 0,1588 *(0,2804)* | 0,2570 *(0,2577)* | 0,2004 *(0,2562)* | 2/17 · 11/17 *(9/17)* | 19 / 8,61× | 0,72 | 44,0% *(60,6%)* | **0,418** | 0,750 | 0 |
| B2: IsolationForest | 0,1807 *(0,2542)* | — | 0,0106 *(0,0136)* | 0,0054 *(0,0121)* | 0,0268 *(0,0357)* | **5/17** · 10/17 *(6/17)* | **189 / 20,24×** | **5,05** | 8,2% *(8,8%)* | 0,411 | 0,580 | 0 |
| B2b: LOF | 0,2769 *(0,2769)* | — | 0,0232 *(0,0296)* | 0,0749 *(0,0502)* | 0,0555 *(0,0610)* | 2/17 · 9/17 *(5/17)* | 2 / 1,11× | 0,87 | 15,2% *(16,3%)* | 0,558 | 0,692 | 0 |
| B3: LightGBM | **0,5082** *(0,5082)* | **7,40%** | 0,1937 *(0,3242)* | 0,3105 *(0,2642)* | 0,2218 *(0,3268)* | 4/17 · **12/17** *(10/17)* | 2 / 0,60× | 0,55 | 45,7% *(64,7%)* | 0,605 | 0,771 | 0 |
| B3b: HistGBM | 0,5036 *(0,5036)* | 7,52% | 0,1889 *(0,3337)* | 0,3051 *(0,2653)* | 0,2218 *(0,2950)* | 3/17 · **12/17** *(10/17)* | 2 / 0,57× | 0,49 | 48,4% *(77,8%)* | 0,626 | 0,786 | 0 |
| **Sistema Integrato** | 0,4617 ***(0,5205)*** | **7,40%** | **0,3148** ***(0,4200)*** | **0,4443** ***(0,3788)*** | **0,2648** ***(0,4115)*** | **5/17** · 8/17 *(8/17)* | **0** / **6,78×** | **0,59** | **25,0%** ***(37,0%)*** | 0,474 | **0,812** | **0** |

### 6.3 Sintesi sui tre pilastri e verifica contro il caso

1. **Pilastro 1 — Anomalie sintetiche non banali (doppia lettura + controllo diurno `06–22`):**
   - Sulle 24 ore il Sistema Integrato supera nettamente LightGBM sia a **Top-K** (`PR-AUC 0,3148` vs `0,1937` **+62,5%**, `F0.5 Tier 1 = 0,4443` vs `0,3105` **+43,1%**, `F1 Tier 2 = 0,2648` vs `0,2218`) sia a **soglie congelate su Validation** (`F0.5 Tier 1 = 0,3788` vs `0,2642` **+43,4%**, `Precision Tier 1 = 45,5%` vs `33,7%`, `F1 Tier 2 = 0,4115` vs `0,3268`).
   - Restringendo la valutazione alle **sole ore diurne `06:00–22:00`** (eliminando il vantaggio del damping sulle ore notturne prive di iniezioni), il margine si ridimensiona come atteso ma **resta ampio e netto**: `PR-AUC = 0,4200` vs `0,3242` (**+29,5%**), `F0.5 Tier 1 = 0,5032` vs `0,4122` (**+22,1%** Top-K) e `0,4555` vs `0,3590` (**+26,9%** soglie congelate).
2. **Pilastro 2 — Eventi reali indipendenti (`docs/real_events_catalog_test_2025.csv`, 17 eventi) e baseline casuale:**
   - **Confronto col livello casuale (permutazioni circolari temporali):** poiché il criterio di rilevazione richiede almeno `1` ora-alert nella finestra dell'evento (es. `EV10` è colpito da `1` ora su `648`), è essenziale confrontare i risultati col caso. In **Tier 1** il Sistema Integrato ottiene **`5/17`**: con shift circolari orari (`1.000` repliche, `seed=42`) la media casuale è `1,33` (`[0, 3]`, `p = 0,005`), mentre con **shift conservativi a giorni interi** (che preservano la distribuzione dell'ora del giorno, 91 shift esatti) la media casuale è `1,42` (`p = 0,022`, identico a LightGBM `4/17`). Il risultato supera quindi il caso, ma **`5` eventi contro `4` non dimostra superiorità statistica su LightGBM**. In **Tier 2** il Sistema Integrato ottiene **`8/17`** contro **`5,39` attesi** (`[2, 8]`, `p = 0,132`, non significativo al 5%), mentre LightGBM (`12/17` vs `5,28`, `p = 0,004`) e HistGBM (`12/17` vs `5,69`, `p = 0,004`) superano nettamente il caso. Applicando anche la coerenza di segno (`expected_direction`), il Sistema Integrato mantiene **`8/17`**, mentre LightGBM e HistGBM scendono da `12/17` a **`10/17`**.
   - **Grandi eventi rilevati dal Sistema Integrato:** **Marco Mengoni allo Stadio Dall'Ara (5–6 luglio)** come #1 e #3 alert del trimestre (`1.839` e `1.886 veic/h` alle `00:00` su `#91 Viale Togliatti`, `12` ore-alert Tier 1 su **6 spire**, zero eco a `t+1`); **allargamento cantiere Tram Via San Donato (26 agosto)** rilevato in **Tier 1** su `#308 Tangenziale` (`523` vs `249` attesi); **Serie A Bologna–Como (30 agosto)** in Tier 1 su **7 spire**; **sciopero generale *"Blocchiamo tutto"* + apertura Cersaie (22 settembre)** con **`5` ore-alert su `3` spire in Tier 1** e **`30` ore-alert su `12` spire in Tier 2** (`#332 Via Stalingrado` crollata a `270` vs `1.019` attesi alle 13:00); più in Tier 2 nubifragio 8 luglio, Fabri Fibra 10 luglio e allerta arancione COC 21 agosto.
   - **Caso emblematico sul Test (`#255 Via S. Mamolo`, `16 settembre 2025`):** il flusso crolla da `543` (`16:00`) a **`35` veicoli/ora alle `17:00`** e poi a **`0` veicoli/ora per 6 ore consecutive (`18:00–23:00`)** con accuratezza `100%`. Tier 1 segnala le prime 3 ore (`17:00–19:00`) e il modulo collettivo Tier 2 copre il resto del blocco (`20:00–23:00`). Pur trattandosi di una **probabile chiusura stradale inferita** dall'integrità del sensore (nessuna ordinanza comunale esterna verificata), illustra bene la complementarità fra Tier 1 e modulo collettivo.
   - **Controllo negativo Ferragosto (`15 agosto 2025`):** risultato **opposto fra i due livelli**: in **Tier 1** il Sistema Integrato registra **`0` alert** (vs `2` LightGBM, `19` Seasonal MAD e **`189`** IsolationForest); in **Tier 2** produce però **`40` ore-alert** (`38` su ore `valid` e `2` su ore `degraded`, pari a `6,78×` la media trimestrale), fallendo il controllo negativo `<= 3×` e subendo la penalità `0,5×` in OCS.
3. **Pilastro 3 — Stabilità omogenea, equilibrio operativo e trasparenza `sensor_health`:**
   - A parità esatta di definizione (`tau ±10%` Tier 1), il Sistema Integrato raggiunge la stabilità più alta (**`Jaccard = 0,812`** vs `0,786` HistGBM e `0,771` LightGBM; includendo anche `delta_half 80/120` la media locale del sistema è `0,842`).
   - La concentrazione spaziale scende da `Gini = 0,605` (`LightGBM`) a **`0,474`** e la quota notturna `00–05` cala da `45,7%` a **`25,0%`** a Top-K (e da `64,7%` a **`37,0%`** sulle soglie congelate).
   - Sulle **`6.329` ore non valide Tier 1** del Test (`783` episodi, tra cui 41 giorni di guasto su `#91 Viale Togliatti` e 21 giorni `-1%` su `#339 Viale Berti Pichat`), Tier 1 emette **`0` alert** e Tier 2 emette **`0` score/alert sulle `4.121` ore `fault`/`unmeasured`** (`HealthGate = 1`), ma **`285` delle `547` ore-alert Tier 2** (`74/226` eventi, con flag `has_degraded_hours = True`) provengono dalle `2.208` ore `degraded` — **`273` dalla sola `#18 Via di Corticella`**.

### 6.4 Trasparenza sulla singola riesecuzione dopo il fix del fuso meteo

La tabella seguente documenta l'effetto della sola correzione del bug DST Open-Meteo (`GMT → Europe/Rome`) e dell'armonizzazione del Jaccard `±10%`, **a iperparametri, pesi e budget invariati**:

| Versione | OCS LightGBM | OCS HistGBM | OCS Integrato *(no pen. Ferr.)* | WAPE Test LGB | Eventi T1 / T2 Integrato | Eventi T2 LightGBM | Jaccard ±10% Integrato / LGB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pre-fix (meteo offset fisso CET, Jaccard misto) | 0,5269 | 0,5096 | 0,4754 *(0,5416)* | 7,43% | 4/17 · 9/17 | 13/17 | 0,825 (Nota) / 0,848 |
| **Post-fix (meteo GMT→DST, Jaccard ±10% omogeneo)** | **0,5082** | **0,5036** | **0,4617** ***(0,5205)*** | **7,40%** | **5/17 · 8/17** | **12/17** | **0,812 / 0,771** |

*Nota: nella prima versione il valore pubblicato `0,852` includeva anche `delta_half 80/120`; su solo `tau ±10%` era `0,825`. Inoltre, tra `LightGBM` (`0,5082`) e `HistGBM` (`0,5036`) il margine è di soli `0,0046` punti: usando, per la sola ora doppia autunnale `2024-10-27 02:00` del Training, il meteo della prima delle due ore sovrapposte invece della loro aggregazione (`scripts/run_diagnostics.py` → `results/evaluation/diagnostics_summary.json`), il primo posto si inverte (`LightGBM 0,4964`, `HistGBM 0,5075`) e gli eventi Tier 2 di LightGBM passano da `12/17` a `11/17`. I due modelli di gradient boosting vanno quindi letti come sostanzialmente alla pari sull'OCS, mentre il Sistema Integrato resta terzo in tutti i casi.*

![Tre casi reali emblematici rilevati sul Test](../results/evaluation/02_test_pillar2_real_events_cases.png)

![Stabilità Jaccard, distribuzione oraria Tier 1 e canale sensor_health sul Test](../results/evaluation/03_test_pillar3_stability_and_operations.png)

![Metrica composita OCS e frontiera di trade-off sul Test](../results/evaluation/04_test_ocs_and_tradeoffs.png)

---

## 7. Limiti e Discussione Critica

Un sistema di anomaly detection vale tanto per i propri risultati quanto per la chiarezza sui propri punti di rottura.

1. **Classifica OCS e cause reali del divario in Tier 2 (`LightGBM 0,5082` ≈ `HistGBM 0,5036` vs `Integrato 0,4617`):**
   - **Stabilità della classifica:** `LightGBM` (`0,5082`) e `HistGBM` (`0,5036`) sono **sostanzialmente alla pari**; differenze dell'ordine di `~0,01` in OCS non sono interpretabili e possono invertirsi per una singola ora di disambiguazione DST nel Training. Il Sistema Integrato resta terzo in tutti i casi.
   - **Controllo negativo Ferragosto Tier 2 fallito (`6,78×`):** il 15 agosto il Tier 2 del Sistema Integrato genera `40` ore-alert (`38` `valid` + `2` `degraded`, trainate dal modulo collettivo e dall'ancora stagionale sul festivo estivo), facendo scattare la penalità `0,5×` che costa `-0,0588` punti di OCS (senza penalità: `0,5205`).
   - **Ruolo prevalente di modulo collettivo e fusione anti-eco/ancora stagionale (non del solo damping):** l'ablazione controfattuale riproducibile in `scripts/run_diagnostics.py` (`results/evaluation/diagnostics_summary.json`, con soglie ricalibrate solo su Validation) mostra che disattivare il solo *effect-size damping* **non recupera eventi a budget pareggiato** (`9/17` congelati, `10/17` a budget pareggiato, Ferragosto `5,7×`), mentre spegnere il **modulo collettivo** risale a `10/17` (`12/17` a budget pareggiato, Ferragosto `4,7×`) e spegnere entrambi arriva a `9/17` (`13/17` a budget pareggiato, Ferragosto `4,0×`, ancora sotto `16/17` di LightGBM). Al calo di volume medio rispetto a Validation (`Lug -9,3%`, `Ago -35,6%`, `Lug–Ago -21,8%`, `Set -1,7%`, `Test -15,0%` su medie orarie valide appaiate, riprodotte in `notebooks/04_valutazione.ipynb` e `diagnostics_summary.json`) si sommano quindi soprattutto il **modulo collettivo** e la **struttura di fusione con l'ancora stagionale**.
   - **Sintesi difendibile:** il Sistema Integrato è **nettamente superiore in Tier 1** (`F0.5 +43%`, `0` alert a Ferragosto, miglior Jaccard `0,812`, minor Gini `0,474`, `5/17` eventi reali con `p = 0,022` day-shift), ma **inferiore a LightGBM/HistGBM in Tier 2** (`8/17` vs `12/17`, controllo negativo Ferragosto fallito, `52%` delle ore-alert su sensori `degraded`).
2. **Contaminazione operativa del Tier 2 da sensori `degraded` (`50–79%`):**
   - Ammettere le ore `degraded` nel Tier 2 produce `285` ore-alert su `547` (`273` dalla sola `#18 Via di Corticella`): in un utilizzo reale questo rumore di semi-guasto degraderebbe il digest analitico. Conviene trattare le ore `degraded` con soglia più restrittiva o instradarle interamente a `sensor_health`.
3. **Meteo storico d'archivio a posteriori (non real-time):**
   - La pipeline utilizza serie meteorologiche d'archivio Open-Meteo (rianalisi ERA5 a posteriori). In un impiego in tempo reale servirebbero previsioni meteorologiche o osservazioni da stazioni locali, dove l'accuratezza `WAPE = 7,40%` potrebbe ridursi.
4. **Limitazione intrinseca dei conteggi orari (Diagramma Fondamentale del Traffico):**
   - Le spire misurano solo il **flusso** $q$ (veicoli/ora), non la **velocità** $v$ né la densità $k$ ($q = k \cdot v$). Una congestione severa a passo d'uomo può produrre lo stesso flusso orario di una circolazione scorrevole a medio carico: il sistema cattura blocchi completi ($q \to 0$) e picchi di domanda, ma può non vedere code lente brevi (`< 30–40` minuti).
5. **Zone d'ombra, copertura spaziale parziale, compromesso flatline `24h` e Concept Drift:**
   - I guasti prolungati lasciano scoperte singole arterie (es. `#91 Viale Togliatti` per 41 giorni); le 20 spire rappresentano un campione stratificato ma non l'intera rete; una chiusura reale di durata `>= 24h` verrebbe filtrata dal rilevatore causale di flatline; infine, i cantieri del **Tram (Linea Rossa e Linea Verde)** e nuove regolazioni ZTL inducono *concept drift* strutturale che richiede ri-addestramento periodico.
6. **Scenari in cui il sistema NON deve essere usato:**
   - Non è adatto ad attuazioni automatiche in tempo reale né a scenari *life-critical* (rilevazione incidenti al minuto): la latenza minima è di 1 ora e l'output è pensato esclusivamente come **supporto decisionale human-in-the-loop**.

---

## 8. Conclusioni e Roadmap Round 2

Il caso di studio mostra come, in assenza di etichette ufficiali, la credibilità di un sistema di anomaly detection urbano dipenda dall'allineamento tra definizione operativa, trattamento rigoroso della qualità sensori, controlli negativi onesti (compresi i fallimenti) e validazione rispetto al caso.

Le priorità concrete per un eventuale **Round 2** sono ordinate per impatto/sforzo:

1. **P1 — Riprogettazione del canale Tier 2 (valutata su un nuovo periodo di Test):** mantenere l'attuale motore sul canale **Tier 1** (punto di forza verificato), ma su **Tier 2**: (a) disaccoppiare lo scoring Tier 2 dalla combinazione modulo collettivo + ancora stagionale (principale causa della perdita di recall locale e del picco `6,78×` a Ferragosto), (b) escludere o separare le ore `degraded` (oggi `52,1%` delle ore-alert Tier 2, concentrate su `#18`), e (c) validare qualsiasi nuova architettura su un **nuovo periodo di Test cronologicamente successivo** (es. `2025-10` → `2026-03`, mai utilizzato in questo ciclo).
2. **P2 — Calendario esogeno degli eventi pianificati:** integrare un feed di partite al Dall'Ara, fiere a BolognaFiere e ordinanze di cantiere, distinguendo nel cruscotto tra *"anomalia attesa da evento noto"* e *"anomalia imprevista"*.
3. **P3 — Estensione spaziale e corridoi di backup:** estendere la pipeline all'intera rete di spire attive sfruttando sensori adiacenti come *backup* spaziale durante guasti prolungati.
4. **P4 — Integrazione di dati di velocità (FCD / Bluetooth) e meteo live:** superare l'ambiguità del diagramma fondamentale del traffico e valutare la tenuta del modello con previsioni/osservazioni meteo in tempo reale.
5. **P5 — Governance MLOps e ri-addestramento trimestrale rolling:** monitorare la deriva del `WAPE` per spira e programmare ri-addestramenti trimestrali per assorbire l'evoluzione dei cantieri del tram.

---

## 9. Bibliografia e Fonti

### Fonti Dati e Licenze
1. **Comune di Bologna — Portale Open Data (Flussi veicolari tramite spire 2024–2025, CC-BY 4.0):** `https://dati.comune.bologna.it/dati/flusso-veicolare` e API OpenDataSoft v2.1 (`rilevazione-flusso-veicoli-tramite-spire-anno-2024`, `...-2025`).
2. **Comune di Bologna — Portale Open Data (Accuratezza spire 2024–2025, CC-BY 4.0):** `https://opendata.comune.bologna.it/explore/dataset/accuratezza-spire-anno-2024/` e `...-2025/`.
3. **Open-Meteo Historical Weather API (CC-BY 4.0):** Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. `https://open-meteo.com/en/docs/historical-weather-api`.

### Letteratura Metodologica e Librerie Software
4. **Chandola, V., Banerjee, A., & Kumar, V. (2009).** *Anomaly detection: A survey.* ACM Computing Surveys (CSUR), 41(3), 1–58.
5. **Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990).** *STL: A seasonal-trend decomposition procedure based on Loess.* Journal of Official Statistics, 6(1), 3–73.
6. **Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013).** *Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median.* Journal of Experimental Social Psychology, 49(4), 764–766.
7. **Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008).** *Isolation Forest.* In 2008 Eighth IEEE International Conference on Data Mining (pp. 413–422). IEEE.
8. **Breunig, M. M., Kriegel, H. P., Ng, R. T., & Sander, J. (2000).** *LOF: Identifying density-based local outliers.* Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data, 93–104.
9. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017).** *LightGBM: A highly efficient gradient boosting decision tree.* Advances in Neural Information Processing Systems (NeurIPS), 30.
10. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
11. **Python `holidays` library:** `https://github.com/vacanza/holidays` (calendario festività nazionali italiane `IT`).

### Fonti Esterne del Catalogo Eventi Reali Bologna (Luglio–Settembre 2025)
12. **Bologna FC 1909 — Calendario Serie A 2025/26 e amichevoli estive** (`bolognafc.it`, `sky.it`): Bologna–OFI Creta (16 ago), Bologna–Como (30 ago), Bologna–Genoa (20 set).
13. **Bologna Welcome / Bologna Estate 2025:** concerti Marco Mengoni allo Stadio Renato Dall'Ara (5–6 lug) e rassegna Sequoie Music Park al Parco delle Caserme Rosse (1–17 lug).
14. **BolognaFiere — Calendario manifestazioni settembre 2025** (`bolognafiere.it`): FARETE (3–4 set), BeTrend (13–15 set), Cersaie (22–26 set).
15. **Comune di Bologna, Polizia di Stato, ARPAE e cronaca locale (`comune.bologna.it`, `ilrestodelcarlino.it`, `sestopotere.com`):** nubifragio 8 lug, 45° anniversario Strage 2 Agosto, allerta arancione COC 20–21 ago, cantiere Tram Via San Donato 26 ago, sciopero generale *"Blocchiamo tutto"* 22 set 2025.
