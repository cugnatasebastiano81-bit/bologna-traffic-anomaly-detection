# Production Readiness & Gap per la Messa in Produzione Live

**Ambito:** roadmap tecnica di ingegnerizzazione per passare dall'attuale **pipeline batch riproducibile offline** (caso di studio su dati storici 2024–2025) a un **servizio operativo live** di monitoraggio anomalie del traffico urbano.

---

## 1. Stato attuale vs target di produzione live

Il repository attuale è ingegnerizzato come **pipeline batch end-to-end riproducibile** (moduli `src/`, 43 test offline con `pytest -W error`, `ruff check/format`, CI GitHub Actions pronta, cache atomica con SHA-256, export riproducibile PDF/DOCX e diagnostiche). **Non** è ancora un servizio operativo real-time.

| Area | Stato attuale nel repository | Target per produzione live | Priorità |
|---|---|---|---|
| **Ingestione dati** | Download batch d'archivio (OpenDataSoft annuale + Open-Meteo ERA5 a posteriori) | Ingestione incrementale oraria + meteo osservato/previsionale live (es. ARPAE / Open-Meteo Forecast) con gestione ritardi API | **P0** |
| **Modelli e artefatti** | Ri-addestramento ad ogni esecuzione di `src/models.py` / `src/evaluation.py` | Separazione training vs inference; serializzazione modelli + model registry versionato (`model + scaler + tau_* + schema`) | **P0** |
| **Canale Tier 2** | Inferiore a LightGBM su eventi reali (`8/17`), Ferragosto `6,78×`, `52%` ore su `degraded` | Riprogettazione scoring Tier 2, policy dedicata per `degraded` e validazione su **nuovo periodo di Test** | **P0** |
| **Orchestrazione & Runtime** | Esecuzione manuale CLI su file Parquet locali | `Dockerfile` Python 3.12 + scheduler (Airflow/Prefect/cron) + storage persistente (TimescaleDB/PostgreSQL + Object Storage) | **P1** |
| **Osservabilità & MLOps** | `print()` su stdout, nessun monitoraggio deriva nel tempo | Logging JSON strutturato, metriche latenza/salute pipeline, drift `WAPE` per spira e ri-addestramento trimestrale | **P1** |
| **CI/CD & Packaging** | `.github/workflows/ci.yml` non ancora eseguito su GitHub | CI attiva su push/PR, test installazione pulita Linux/Windows, smoke test end-to-end e audit vulnerabilità (`pip-audit`) | **P1** |
| **Integrazione operativa** | Output statici CSV/JSON | Cruscotto GIS human-in-the-loop, webhook/notifiche Tier 1, calendario eventi pianificati e feedback operatori (TP/FP) | **P2** |

---

## 2. Dettaglio dei gap tecnici da colmare

### P0 — Bloccanti prima di qualsiasi esercizio live

1. **Ingestione incrementale e meteo in tempo reale (`src/data_loading.py`, `src/preprocessing.py`)**
   - *Oggi:* `src/data_loading.py` scarica l'intera finestra storica annuale in Parquet locali e utilizza Open-Meteo Archive (rianalisi ERA5 disponibile a posteriori).
   - *Cosa manca:*
     - Connettore incrementale orario con finestra di *lookback* (almeno 35 giorni di storico per ricalcolare `flow_same_hour_4w_median` e i lag `168h` senza buchi).
     - Gestione esplicita di **dati in ritardo o mancanti** (latenza di pubblicazione delle spire, fallback controllato se una spira non pubblica entro l'ora).
     - Sostituzione del meteo d'archivio con **osservazioni locali (es. stazioni ARPAE) o previsioni orarie**, rivalutando l'impatto reale sul `WAPE` (`7,40%` oggi misurato su meteo d'archivio).

2. **Separazione Training / Inference e Model Registry (`src/models.py`, `src/ensemble.py`, `src/evaluation.py`)**
   - *Oggi:* `src/evaluation.py` ri-addestra tutte le baseline da zero in memoria prima di calcolare gli score; non esiste persistenza dei modelli addestrati su disco.
   - *Cosa manca:*
     - Comando di **training schedulato** che salva un bundle versionato e immutabile (`LightGBM` booster, tabelle `RobustSeasonalMAD`, `frozen_config.json`, lista delle spire attive, metadati di training e hash dataset).
     - Comando/servizio di **inference oraria** leggero (`< 5s` per batch orario) che carica il bundle attivo, aggiorna le feature causali e produce alert Tier 1, eventi Tier 2 e ticket `sensor_health`.
     - Meccanismo di **rollback immediato** alla versione di modello precedente in caso di regressione operativa.

3. **Riprogettazione del canale Tier 2 e validazione su nuovo Test (`src/ensemble.py`)**
   - *Oggi:* il Sistema Integrato è solido in Tier 1 (`F0.5 +43%`, `0` alert a Ferragosto, `0,59` alert/giorno), ma in Tier 2 soffre di bassa recall sugli eventi reali (`8/17`), fallisce il controllo negativo di Ferragosto (`6,78×`) ed emette il `52,1%` delle ore-alert su sensori `degraded` (`273` ore dalla sola `#18 Via di Corticella`).
   - *Cosa manca:*
     - Disaccoppiare lo scoring Tier 2 dalla combinazione modulo collettivo + ancora stagionale.
     - Definire una policy operativa sulle ore `degraded` (`50–79%`): escluderle dagli alert traffico o separarle in una coda a bassa confidenza.
     - Validare la nuova versione su un **nuovo periodo cronologico di Test mai utilizzato** (es. `2025-10` → `2026-03`) prima del passaggio in produzione.

---

### P1 — Infrastruttura, affidabilità e governance MLOps

4. **Containerizzazione, storage persistente e orchestrazione**
   - *Oggi:* esecuzione locale in `.venv` su file Parquet in `data/`.
   - *Cosa manca:*
     - `Dockerfile` riproducibile (Python `3.12-slim`, dipendenze pinnate, utente non-root) e configurazione tramite variabili d'ambiente (nessun path hardcoded).
     - Storage strutturato per serie temporali e log alert (es. **PostgreSQL / TimescaleDB** per alert, digest e ticket `sensor_health`, più Object Storage S3/MinIO per snapshot Parquet e artefatti modello).
     - Orchestrazione idempotente (es. **Airflow**, **Prefect** o job containerizzati con lock/retry/backfill) con tre cadenze distinte: **oraria** (scoring Tier 1 + health check), **giornaliera** (digest Tier 2 + ticket manutenzione), **trimestrale** (ri-addestramento rolling).

5. **Logging strutturato, alerting tecnico e monitoring della deriva**
   - *Oggi:* diagnostiche stampate con `print()`, nessun controllo automatico di deriva nel tempo.
   - *Cosa manca:*
     - Sostituzione di `print()` con `logging` strutturato (JSON) comprensivo di `run_id`, durata, righe processate, spire mancanti e contatori alert.
     - **Data & sensor monitoring:** allarme infrastrutturale se la quota di spire `fault`/`unmeasured`/`degraded` supera una soglia critica o se l'API comunale non risponde.
     - **Model drift monitoring:** tracciamento settimanale di `WAPE` e bias residuo per singola spira (fondamentale con l'avanzamento dei cantieri del **Tram** e modifiche ZTL) con soglia di trigger per il ri-addestramento.

6. **CI/CD reale, test di integrazione e sicurezza dipendenze**
   - *Oggi:* `.github/workflows/ci.yml` è configurato ma non ancora eseguito su un repository remoto GitHub; i 43 test coprono unità e anti-leakage offline.
   - *Cosa manca:*
     - Prima esecuzione verde della CI su GitHub (`push` / `pull_request`), verificando installazione da zero da `requirements.txt` su Linux (e opzionalmente Windows).
     - Test di integrazione *smoke* della pipeline completa (ingest → preprocessing → train → save → load → score) su un mini-dataset fixture.
     - Scansione periodica delle vulnerabilità delle dipendenze (`pip-audit` / Dependabot) e policy chiara per l'eventuale aggiornamento controllato di `data/raw_checksums.json`.

---

### P2 — Valore operativo ed evoluzione di prodotto

7. **Integrazione human-in-the-loop in sala operativa**
   - Connettori di notifica per gli alert **Tier 1** (webhook / email / dashboard GIS con mappa spire, flusso osservato vs atteso, direzione e spire concordi).
   - **Calendario esogeno degli eventi pianificati** (partite allo Stadio Dall'Ara, fiere a BolognaFiere, ordinanze comunali di cantiere) per distinguere automaticamente *"anomalia attesa da evento noto"* da *"anomalia imprevista"*.
   - **Feedback loop operatori:** registrazione di etichette *vero positivo / falso positivo / guasto sensore* sugli alert Tier 1 e Tier 2 per costruire nel tempo un dataset supervisionato reale.

8. **Copertura rete completa e segnali complementari**
   - Estensione dalle 20 spire stratificate all'intera rete attiva, usando spire adiacenti sullo stesso corridoio come **backup spaziale** quando un sensore entra in stato `fault`/`degraded`.
   - Integrazione di dati di **velocità / tempi di percorrenza** (FCD / sensori Bluetooth) per superare l'ambiguità del diagramma fondamentale del traffico ($q = k \cdot v$) sulle code lente.

---

## 3. Checklist minima di Go-Live (Gate di rilascio)

Prima di esporre gli alert agli operatori reali, verificare tutti i seguenti gate:

- [ ] **Shadow mode live (4–8 settimane):** pipeline in esecuzione reale in parallelo senza notifica diretta agli operatori, confrontando alert emessi con il registro eventi della centrale mobilità.
- [ ] **Budget Tier 1 rispettato sul live:** media `<= 1–2` alert/giorno sull'intera rete monitorata, `0` alert Tier 1 su ore `fault`/`unmeasured`/`degraded`.
- [ ] **SLA su `sensor_health`:** ticket di manutenzione instradati e verificati dal team impianti prima dell'attivazione degli alert traffico.
- [ ] **Inference disaccoppiata dal training:** caricamento da artefatto versionato con tempo di esecuzione orario prevedibile e rollback testato.
- [ ] **Nuovo Test per Tier 2:** riprogettazione Tier 2 validata su finestra futura mai vista, con controllo negativo festivi/Ferragosto `<= 3×`.
- [ ] **CI verde + installazione pulita verificata:** build Docker e suite test/lint verdi su ambiente vergine.
- [ ] **Runbook operativo pronto:** procedure documentate per API down, dati in ritardo, reset flatline dopo chiusura stradale >24h e ri-addestramento straordinario post-cantieri.
- [ ] **Confine d'uso contrattualizzato:** confermato uso esclusivamente *human-in-the-loop* (nessuna attuazione automatica su semafori/varchi, nessuna funzione *life-critical* sub-oraria).
