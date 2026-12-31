# Bologna Traffic Anomaly Detection

Caso di studio riproducibile end-to-end di anomaly detection su dati aperti reali di traffico urbano basato sui flussi orari delle spire induttive del **Comune di Bologna** (Open Data 2024–2025), integrati con il dataset complementare di **accuratezza oraria dei sensori**, le serie **meteo storiche** di Open-Meteo (acquisite in `GMT` e convertite in `Europe/Rome` con transizioni DST reali) e il calendario delle festività italiane e locali (incluso **San Petronio**, 4 ottobre).

---

## Risultati Chiave (Test `2025-07-01` → `2025-09-30`, configurazione congelata su Validation)

> **Nota sui due protocolli esposti:** per trasparenza, sul **Pilastro 1 (anomalie sintetiche)** e sulla **quota notturna `00–05`** riportiamo sia la lettura a **budget pareggiato Top-K** (`2` e `10` alert/giorno sul Test) sia quella a **soglie congelate su Validation** (`tau_*`). Il **Pilastro 2 (17 eventi reali)** e la stabilità **`Jaccard ±10%`** (definizione omogenea per tutti i modelli) usano esclusivamente le soglie congelate su Validation.

| Modello | OCS *(no pen. Ferr.)* | WAPE Test | PR-AUC Syn *(06–22)* | F0.5 T1 Top-K *(congel.)* | F1 T2 Top-K *(congel.)* | Eventi Reali T1 / T2 *(dir.)* | Ferragosto T1 / T2× | Alert/g T1 | Notte T1 Top-K *(congel.)* | Gini Spire | Jaccard ±10% | Leak `fault/unm.` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: Seasonal MAD | 0,3753 *(0,4562)* | 15,44% | 0,1588 *(0,2804)* | 0,2570 *(0,2577)* | 0,2004 *(0,2562)* | 2/17 · 11/17 *(9/17)* | 19 / 8,61× | 0,72 | 44,0% *(60,6%)* | **0,418** | 0,750 | 0 |
| B2: IsolationForest | 0,1807 *(0,2542)* | — | 0,0106 *(0,0136)* | 0,0054 *(0,0121)* | 0,0268 *(0,0357)* | **5/17** · 10/17 *(6/17)* | **189 / 20,24×** | **5,05** | 8,2% *(8,8%)* | 0,411 | 0,580 | 0 |
| B2b: LOF (confronto) | 0,2769 *(0,2769)* | — | 0,0232 *(0,0296)* | 0,0749 *(0,0502)* | 0,0555 *(0,0610)* | 2/17 · 9/17 *(5/17)* | 2 / 1,11× | 0,87 | 15,2% *(16,3%)* | 0,558 | 0,692 | 0 |
| B3: LightGBM | **0,5082** *(0,5082)* | **7,40%** | 0,1937 *(0,3242)* | 0,3105 *(0,2642)* | 0,2218 *(0,3268)* | 4/17 · **12/17** *(10/17)* | 2 / 0,60× | 0,55 | 45,7% *(64,7%)* | 0,605 | 0,771 | 0 |
| B3b: HistGBM | 0,5036 *(0,5036)* | 7,52% | 0,1889 *(0,3337)* | 0,3051 *(0,2653)* | 0,2218 *(0,2950)* | 3/17 · **12/17** *(10/17)* | 2 / 0,57× | 0,49 | 48,4% *(77,8%)* | 0,626 | 0,786 | 0 |
| **Sistema Integrato** | 0,4617 *(**0,5205**)* | **7,40%** | **0,3148** *(**0,4200**)* | **0,4443** *(**0,3788**)* | **0,2648** *(**0,4115**)* | **5/17** · 8/17 *(8/17)* | **0** / **6,78×** | **0,59** | **25,0%** *(**37,0%**)* | 0,474 | **0,812** | **0** |

**In evidenza (con limiti dichiarati):**
- **Separazione guasti sensore e trasparenza su `degraded`:** nel Test il sistema emette **`0` alert Tier 1** su tutte le **`6.329` ore non valide Tier 1** (`4.121` `fault`/`unmeasured` + `2.208` `degraded`, inclusi 41 giorni di blackout continuo su `#91 Viale Togliatti`) e **`0` score/alert Tier 2** sulle `4.121` ore `fault`/`unmeasured` (`sensor_health_leaked = 0`). Per scelta di policy, il Tier 2 ammette però le ore `degraded` (`50–79%`) con flag esplicito `has_degraded_hours`: queste generano **`285` delle `547` ore-alert Tier 2** (`74/226` eventi), di cui **`273` sulla sola `#18 Via di Corticella`**. Sul fronte opposto, il sistema cattura anomalie a sensore integro come `#255 Via S. Mamolo` (`16 settembre 2025`: crollo a `35` veic/h alle `17:00` seguito da **`6` ore consecutive a `0` veicoli** `18:00–23:00` con accuratezza `100%`, probabile chiusura stradale inferita senza ordinanza esterna verificata).
- **Vantaggio netto su Tier 1 e stabilità:** il Sistema Integrato (`LightGBM + RobustSeasonalMAD` anti-eco + *effect-size damping* `delta_half = 100` + modulo collettivo causale Stouffer `W = 4h` + escalation multi-spira) migliora rispetto a LightGBM il `PR-AUC` del **+62,5%** (`+29,5%` sulle sole ore diurne `06–22`, dove cadono tutte le iniezioni), l'`F0.5 Tier 1` del **+43,1%** a Top-K e **+43,4%** a soglie congelate (`+22,1% / +26,9%` diurno), ottiene la miglior stabilità omogenea **`Jaccard ±10% = 0,812`** (vs `0,771`), riduce `Gini` (`0,474` vs `0,605`) e taglia la quota notturna `00–05` (`25,0%` Top-K / `37,0%` congelate vs `45,7%` / `64,7%`).
- **Eventi cittadini reali sul Test e confronto col caso:**
  - In **Tier 1** il Sistema Integrato individua **`5/17` eventi** (shift conservativo a giorni interi che conserva l'ora: `1,42` attesi, **`p = 0,022`**, pari a `LightGBM` `4/17`; shift orario: `1,33` attesi, `p = 0,005` — supera quindi il caso, ma `5` vs `4` non prova superiorità statistica su LightGBM) con **`0` alert a Ferragosto**: Marco Mengoni allo Stadio Dall'Ara (5–6 lug, 6 spire), cantiere Tram Via San Donato (26 ago), Serie A Bologna–Como (30 ago, 7 spire), sciopero generale *"Blocchiamo tutto"* + apertura Cersaie (22 set: `5` ore-alert su `3` spire in **Tier 1**; `30` ore-alert su `12` spire in **Tier 2**).
  - In **Tier 2** individua **`8/17` eventi** (`8/17` anche con filtro `expected_direction`; `5,39` attesi per caso, `p = 0,132`), sotto `LightGBM` (`12/17`, `10/17` direzionali, `p = 0,004`).
- **Perché l'OCS del Sistema Integrato (`0,4617`) è sotto LightGBM (`0,5082`) e HistGBM (`0,5036`):** prima di tutto `LightGBM` e `HistGBM` sono **sostanzialmente alla pari** (`Δ = 0,0046`, differenze `~0,01` non sono interpretabili), mentre il Sistema Integrato resta terzo per due cause esplicite documentate senza re-tuning: (1) a **Ferragosto** il Tier 2 del Sistema Integrato produce **`40` ore-alert (`38` `valid` + `2` `degraded`, `6,78×` la media)**, attivando la penalità `0,5×` in OCS (senza penalità: `0,5205`); (2) la minore recall Tier 2 (`8/17` vs `12/17`, `10/17` vs `16/17` a budget pareggiato) è guidata soprattutto dal **modulo collettivo** e dalla **fusione anti-eco/ancora stagionale** (spegnere il solo damping non recupera eventi a budget pareggiato), oltre al calo di volume medio rispetto a Validation (`Lug -9,3%`, `Ago -35,6%`, `Lug–Ago -21,8%`, `Set -1,7%`, `Test -15,0%`). La discussione completa è nel report tecnico.

---

## Struttura del repository

```text
bologna-traffic-anomaly-detection/
├── .github/workflows/ci.yml                # CI automatica: ruff check/format + pytest -W error (43 test)
├── .gitattributes                          # Gestione binaria per PDF, DOCX, PNG e Parquet
├── .pre-commit-config.yaml                 # Hook locali di linting, formatting e test
├── LICENSE                                 # Licenza MIT (codice)
├── data/
│   ├── raw_checksums.json                  # SHA-256 di riferimento dei dataset grezzi verificati
│   ├── raw/                                # Cache Parquet locale + manifest SHA-256 (esclusa da Git)
│   └── processed/                          # Pannello 20 spire 306.720×60 (escluso da Git)
├── docs/
│   ├── problem_framing.md                  # Fase 1: contratto operativo vincolante
│   ├── production_readiness.md             # Checklist gap tecnici e gate per la messa in produzione live
│   ├── real_events_catalog_test_2025.csv   # Catalogo esterno (17 eventi lug–set 2025)
│   ├── technical_report.md                 # Fase 4: report tecnico completo (sorgente Markdown)
│   ├── technical_report.pdf                # Fase 4: report tecnico impaginato in PDF (ReportLab)
│   └── technical_report.docx               # Fase 4: report tecnico impaginato in Word (python-docx)
├── scripts/
│   ├── export_report.py                    # Generatore riproducibile PDF + DOCX con verifica integrità
│   └── run_diagnostics.py                  # Diagnostiche complementari riproducibili (day-shift, ablazione, DST)
├── src/
│   ├── config.py                           # Seed fisso (42), split cronologici, policy qualità e soglie
│   ├── data_loading.py                     # Download riproducibile (Open-Meteo GMT->DST), cache atomica e verifica SHA-256
│   ├── preprocessing.py                    # Melt wide->long, selezione 20 spire (solo Train), lag causali
│   ├── models.py                           # 3 baseline (+ LOF e HistGBM) + iniezione sintetica 4 categorie
│   ├── ensemble.py                         # Sistema integrato Tier 1 + Tier 2 + modulo collettivo + sensor_health
│   └── evaluation.py                       # Protocollo 3 pilastri, Jaccard omogeneo, baseline casuale e OCS
├── notebooks/
│   ├── 01_eda.ipynb                        # Fase 2a: EDA orientata al problema (solo Training)
│   ├── 02_baselines.ipynb                  # Fase 2b: confronto 5 configurazioni baseline su Validation
│   ├── 03_sistema_finale.ipynb             # Fase 3a: composizione, ablation e congelamento su Validation
│   └── 04_valutazione.ipynb                # Fase 3b: valutazione 3 pilastri + OCS sul Test
├── results/
│   ├── eda/                                # 5 figure EDA + tabella 20 spire selezionate
│   ├── baselines/                          # 5 figure Validation + tabelle confronto baseline
│   ├── system_final/                       # 2 figure ablation/meccanica + frozen_config.json + digest Val
│   └── evaluation/                         # 4 figure Test + CSV alert Tier 1, digest Tier 2, sensor_health, OCS
├── tests/                                  # 43 test unitari offline, DST, cache SHA-256 e anti-leakage
├── pyproject.toml
└── requirements.txt                        # Versioni esatte pinnate per Python 3.12
```

---

## Riproduzione End-to-End da Zero

Requisito: **Python 3.12** (verificato su Python `3.12.10`; le versioni pinnate di `numpy`, `scipy` e `scikit-learn` richiedono `Python >= 3.12`). Tutti i seed sono fissati (`RANDOM_SEED = 42`).

### 1. Creazione ambiente e installazione dipendenze esatte

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Esecuzione completa della pipeline

```bash
# Fase 0: download una-tantum dei dati grezzi in data/raw/ (cache atomica Parquet + verifica SHA-256)
python -m src.data_loading
# Nota: se le API a monte (Open Data / Open-Meteo) pubblicassero revisioni rispetto allo snapshot
# del report (data/raw_checksums.json), aggiungi --allow-upstream-drift per accettarle consapevolmente.

# Fase 2a: preprocessing, selezione stratificata 20 spire (solo Train) e feature causali
python -m src.preprocessing

# Fase 2b: training 5 baseline su Train e benchmark trasparente su Validation (Test intatto)
python -m src.models

# Fase 3: ablation/calibrazione sistema integrato su Validation + valutazione 3 pilastri sul Test
python -m src.evaluation

# Diagnostiche complementari del report (day-shift, ablazione controfattuale, sensibilità DST)
python -m scripts.run_diagnostics
```

### 3. Verifica qualità codice, test automatici offline ed export del report

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest -v -W error

# Rigenerazione riproducibile di PDF e DOCX da docs/technical_report.md
python scripts/export_report.py
```

### 4. Consultazione dei notebook e del report finale

- **Report tecnico completo (caso di studio):** [`docs/technical_report.pdf`](docs/technical_report.pdf) | [`docs/technical_report.docx`](docs/technical_report.docx) | [`docs/technical_report.md`](docs/technical_report.md)
- **Roadmap di messa in produzione live:** [`docs/production_readiness.md`](docs/production_readiness.md)
- **Notebook eseguiti con tutti i grafici:** [`01_eda.ipynb`](notebooks/01_eda.ipynb) → [`02_baselines.ipynb`](notebooks/02_baselines.ipynb) → [`03_sistema_finale.ipynb`](notebooks/03_sistema_finale.ipynb) → [`04_valutazione.ipynb`](notebooks/04_valutazione.ipynb)

---

## Licenza e Fonti Dati Pubbliche

- **Codice del repository:** distribuito con licenza **MIT** (vedi [`LICENSE`](LICENSE)).
- **Comune di Bologna Open Data — Flussi veicolari spire (2024–2025):** `https://dati.comune.bologna.it/dati/flusso-veicolare` — Licenza **CC-BY 4.0** (Attribuzione: *Comune di Bologna*).
- **Comune di Bologna Open Data — Accuratezza spire (2024–2025):** `https://opendata.comune.bologna.it/explore/dataset/accuratezza-spire-anno-2024/` — Licenza **CC-BY 4.0** (Attribuzione: *Comune di Bologna*).
- **Open-Meteo Historical Weather API:** `https://open-meteo.com/en/docs/historical-weather-api` (dati ERA5/ECMWF via Open-Meteo, acquisiti in `timezone=GMT` e convertiti in `Europe/Rome` con DST reale) — Licenza **CC-BY 4.0** (Attribuzione: *Open-Meteo.com*).
