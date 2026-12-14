# slurm-llm-advisor

Kod badań z pracy magisterskiej *Dobór wariantu dużego modelu językowego i zasobów dla zadań wsadowych
na współdzielonym klastrze GPU zarządzanym przez SLURM* (Politechnika Warszawska, WEiTI).
Repozytorium zawiera trzy badania i doradcę, który łączy ich wyniki:

- **H1**: jakie zasoby (GPU, rdzenie CPU, ustawienia vLLM) zamówić dla zadania wsadowego;
- **H2**: ile jakości kosztuje mniejszy lub skwantyzowany wariant modelu (tłumaczenie PL→EN, anonimizacja polskich
  listów klinicznych);
- **H3**: kiedy wziąć wolniejszy, wolny GPU zamiast czekać w kolejce na szybszy;
- **doradca**: dla zadania i stanu kolejki proponuje wariant modelu, partycję i skrypt zadania.

## Dane

Repozytorium nie zawiera danych. Pomiary i eksport `sacct` pochodzą z klastra uczelni i są chronione, dlatego
nie mogą być udostępnione. Aby użyć kodu, trzeba zebrać własne pomiary na własnym klastrze według kroków poniżej.
Surowe wyniki zadań trafiają do `results/`.

## Struktura

| Katalog | Zawartość |
|---|---|
| `benchmarks/h1_hardware/` | H1: próby konfiguracji, kampania, analiza, tabela żądań |
| `benchmarks/h2_quality/v2/` | H2: budowa wejść, ocena tłumaczenia i anonimizacji, analiza |
| `router/` | H3 (eksport kolejki, replay, predyktor czasu oczekiwania) i doradca |
| `slurm/` | skrypty zadań SLURM i wspólne skrypty `slurm/lib/` |
| `scripts/` | pobieranie zbiorów danych, eksport `sacct`, instalacja MetricX |

Wszystkie polecenia uruchamia się z katalogu głównego repozytorium. Każdy skrypt ma `--help`.
Modele, partycje i węzły opisuje `benchmarks/h1_hardware/smoke_config.json`; przed użyciem na innym klastrze trzeba
go dostosować.

## Wymagania

- Python 3.10 lub nowszy, pakiety z `requirements.txt`.
- vLLM 0.32.0 w osobnym środowisku `.venv-vllm032` (do replikacji R2: vLLM 0.27.1 w `.venv`).
  Ścieżkę można zmienić zmienną `H1_VENV`.
- MetricX-24 w osobnym środowisku: `bash scripts/setup_metricx_venv.sh` (na węźle logowania).
- SLURM z modułem `cuda/13.2` (ładowany przez `slurm/lib/cuda_env.sh`).

## H1

```bash
python3 benchmarks/h1_hardware/smoke.py try <model> <target> <setup> --dry-run
python3 benchmarks/h1_hardware/smoke.py try <model> <target> <setup>
python3 benchmarks/h1_hardware/campaign_v2.py plan
python3 benchmarks/h1_hardware/campaign_v2.py build
python3 benchmarks/h1_hardware/campaign_v2.py submit --test-only
python3 benchmarks/h1_hardware/campaign_v2.py submit --yes
python3 benchmarks/h1_hardware/analyze_v2.py --cells results/h1_v2_campaign --replication results/h1_replication --out <claims.csv>
python3 benchmarks/h1_hardware/request_table_v2.py results/h1_v2_campaign --out <request_table_v2.csv>
```

`smoke.py try` uruchamia jedno zadanie na jednym GPU i sprawdza konfiguracje z `try_setups.json`.
Kampanię opisuje `campaign_v2_cells.json`, a reguły analizy `analysis_v2_spec.json`.
Komórki, które się nie udały, zgłasza się ponownie przez `campaign_v2.py retry`; gdy odpowiedź nie mieści się
w kontekście, `cap_workload.py` przycina `max_tokens` i `retry --workload` używa przyciętego pliku.
Replikację R2 uruchamia `replication.py plan|sync|peak|submit`.

Profile GPU dla H3 pochodzą z pierwszej kampanii (`campaign.py manifest|chunks|submit`, syntetyczne zapytania
512/256 tokenów):

```bash
python3 benchmarks/h1_hardware/request_table.py results/h1_campaign --out <h1_request_table.csv>
```

## H2

```bash
bash scripts/fetch_h2_datasets.sh
python3 benchmarks/h2_quality/v2/workloads.py build --task translation --source <newsdev2020-plen-src.pl.sgm> \
    --origlang pl --template benchmarks/h2_quality/v2/prompts/translation_v1.json --model-key <model> --out <workload.jsonl>
sbatch slurm/h2_v2_score.sbatch <outputs.jsonl> <per_doc.jsonl>
python3 benchmarks/h2_quality/v2/anon_score.py score ...
python3 benchmarks/h2_quality/v2/analyze.py --manifest <manifest.json> --out <report.json> --table-out <quality.csv>
```

Wyjścia modeli powstają w komórkach kampanii H1 (`--workload` w `smoke.py try` lub komórki `campaign_v2.py`).
Tłumaczenie ocenia `mt_score.py` (chrF, COMET-22, MetricX-24), anonimizację `anon_score.py`.
`manifest.json` wskazuje dla każdego zadania i wariantu plik z wynikami na dokument.

## H3

```bash
bash scripts/sacct_export_gpu.sh 2026-01-01
python3 router/sacct_trace.py describe --trace <export.psv> --out <dir>
python3 router/wait_predictor.py evaluate --trace <export.psv> --out <dir>
python3 router/replay.py --trace <export.psv> --request-table <h1_request_table.csv> --out <dir> --with-predictor p50 \
    --q1 --q1-quality-t1t2 <quality.csv> --q1-h2-analysis <report.json> --q1-h86-table <request_table_v2.csv>
```

`sacct_export_gpu.sh` eksportuje zadania wszystkich użytkowników bez pól identyfikujących (bez użytkownika, konta,
nazwy zadania i węzła). `replay.py` porównuje reguły wyboru partycji na tygodniach testowych.
Analizy wrażliwości: `--p4-tie-to`, `--delta-min 10|120`, `--with-predictor p90`, `--cancelled-as-lower-bounds`,
`--every-task`, `--protocol v1`.

## Doradca

```bash
python3 router/queue_now.py --trace <export.psv> --request-table <h1_request_table.csv>
python3 router/advisor.py --task T1 --n 500 --free rtx_2080_ti=1 --request-table <request_table_v2.csv> \
    --quality-table <quality.csv> --h2-analysis <report.json>
python3 router/advisor.py --task T2 --workload <workload.jsonl> --live-snapshot --job-script <job.sbatch> --check
```

`queue_now.py` zapisuje `router/h3_config.json` (profile GPU i czasy oczekiwania w kolejce).
`advisor.py` przyjmuje T1 (tłumaczenie) lub T2 (anonimizacja), może zapisać skrypt zadania i sprawdzić go
przez `sbatch --test-only`. Wygenerowany skrypt najpierw uruchamia się na jednym GPU.
