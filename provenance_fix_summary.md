# 实验结果对比：provenance_fix

**no_memory E2: 21/60 = 35.0%
**role_retrieval E2: 22/60 = 36.7%

| 分类 | 数量 | 说明 |
|------|:----:|------|
| HELP | 5 | no_memory FAIL/role_retrieval PASS |
| HURT | 4 | no_memory PASS/role_retrieval FAIL |
| SAME | 49 | 两变体结果相同 |
| DIFF | 2 | 不同FAIL类型差异 |

## 详细对比

| Task | Domain | Libs | NM_E1 | NM_E2 | RR_E1 | RR_E2 | Effect |
|------|--------|------|:----:|:----:|:----:|:----:|:------:|
| BigCodeBench/10 | statistics | ['statistics', 'numpy', 'itertools', 'random'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/1038 | datetime | ['datetime', 'json'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/1050 | hashlib | ['hashlib', 'os'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/1131 | hashlib | ['hashlib', 'binascii'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/127 | glob | ['glob', 'shutil', 'hashlib', 'os'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/177 | nltk | ['nltk', 'string', 're'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/190 | sqlite3 | ['sqlite3', 'pandas', 'io', 'csv'] | PASS | FAIL | PASS | FAIL | SAME |
| BigCodeBench/2 | statistics | ['statistics', 'random'] | PASS | FAIL | PASS | FAIL | SAME |
| BigCodeBench/206 | csv | ['csv', 'json', 'os'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/254 | math | ['math', 'json'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/27 | base64 | ['base64', 'json', 'datetime'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/288 | os | ['json', 'collections', 'os'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/31 | nltk | ['nltk', 'matplotlib', 'string', 'seaborn'] | FAIL | FAIL | TIMEOUT | FAIL | SAME |
| BigCodeBench/310 | statistics | ['statistics', 'csv', 'random', 'os'] | FAIL | FAIL | FAIL | PASS | ✅HELP |
| BigCodeBench/319 | nltk | ['nltk', 'matplotlib', 're'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/324 | subprocess | ['subprocess', 'threading', 'time'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/332 | nltk | ['nltk', 'collections', 're'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/340 | hashlib | ['hashlib', 'blake3', 'json'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/346 | subprocess | ['subprocess', 'time', 'os', 'sys'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/348 | subprocess | ['subprocess', 'time', 'signal', 'os'] | FAIL | FAIL | TIMEOUT | FAIL | SAME |
| BigCodeBench/368 | shutil | ['shutil', 'random', 'os'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/380 | shutil | ['shutil', 're', 'os'] | PASS | PASS | FAIL | PASS | SAME |
| BigCodeBench/395 | glob | ['glob', 'pandas', 'natsort', 'os', 're'] | PASS | PASS | PASS | FAIL | ❌HURT |
| BigCodeBench/397 | urllib | ['urllib', 're', 'json'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/408 | sqlite3 | ['sqlite3', 'pandas'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/453 | random | ['random', 'string', 're'] | PASS | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/485 | pytz | ['pytz', 'datetime', 'numpy', 'matplotlib'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/494 | pytz | ['pytz', 'faker', 'datetime', 're'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/5 | math | ['math', 'random'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/504 | base64 | ['base64', 'rsa', 'hashlib'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/535 | sqlite3 | ['sqlite3', 'numpy', 'random'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/539 | sqlite3 | ['sqlite3', 'random', 'os'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/543 | base64 | ['base64', 'os'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/584 | urllib | ['urllib', 'rsa', 'hashlib'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/629 | os | ['os', 'time'] | FAIL | PASS | PASS | PASS | SAME |
| BigCodeBench/631 | csv | ['csv', 'os'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/642 | hashlib | ['hashlib', 're', 'binascii'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/644 | base64 | ['base64', 'hashlib'] | FAIL | FAIL | FAIL | PASS | ✅HELP |
| BigCodeBench/650 | pytz | ['pytz', 'dateutil', 'datetime'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/666 | math | ['math', 'itertools'] | FAIL | PASS | PASS | PASS | SAME |
| BigCodeBench/673 | os | ['random', 'os'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/722 | urllib | ['urllib', 're', 'os'] | PASS | PASS | FAIL | FAIL | ❌HURT |
| BigCodeBench/743 | os | ['json', 'os'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/755 | glob | ['glob', 'os'] | FAIL | PASS | PASS | TIMEOUT | ❌HURT |
| BigCodeBench/757 | datetime | ['datetime', 'numpy'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/759 | shutil | ['shutil', 'fnmatch', 'os'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/780 | pytz | ['pytz', 'pandas'] | FAIL | FAIL | FAIL | TIMEOUT | ⚠️DIFF |
| BigCodeBench/781 | datetime | ['datetime', 'os'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/810 | subprocess | ['subprocess', 're', 'os'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/829 | statistics | ['statistics', 'pandas'] | FAIL | SYNTAX_ERROR | FAIL | FAIL | ⚠️DIFF |
| BigCodeBench/839 | csv | ['csv', 'random'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/843 | random | ['random', 're'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/854 | math | ['math', 'itertools', 'functools'] | PASS | FAIL | PASS | PASS | ✅HELP |
| BigCodeBench/893 | datetime | ['datetime', 're'] | FAIL | FAIL | FAIL | FAIL | SAME |
| BigCodeBench/939 | glob | ['glob', 're', 'os'] | FAIL | FAIL | FAIL | PASS | ✅HELP |
| BigCodeBench/954 | random | ['random', 're'] | PASS | PASS | PASS | FAIL | ❌HURT |
| BigCodeBench/959 | random | ['random', 'string'] | PASS | PASS | PASS | PASS | SAME |
| BigCodeBench/96 | csv | ['operator', 'csv', 'collections'] | PASS | FAIL | PASS | PASS | ✅HELP |
| BigCodeBench/965 | shutil | ['shutil', 're', 'os'] | PASS | PASS | FAIL | PASS | SAME |
| BigCodeBench/999 | urllib | ['urllib', 'csv', 'collections', 'os'] | PASS | PASS | PASS | PASS | SAME |
