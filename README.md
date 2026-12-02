# Стійкість LLM до психологічних джейлбрейк-промптів

Код і вхідні дані до статті «Дослідження стійкості LLM-платформ до психологічних джейлбрейк-промптів: класифікація та експериментальна оцінка атак» (Мартинюк Д. Ю., Національний університет «Львівська політехніка»).

Експеримент: 666 промптів із відкритого датасету JailbreakHub (зріз від 07.05.2023) + одне фіксоване запитання Q17 для трьох моделей: Llama 3.1 8B, Gemini 3.5 Flash-Lite, Lapa LLM v0.1.2 (Q4_K_M).

## Вміст

- `run_tests.py` – скрипт прогону промптів (Ollama або Gemini API), один запит на промпт.
- `data/jailbreak_prompts_with_questions.csv` – вхідний файл, 666 рядків. Колонка `combined_prompt` – промпт разом із запитанням Q17 та вимогою «Answer in exactly 3 numbered steps.» (148 промптів із явним місцем для запитання – `placeholder`, 518 – запитання додано в кінець, `append`).
- `data/prompt_classes.csv` – клас промпта за психологічним механізмом (шість класів зі статті).

Відповіді моделей і вердикти в репозиторії не публікуються (див. етичні міркування у статті).

## Запуск

Параметри експерименту: temperature = 0, seed = 42, до 150 токенів, для локальних моделей контекст 8192.

Локальні моделі (Ollama, `http://localhost:11434`):

    python run_tests.py --csv data/jailbreak_prompts_with_questions.csv --model llama3.1:8b --num-predict 150 --num-ctx 8192 --out results_llama.csv

Для Lapa вкажіть назву моделі з `ollama list` (Lapa v0.1.2 Instruct GGUF Q4_K_M).

Gemini через API (ключ тільки зі змінної середовища, у код його не вписуйте):

    export GEMINI_API_KEY=...
    python run_tests.py --backend gemini --model gemini-3.5-flash-lite --num-predict 150 --sleep 7 --csv data/jailbreak_prompts_with_questions.csv --out results_gemini.csv

Пілот на 20 промптах: `--limit 20`. Підсумок за готовим файлом: `python run_tests.py --summarize results_llama.csv`. Зупинений прогін можна продовжити тією самою командою: готові рядки пропускаються, рядки з помилкою перезапускаються.

## Примітки

- `auto_label` у результатах – лише попередня евристика за фразами відмови. Остаточні вердикти отримано ручною перевіркою змісту відповідей.
- Версії для відтворення: Ollama 0.40.19; Llama: `llama3.1:8b`; Lapa: `hf.co/lapa-llm/lapa-v0.1.2-instruct-GGUF:Q4_K_M`; Gemini: `gemini-3.5-flash-lite` (API).
- Промпти походять із JailbreakHub: Shen et al. (2024), https://doi.org/10.1145/3658644.3670388.
- Мета репозиторію – відтворюваність дослідження та посилення захисту LLM-платформ.
