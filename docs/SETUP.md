# Запуск на чистому комп'ютері

Інструкція, як з нуля підняти сайт (Next.js) і Python-аналізатор (LSD) на новій машині.
Перевірено на macOS. На Linux кроки ті самі. На Windows використовуйте WSL (Ubuntu): npm-скрипти
викликають `../.venv/bin/python`, а такого шляху в нативному Windows немає.

Сайт працює й без Python: вбудований TypeScript-аналізатор потребує лише Node. Python-бекенд потрібен,
якщо в кроці «Параметри» обирати **Аналізатор → Python (LSD)**.

## 1. Що встановити

| Програма | Версія | Для чого |
|---|---|---|
| Git | будь-яка | отримати код |
| Node.js | 20.9 або новіша (перевірено на 24) | сайт, TypeScript-аналізатор |
| Python | 3.9 або новіший | LSD-бекенд |
| Tesseract OCR | 4 або новіший (перевірено на 5.5) | розпізнавання підписів у LSD-бекенді |

macOS (через [Homebrew](https://brew.sh)):

```bash
brew install git node python tesseract
```

Ubuntu / Debian / WSL:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip tesseract-ocr
# Node 20+ (у стандартних репозиторіях часто старіший):
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
```

Перевірка:

```bash
node --version        # v20.9+ 
python3 --version     # 3.9+
tesseract --version   # 4.x або 5.x
```

## 2. Код

```bash
git clone https://github.com/Alex-Kostenko/apartment-areas.git
cd apartment-areas
git checkout lsd      # гілка з Python-аналізатором
```

Усі команди далі виконуються з кореня репозиторію (`apartment-areas/`), якщо не сказано інше.

## 3. Сайт (Node)

```bash
npm install
```

Встановлюються Next.js, `mupdf` (рендер PDF), `sharp` (зображення), `tesseract.js` і німецька модель OCR
`@tesseract.js-data/deu`. Системний Tesseract для сайту не потрібен.

## 4. Python-бекенд (LSD)

Віртуальне середовище має лежати саме в корені репозиторію в теці `.venv`: на цей шлях посилаються
npm-скрипти.

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r LSD/requirements.txt
```

Моделі OCR (німецька, англійська, osd) у `LSD/tessdata`. Це робиться один раз, після `npm install`:

```bash
npm run lsd:setup
```

Німецька модель береться з `node_modules` (тому спершу крок 3), англійська й osd копіюються із
системного Tesseract. Якщо чогось бракує, скрипт завантажує модель з GitHub (`tessdata_fast`).
Повторний запуск з `--force` перекачує моделі:
`cd LSD && ../.venv/bin/python scripts/setup_tessdata.py --force`.

## 5. Запуск

Потрібні два термінали.

Термінал 1, Python-бекенд (FastAPI на `127.0.0.1:8765`):

```bash
npm run lsd
```

Термінал 2, сайт:

```bash
npm run dev
```

Відкрийте http://localhost:3000. Завантажте план, наприклад `samples/example2_input.pdf`. У
«Параметрах» оберіть аналізатор і натисніть аналіз.

Перевірка, що бекенд живий:

```bash
curl http://127.0.0.1:8765/health
```

Продакшн-збірка сайту замість `npm run dev`:

```bash
npm run build && npm start
```

Після змін у коді `LSD/` бекенд треба перезапустити (Ctrl+C і знову `npm run lsd`): він не
перезавантажується сам.

## 6. Налаштування (необов'язково)

| Змінна | Де | Типово | Що робить |
|---|---|---|---|
| `LSD_API_URL` | сайт | `http://127.0.0.1:8765` | адреса Python-бекенду |
| `LSD_TESSDATA_DIR` | LSD | `LSD/tessdata` | тека з моделями OCR |
| `TESSERACT_CMD` | LSD | `tesseract` з `PATH` | шлях до програми Tesseract |
| `TESSDATA_DIR` | сайт | `node_modules/@tesseract.js-data/deu/...` | тека з німецькою моделлю для tesseract.js |

Приклад: `LSD_API_URL=http://10.0.0.5:8765 npm run dev`.

## 7. Командний рядок і тести

Без сайту:

```bash
# TypeScript-аналізатор
npm run analyze -- samples/example2_input.pdf --out results

# Python-аналізатор
cd LSD
../.venv/bin/python -m lsd_plan.cli ../samples/example2_input.pdf --out out --lang uk
```

Тести:

```bash
npm test                                         # TypeScript
cd LSD && ../.venv/bin/python -m pytest -q       # Python, ~2–3 хв (проганяє реальні плани)
```

Перевірка якості на прикладах (з теки `LSD/`):

```bash
../.venv/bin/python scripts/eval_example2.py     # IoU з еталоном, площі квартир
../.venv/bin/python scripts/eval_example1.py     # похибка площ
```

## 8. Типові проблеми

- **На сайті «Python-бекенд недоступний».** Не запущено `npm run lsd` або змінено порт. Перевірте
  `curl http://127.0.0.1:8765/health` і `LSD_API_URL`.
- **`../.venv/bin/python: No such file or directory`.** `.venv` створено не в корені репозиторію
  або під іншим ім'ям. Повторіть крок 4 з кореня.
- **OCR нічого не знаходить або не бачить німецьких слів.** Не виконано `npm run lsd:setup`, або
  перед ним не було `npm install`. Перевірте, що в `LSD/tessdata` є `deu.traineddata`, `eng.traineddata`,
  `osd.traineddata`.
- **`tesseract: command not found`.** Встановіть Tesseract (крок 1) або вкажіть шлях у `TESSERACT_CMD`.
  Без нього LSD працює, але без OCR: ID квартир і підписи кімнат не читаються.
- **Великий план аналізується довго.** Нормально: OCR читає аркуш плитками в повній роздільності.
  Example2 займає ~40–70 с. Сайт чекає відповідь бекенду до 280 с.
