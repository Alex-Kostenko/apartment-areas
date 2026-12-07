# Відкриті питання (роботу не зупиняють)

Формат: `Q#`: питання — **прийняте за замовчуванням рішення** — статус.

- Q1: Чи потрібен окремий деплой Python-сервісу, чи лише локальний бекенд для експериментів? — **локальний FastAPI на :8765, без інтеграції з Next.js** — відкрито.
- Q2: Чи підключати Next.js-сайт до цього бекенду? — **ні, поки лише API + CLI** — відкрито.
- Q3: Python 3.9 у `.venv` (системний) — чи піднімати до 3.13? — **код сумісний з 3.9+ (`from __future__ import annotations`)** — відкрито.
- Q4: OCR — tesseract CLI має лише `eng`; німецьких даних (`deu`) у системі немає. — **використовуємо `eng`, а за наявності — `deu`; словник Küche/Treppenhaus нечіткий** — відкрито.
- Q5: Як передавати маску стін до групування та причину збою OCR? — **RoomMap не містить маски, тому групування оцінює суміжність за мітками; adjacency може перевіряти окрему маску фізичних стін. run_ocr повертає звичайний список, а причину збою пише в журнал** — відкрито.
- Q6: Які ключі локалізації та критерії попереджень використовувати? — **ключі з префіксами scale_, warn_, note_, exclude_; попередження про сходи й відкриті контури формує етап, що має відповідні дані** — відкрито.
- Q7: What frame share marks an enclosed component as exterior, and how should unequal raster DPI be handled? **Use 80% and average the horizontal and vertical DPI into the scalar Scale.** Open.
- Q7: Як визначати малу групу й зіставляти друковані ID? — **мінімальна площа групи дорівнює MIN_ROOM_M2; мітка ID у кімнаті має пріоритет, інші мітки зіставляються за відстанню до центру групи** — відкрито.
- Q-pairs: LSD не бачить 1px НЕ-згладжені діагональні лінії (ступінчасті пікселі); тести діагоналей використовують LINE_AA, як у реальних скан/растр. Кути з dominant_angles повертаються в (-pi/4, pi/4]; pairs додає кратні pi/4 (перпендикуляр, Y-відгалуження). — прийнято, відкрито.
- Q-exterior: How should recovery handle enclosed rooms and oversized regions? **Apply the 0.65 m seal only to space that originally reached the frame. An enclosed region counts as exterior if it exceeds 200 m² and occupies less than half of its axis-aligned bounding box.**
- Q-opening: How should opening contact and small rooms be handled? **Dilate each original opening component independently by 0.06 m without crossing the remaining wall pixels. Rooms below 3 m² join through the same door graph as other rooms. Omit standalone groups below 3 m² without a kitchen when they have no eligible door connection to a larger group. Resolve equal kitchen distances by room ID.** Accepted.
- Q5: Еталон example2_reference.pdf розфарбовує лише 4 квартири — **IoU рахуємо в охоплюючому прямокутнику еталона** — прийнято.
- Q-stairs: How should the detector size landings and handle broken treads? **Use a 1.50 m landing allowance at both ends, based on Example 2, and 0.30 m at each side. Accept seven observed treads, or five alongside a parallel flight with stronger evidence, with at most one missing tread. The pipeline supplies the full image shape. Exclude stair pixels and rooms with more than half their area in the mask.**
