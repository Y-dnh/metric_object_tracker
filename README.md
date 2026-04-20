# Object Tracker

Невелика програма для стеження за об'єктом з вебкамери.

Що вміє:
- показує відео з камери
- дозволяє вибрати об'єкт кліком миші
- сегментує об'єкт через `SAM`
- веде об'єкт між кадрами
- показує ширину, висоту і дистанцію

## Запуск

Активувати середовище:

```powershell
conda activate yolo_training_env
```

Звичайний запуск:

```powershell
python test.py --camera 0 --dist 3000
```

Калібрування камери:

```powershell
python test.py --camera 0 --calibrate
```

Довідка:

```powershell
python test.py --help
```

## Аргументи

- `--camera` - індекс камери або шлях до девайса
- `--dist` - дистанція до об'єкта в момент вибору, у міліметрах
- `--calibrate` - режим калібрування

## Керування

- `ЛКМ` - вибрати об'єкт
- `ПКМ` - скинути трек
- `Q` або `Esc` - вийти

## Як працює

1. Програма відкриває вебкамеру.
2. Користувач клікає по об'єкту.
3. `SAM` будує маску об'єкта.
4. Далі об'єкт ведеться між кадрами через optical flow.
5. На кадр накладаються розміри і дистанція.

## Конфіг

Усі основні параметри лежать у [config.yaml](D:/middle/test/config.yaml).

Основні секції:
- `app` - вікно, FPS, частота refine
- `sam` - модель, device, розмір інференсу
- `tracking` - параметри optical flow і трекінгу
- `measurement` - згладжування і режим оцінки дистанції
- `calibration` - режим калібрування
- `camera_info` - intrinsics або FOV для швидкого запуску

### calibration.source

Є два режими:

- `file`
  програма читає готовий `calibration.yaml`
- `camera_info`
  програма бере дані з `camera_info.file` або з `fx/fy/FOV` у конфізі

## Швидкий тест без калібрування

Якщо треба просто швидко перевірити трекінг:

```yaml
calibration:
  source: "camera_info"

camera_info:
  file: null
  fx: null
  fy: null
  cx: null
  cy: null
  horizontal_fov_deg: 60.0
  vertical_fov_deg: null
```

У цьому режимі розміри будуть приблизні.

## Калібрування з шахівницею

Для калібрування можна використовувати файл:

- [checkerboard_9x6_25mm.svg](D:/middle/test/checkerboard_9x6_25mm.svg)

Поточний шаблон:
- `board_cols: 9`
- `board_rows: 6`
- `square_size_mm: 25.0`

## Залежності

- `opencv-python`
- `numpy`
- `pyyaml`
- `torch`
- `ultralytics`
