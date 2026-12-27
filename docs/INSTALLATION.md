# Установка и запуск

Проект рассчитан на Python 3.12. Для CPU используйте 64-битный Python. Команды выполняются из корня SatEco AI. Установка зависимостей и первое скачивание корпуса требуют подключения к интернету.

## Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py
```

## Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Путь к интерпретатору виртуального окружения позволяет запускать приложение и команды ниже в PowerShell без изменения политики запуска скриптов. Для следующих примеров подставляйте `.\.venv\Scripts\python.exe` вместо `python`.

## Веса и дополнительные режимы

В каталоге `weights` находятся проверенная модель и её паспорт. Для запуска локального интерфейса их достаточно. При повреждении файла восстановите исходный комплект. Для нового эксперимента выполните `python -m src.experiment --device cpu`. Результат сохраняется отдельно в `runs`.

Файл `requirements-linux-cpu.lock.txt` содержит версии пакетов локального окружения без инструментов проверки стиля. Он предназначен для Python 3.12 на Linux x86-64. В Colab сохраняйте установленную пару torch и torchvision. Не применяйте там Linux CPU lock поверх системного окружения.

В локальном Jupyter откройте ноутбук из распакованного каталога или из папки с исходным ZIP. Для установки интерфейса Jupyter при необходимости выполните `python -m pip install jupyterlab`, затем `python -m jupyter lab`. Ноутбук можно открыть также в VS Code с расширением Jupyter.

Если в Colab нет доступа к Диску, задайте `SOURCE = "upload"` до запуска ячеек. Архив загружается локально в сеанс. При работе без подключения к сети используйте уже установленное окружение, `FULL_RUN = False` и `TRAIN_NEW = False`.
