# Образ модуля нормализации refnorm.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Сначала зависимости — для кэширования слоёв при изменении только кода.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY refnorm ./refnorm
RUN pip install --no-cache-dir .

# Непривилегированный пользователь.
RUN useradd --create-home runner
USER runner

ENTRYPOINT ["refnorm"]
CMD ["--help"]
