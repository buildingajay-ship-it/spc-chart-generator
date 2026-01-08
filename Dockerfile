# ---- base image ----
FROM python:3.11-slim

# ---- env ----
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# ---- system deps ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

# ---- workdir ----
WORKDIR /app

# ---- python deps ----
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ---- app code ----
COPY app.py /app/app.py

# ---- logo (copy it into the image) ----
# Make sure the filename matches EXACTLY (case-sensitive)
COPY ["Logo.png", "/app/Logo.png"]
# Optional but helpful: tell the app where it is
ENV LOGO_PATH="/app/Logo.png"

# ---- run ----
EXPOSE 7860
CMD ["python", "app.py"]
